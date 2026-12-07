"""Test status of the resilient neighbours of the anchors, against the diagnosed patients.

Question: the patients who look like an X patient but stay X-free (resilient candidates), were they tested for X,
and how does that compare with the patients who did get X?

For each map, disease X and horizon H (neighbours from score.py: K nearest TRAIN points of other patients, best
first, each other patient once):
  anchors      points of --split (default val) with status positive (X in (T, T + H])
  resilient    unique train points among the first k neighbours of at least one anchor, with an X-free status
               (tested_abnormal, tested_negative, untested: follow-up to T + H and no X); status over (T, T + H]
  resilient_r  the resilient points whose own score r is in the top q of the train evaluated points (high
               neighbour risk, as the candidate list of score.py)
  diagnosed    all train positive points (X in (T, T + H]); status from the tests in (T, onset] (= up_to_onset of
               positive_tests.py: the test at the diagnosis visit counts), in (T, onset - 1] (before_onset) and in
               (T, T + H] (horizon: the same window as the X-free groups)
  prevalent    train points with X before T (o <= T); status from the tests at the visit of the patient's first X
               (admission / ED visit holding o; day o when no visit holds it), window first_visit
  prevalent_nb the prevalent train points among the first k neighbours of at least one anchor
  positive_nb  the train positives among the first k neighbours of at least one anchor, same three windows
  non_case     all train X-free points (status over (T, T + H]), the population baseline
Status: tested_abnormal (>= min_tests tests, one abnormal), tested_negative (>= min_tests, all normal), untested.

Each patient weighs 1 / (its number of points in the group), so a share counts every patient once.
Test: chi-square on the 2 x 3 table of patient-weighted counts (each row sums to its number of patients),
resilient (or resilient_r) vs diagnosed (up_to_onset) and vs non_case; Cramer's V = sqrt(chi2 / (n (min(r, c) - 1)))
as the effect size (with n in the tens of thousands, every p is tiny: read V). Statuses empty in both rows are
dropped; a disease without a test (af) gets no test.
Caveat: the windows differ (diagnosed: up to onset; X-free: the whole horizon, so more time to be tested).

Output (aggregates only): <out>/resilience/resilient_tests/<embedding>_<map>.csv with
  embedding, map, disease, horizon, k, group, window, status, points, patients, share_patients
and <...>_chi2.csv with embedding, map, disease, horizon, k, group, versus, chi2, dof, p, cramer_v, n_a, n_b.

Usage (PowerShell), once per tokenization folder:
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  $env:MIMIC_OUT = "D:\\MIMIC\\out_code"            # then out_label
  python resilient_tests.py --embedding BERT_D2 BERT_D3
  python resilient_tests.py --embedding BERT_D2 BERT_D3 --map c --k 10 100 --q 0.05
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import chi2_contingency

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import disease_events, load_sources  # noqa: E402
from positive_tests import NON_CASE, test_status  # noqa: E402

STATUSES = ["tested_abnormal", "tested_negative", "untested"]


def weighted(df):
    """Patient-weighted counts per status (df: subject_id, status): points, patients, weight (sums to patients)."""
    w = df.with_columns(w=1.0 / pl.len().over("subject_id"))
    return (w.group_by("status")
              .agg(pl.len().alias("points"), pl.col("subject_id").n_unique().alias("patients"),
                   pl.col("w").sum().alias("weight"))
              .with_columns(share_patients=pl.col("weight") / pl.col("weight").sum()))


def chi2(a, b):
    """Chi-square of two weighted status tables; None when fewer than two statuses are left."""
    va = np.array([a.filter(pl.col("status") == s)["weight"].sum() for s in STATUSES])
    vb = np.array([b.filter(pl.col("status") == s)["weight"].sum() for s in STATUSES])
    keep = (va + vb) > 0
    if keep.sum() < 2 or va.sum() == 0 or vb.sum() == 0:
        return None
    t = np.vstack([va[keep], vb[keep]])
    stat, p, dof, _ = chi2_contingency(t, correction=False)
    n = t.sum()
    return {"chi2": stat, "dof": dof, "p": p, "cramer_v": float(np.sqrt(stat / (n * (min(t.shape) - 1)))),
            "n_a": va.sum(), "n_b": vb.sum()}


def first_visit_status(ev, sid, episodes):
    """Test status at the visit of each patient's first X: tests in [start, end] of the admission / ED visits that
    hold the first onset day o (union when an ED visit and its admission both hold it); when no visit holds o
    (onset by an outpatient lab or drug), tests on day o only. Abnormal wins, as everywhere (test_status)."""
    first = ev["onsets"].group_by("subject_id").agg(pl.col("day").min().alias("o"))
    p = pl.DataFrame({"subject_id": sid}).with_row_index("i").join(first, on="subject_id", how="left")
    vis = (p.join(episodes, on="subject_id")
             .filter((pl.col("start") <= pl.col("o")) & (pl.col("o") <= pl.col("end")))
             .group_by("i").agg(pl.col("start").min(), pl.col("end").max()))
    p = (p.join(vis, on="i", how="left").sort("i")
          .with_columns(lo=pl.coalesce("start", "o") - 1, hi=pl.coalesce("end", "o"),
                        in_visit=pl.col("start").is_not_null()))
    st = test_status(p["subject_id"].to_numpy(), p["lo"].to_numpy(), p["hi"].to_numpy(), ev)
    return st, p["in_visit"].to_numpy()


def diagnosed_status(src, rcfg, labels, train, diseases, n_points, episodes):
    """Test status of every train positive point per disease, horizon and window (array over all points,
    "" = not a train positive). Windows: up_to_onset (T, o], before_onset (T, o - 1], horizon (T, T + H]."""
    out = {}
    for key in diseases:
        ev = disease_events(src, key, rcfg["diseases"][key], rcfg["thresholds"])
        for h in rcfg["horizons"]:
            pos = labels.filter((pl.col("disease") == key) & (pl.col("horizon") == h)
                                & (pl.col("status") == "positive") & pl.col("point_id").is_in(train))
            pid, sid = pos["point_id"].to_numpy(), pos["subject_id"].to_numpy()
            T, o = pos["T"].to_numpy(), pos["onset_day"].to_numpy()
            for window, hi in [("up_to_onset", o), ("before_onset", o - 1), ("horizon", T + h)]:
                st = np.full(n_points, "", dtype=object)
                st[pid] = test_status(sid, T, hi, ev)
                out[key, h, window] = st
            prev = labels.filter((pl.col("disease") == key) & (pl.col("horizon") == h)
                                 & (pl.col("status") == "prevalent") & pl.col("point_id").is_in(train))
            st = np.full(n_points, "", dtype=object)
            st[prev["point_id"].to_numpy()], in_visit = first_visit_status(ev, prev["subject_id"].to_numpy(), episodes)
            out[key, h, "first_visit"] = st
            print(f"  {key} H={h}: first X inside an admission / ED visit for {in_visit.mean():.0%} of the prevalent "
                  "train points", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", nargs="+", required=True)
    ap.add_argument("--map", default="c_ctr", help="score folder of the map (default c_ctr: centred, as order_check)")
    ap.add_argument("--k", nargs="+", type=int, default=[10, 100], help="first k neighbours of each anchor")
    ap.add_argument("--q", type=float, default=0.05, help="resilient_r: own r in the top q of train evaluated points")
    ap.add_argument("--split", default="val", help="split of the anchors")
    ap.add_argument("--diseases", nargs="+", default=None)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    save_dir = res_dir / "resilient_tests"
    save_dir.mkdir(parents=True, exist_ok=True)
    diseases = args.diseases or list(rcfg["diseases"])
    t0 = time.time()

    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    assert (pts["point_id"].to_numpy() == np.arange(pts.height)).all(), "point_id must be the row index"
    split, subject = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    train = pts.filter(pl.col("split") == "train")["point_id"].implode()
    labels = (pl.read_parquet(res_dir / "labels.parquet", columns=["point_id", "disease", "horizon", "status",
                                                                     "onset_day"])
                .filter(pl.col("disease").is_in(diseases))
                .join(pts.select("point_id", "subject_id", pl.col("T_day").cast(pl.Int32).alias("T")), on="point_id"))

    print("reading the raw data for the diagnosed patients ...", flush=True)
    src = load_sources(out, rcfg, diseases)
    episodes = (pl.read_parquet(out / "episodes.parquet", columns=["subject_id", "start_days_since_birth",
                                                                   "end_days_since_birth"])
                  .select("subject_id", pl.col("start_days_since_birth").cast(pl.Int32).alias("start"),
                          pl.col("end_days_since_birth").cast(pl.Int32).alias("end")))
    diag = diagnosed_status(src, rcfg, labels, train, diseases, pts.height, episodes)
    windows = ["up_to_onset", "before_onset", "horizon"]
    print(f"diagnosed done ({time.time() - t0:.0f}s)", flush=True)

    for emb in args.embedding:
        sdir = res_dir / "scores" / emb / args.map
        nb = np.load(sdir / "neighbours.npy", mmap_mode="r")
        scores = pl.read_parquet(sdir / "scores.parquet")
        rows, tests = [], []
        for key in diseases:
            for h in rcfg["horizons"]:
                lab = labels.filter((pl.col("disease") == key) & (pl.col("horizon") == h)).sort("point_id")
                status = np.full(pts.height, "", dtype=object)
                status[lab["point_id"].to_numpy()] = lab["status"].to_numpy()
                r = np.full(pts.height, np.nan)
                sc = scores.filter((pl.col("disease") == key) & (pl.col("horizon") == h))
                if sc.height == 0:                 # a y_hat / query map is scored on its own horizon only
                    continue
                r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
                # high r = top q of the train evaluated points (own label known), unweighted quantile
                ev_train = (split == "train") & np.isin(status, NON_CASE + ["positive"]) & ~np.isnan(r)
                r_cut = np.quantile(r[ev_train], 1 - args.q)
                anchors = np.nonzero((split == args.split) & (status == "positive"))[0]
                free = (split == "train") & np.isin(status, NON_CASE)
                non_case = weighted(pl.DataFrame({"subject_id": subject[free], "status": status[free]}))
                is_pos = (split == "train") & (status == "positive")
                groups_fixed = {("non_case", "horizon"): non_case}
                is_prev_all = (split == "train") & (status == "prevalent")
                groups_fixed["prevalent", "first_visit"] = weighted(pl.DataFrame(
                    {"subject_id": subject[is_prev_all], "status": diag[key, h, "first_visit"][is_prev_all]}))
                for wd in windows:
                    st = diag[key, h, wd]
                    groups_fixed["diagnosed", wd] = weighted(pl.DataFrame({"subject_id": subject[is_pos],
                                                                           "status": st[is_pos]}))
                for k in args.k:
                    nbk = np.asarray(nb[anchors, :k]).ravel()
                    nbk = np.unique(nbk[nbk >= 0])
                    res = nbk[free[nbk]]
                    res_r = res[r[res] >= r_cut]
                    groups = dict(groups_fixed)
                    pos_nb = nbk[is_pos[nbk]]          # train positives among the anchors' neighbours
                    is_prev = (split == "train") & (status == "prevalent")
                    prev_nb = nbk[is_prev[nbk]]        # train prevalent points among the anchors' neighbours
                    groups["prevalent_nb", "first_visit"] = weighted(pl.DataFrame(
                        {"subject_id": subject[prev_nb], "status": diag[key, h, "first_visit"][prev_nb]}))
                    for wd in windows:
                        groups["positive_nb", wd] = weighted(pl.DataFrame({"subject_id": subject[pos_nb],
                                                                           "status": diag[key, h, wd][pos_nb]}))
                    groups["resilient", "horizon"] = weighted(pl.DataFrame({"subject_id": subject[res],
                                                                            "status": status[res]}))
                    groups["resilient_r", "horizon"] = weighted(pl.DataFrame({"subject_id": subject[res_r],
                                                                              "status": status[res_r]}))
                    for (g, window), t in groups.items():
                        rows.append(t.with_columns(disease=pl.lit(key), horizon=pl.lit(h, pl.Int32),
                                                   k=pl.lit(k, pl.Int32), group=pl.lit(g), window=pl.lit(window)))
                    for g in ["resilient", "resilient_r"]:
                        for vs in [("diagnosed", "up_to_onset"), ("diagnosed", "horizon"),
                                   ("positive_nb", "up_to_onset"), ("positive_nb", "horizon"), ("non_case", "horizon")]:
                            c = chi2(groups[g, "horizon"], groups[vs])
                            if c:
                                tests.append({"disease": key, "horizon": h, "k": k, "group": g, "versus": vs[0],
                                              "versus_window": vs[1], **c})
            print(f"{emb} {key} done ({time.time() - t0:.0f}s)", flush=True)

        table = (pl.concat(rows, how="diagonal")
                   .with_columns(embedding=pl.lit(emb), map=pl.lit(args.map))
                   .select("embedding", "map", "disease", "horizon", "k", "group", "window", "status", "points",
                           "patients", "share_patients")
                   .sort("disease", "horizon", "k", "group", "window", "status"))
        tab_t = (pl.DataFrame(tests).with_columns(embedding=pl.lit(emb), map=pl.lit(args.map))
                   .select("embedding", "map", "disease", "horizon", "k", "group", "versus", "versus_window", "chi2", "dof", "p",
                           "cramer_v", "n_a", "n_b"))
        table.write_csv(save_dir / f"{emb}_{args.map}.csv")
        tab_t.write_csv(save_dir / f"{emb}_{args.map}_chi2.csv")
        with pl.Config(tbl_rows=400, tbl_cols=12, float_precision=3):
            print(table.filter((pl.col("horizon") == 365) & (pl.col("k") == max(args.k))
                               & (pl.col("window") != "before_onset"))
                       .pivot(on="status", index=["disease", "group", "window"], values="share_patients"))
            print(tab_t.filter(pl.col("horizon") == 365))
        print(f"written {save_dir / f'{emb}_{args.map}.csv'} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
