"""r over time for the groups of verify_resilient.py (artifact tab "Verification of the mapping", V9).

For each patient of a group (confirmed resilient R, high r with X in years 2-3 C, high r with X in year 1 P), the
index point is its first qualifying point at T. Its later landmarks T' in (T, T + 1095] get their own r (H = 365,
same map); for C and P only the landmarks before their own first X (after it r is no longer a risk of a new X).
Per time bin after T: number of points and patients, patient-weighted median of r / pi, and the share of
later points still in the top 5 % of r (same cut as the index point's split). r of a later point is scored like any
point (its neighbours' outcomes), whatever the patient's own status at T'.

Output: <out>/resilience/verify/<embedding>_<map>_rtime.csv (aggregates only).
Usage (PowerShell, MIMIC_OUT set):  python verify_rtime.py --embedding JEPA_D3_hist_z_code --map c_ctr
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import disease_events, load_sources  # noqa: E402
from score import patient_weights  # noqa: E402
from verify_map import XFREE, late_labels, prevalence_of, weighted_cut  # noqa: E402
from verify_resilient import LATE_END, groups_of  # noqa: E402

BINS = [(0, 0, "same day"), (1, 90, "1-90 d"), (91, 365, "3-12 mo"), (366, 730, "1-2 y"), (731, 1095, "2-3 y")]


def wmedian(v, w):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][np.searchsorted(cw, 0.5 * cw[-1])])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--map", default="c_ctr")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    labels = pl.read_parquet(res_dir / "labels.parquet").filter((pl.col("horizon") == 365) & (pl.col("gap") == 0))
    scores = pl.read_parquet(res_dir / "scores" / args.embedding / args.map / "scores.parquet").filter(pl.col("horizon") == 365)
    late = late_labels(out, rcfg, res_dir, pts)
    src = load_sources(out, rcfg, list(rcfg["diseases"]))
    survive = (pts.select("point_id", "subject_id", pl.col("T_day").alias("T"))
                  .join(src["death_day"], on="subject_id", how="left").join(src["last_visit"], on="subject_id", how="left")
                  .filter(((pl.col("death_day") > pl.col("T") + LATE_END) | pl.col("death_day").is_null())
                          & (pl.col("last_visit") >= pl.col("T") + LATE_END))["point_id"])
    split, patient = pts["split"].to_numpy(), pts["subject_id"].to_numpy()

    rows = []
    for dis, lab in labels.group_by("disease", maintain_order=True):
        dis = dis[0]
        lab = lab.sort("point_id")
        sc = scores.filter(pl.col("disease") == dis)
        pi = prevalence_of(lab, pts)
        r = np.full(pts.height, np.nan)
        r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
        r = np.where(np.isnan(r), pi, r)
        st = lab["status"].to_numpy()
        cuts = {}
        for sp in ["val", "test"]:
            m = (split == sp) & np.isin(st, ["positive"] + XFREE)
            cuts[sp] = weighted_cut(r[m], patient_weights(patient[m]), 0.05)
        lt = late.filter(pl.col("disease") == dis).sort("point_id")
        g = groups_of(dis, lab, lt, pts, r).filter(pl.col("point_id").is_in(survive.implode()) & pl.col("grp").is_in(["R", "C", "P"]))
        later = (g.select("subject_id", "grp", pl.col("T").alias("T0"))
                   .join(pts.select("point_id", "subject_id", "T_day", "split"), on="subject_id")
                   .with_columns(dt=pl.col("T_day") - pl.col("T0"))
                   .filter((pl.col("dt") >= 0) & (pl.col("dt") <= LATE_END)))
        # converters (C, P): keep only their visits before their own first X, so r is still a risk of a NEW X
        ev = disease_events(src, dis, rcfg["diseases"][dis], rcfg["thresholds"])
        onset = ev["onsets"].group_by("subject_id").agg(pl.col("day").min().alias("onset"))
        later = (later.join(onset, on="subject_id", how="left")
                      .filter((pl.col("grp") == "R") | (pl.col("T_day") < pl.col("onset"))))
        pid = later["point_id"].to_numpy()
        later = later.with_columns(rr=pl.Series(r[pid] / pi),
                                   above=pl.Series(r[pid] >= np.array([cuts[s] for s in later["split"].to_list()])))
        for k in ["R", "C", "P"]:
            for lo, hi, name in BINS:
                x = later.filter((pl.col("grp") == k) & (pl.col("dt") >= lo) & (pl.col("dt") <= hi))
                if lo == 0:
                    x = x.join(g.filter(pl.col("grp") == k).select("point_id"), on="point_id")   # the index point itself
                if x.height < 20:
                    continue
                w = patient_weights(x["subject_id"].to_numpy())
                rows.append({"embedding": args.embedding, "map": args.map, "disease": dis, "group": k, "bin": name,
                             "bin_order": lo, "points": x.height, "patients": x["subject_id"].n_unique(),
                             "patients_in_group": int((g["grp"] == k).sum()),
                             "median_r_over_pi": wmedian(x["rr"].to_numpy(), w),
                             "share_top5": float((w * x["above"].to_numpy()).sum() / w.sum())})
        print(f"{dis} done", flush=True)
    df = pl.DataFrame(rows)
    path = res_dir / "verify" / f"{args.embedding}_{args.map}_rtime.csv"
    df.write_csv(path)
    with pl.Config(tbl_rows=200, tbl_width_chars=200):
        print(df.select("disease", "group", "bin", "points", "patients", "median_r_over_pi", "share_top5")
                .with_columns(pl.selectors.float().round(3)))
    print(f"written {path}")


if __name__ == "__main__":
    main()
