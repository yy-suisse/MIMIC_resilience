"""Paired patient bootstrap: is map B better than map A on the same points? (after score.py)

score.py gives each map its own 95 % interval. Two intervals that overlap do not mean "no difference": both
maps are scored on the same points, so most of the sampling noise is shared. Here the difference itself is
resampled:
  1. the evaluated points of a (disease, horizon, split) are the same for both maps (own label known), with the
     same patient weights 1 / (points of the patient) as in score.py
  2. each bootstrap draw resamples patients once and applies the SAME draw to both maps
  3. delta = metric(B) - metric(A) for AUROC, PPV_q and lift_q (lift = PPV / pi, pi of the map's own reference)
  4. 95 % interval of delta (percentiles), two-sided p = 2 min(P(delta <= 0), P(delta >= 0)) over the draws
     (at least 1 / n_boot), and Holm-adjusted p over the diseases of one (split, horizon, metric)

Points without a score (fewer than n_min countable neighbours) get the prevalence pi, as in score.py, so the
point estimates are exactly those of the two metrics.csv files (checked: column match_*).

Output: <out>/resilience/scores/paired/<A>__vs__<B>.csv (one row per disease, horizon, split, metric).

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_code"
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  python paired_bootstrap.py --a BERT_D3/c_ctr --b JEPA_D3_hist_z_code/c_ctr
  python paired_bootstrap.py --a BERT_D3/c_ctr --b JEPA_D3_hist_z_code/query_g0_h365_ctr --n-boot 2000
  python paired_bootstrap.py --a BERT_D3/c_ctr --b D:\MIMIC\out_label\resilience\scores\BERT_D2\c_ctr   # across token keys
Across token keys (code vs label): the points and labels of out_code and out_label are identical (same point_id,
same status), so a map of the other key can be given as an absolute folder.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from score import Ranked, patient_weights  # noqa: E402


def holm(p):
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def map_dir(scores_dir, name):
    """<embedding>/<map> under this MIMIC_OUT, or an absolute map folder (e.g. the other token key's scores:
    D:\MIMIC\out_label\resilience\scores\BERT_D2\c_ctr). The points and labels must be the same in both folders."""
    return Path(name) if Path(name).is_absolute() else scores_dir / name


def map_tag(name):
    """File-name tag of a map: <key>-<embedding>-<map> for an absolute folder, <embedding>-<map> otherwise."""
    p = Path(name)
    if p.is_absolute():
        key = p.parts[-5] if len(p.parts) >= 5 else ""                  # <out>/resilience/scores/<emb>/<map>
        return f"{key}-{p.parts[-2]}-{p.parts[-1]}"
    return name.replace("/", "-")


def load_map(scores_dir, name):
    d = map_dir(scores_dir, name)
    sc = pl.read_parquet(d / "scores.parquet").select("point_id", "disease", "horizon", "r")
    met = pl.read_csv(d / "metrics.csv")
    return sc, met


def compare(y, r_a, r_b, pi_a, pi_b, patient, top_q, n_boot, seed):
    """Point metrics of A and B and the paired bootstrap of their differences."""
    w = patient_weights(patient)
    rk = {k: Ranked(y, np.where(np.isnan(r), pi, r), seed)          # same tie rule as score.py (seed)
          for k, r, pi in (("a", r_a, pi_a), ("b", r_b, pi_b))}
    pis = {"a": pi_a, "b": pi_b}

    def metrics(k, wt):
        m = {"auroc": rk[k].auroc(wt)}
        for q in top_q:
            m[f"ppv_{int(q * 100)}"] = rk[k].ppv(wt, q)
            m[f"lift_{int(q * 100)}"] = m[f"ppv_{int(q * 100)}"] / pis[k] if pis[k] > 0 else np.nan
        return m

    point = {k: metrics(k, w) for k in ("a", "b")}
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patient, return_inverse=True)
    deltas = {m: [] for m in point["a"]}
    for _ in range(n_boot):
        wb = w * np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
        if (wb * (y == 1)).sum() == 0 or (wb * (y == 0)).sum() == 0:
            continue
        ma, mb = metrics("a", wb), metrics("b", wb)
        for m in deltas:
            deltas[m].append(mb[m] - ma[m])
    rows = []
    for m, d in deltas.items():
        d = np.asarray(d)
        n = len(d)
        p = max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / n) if n else np.nan
        lo, hi = np.percentile(d, [2.5, 97.5]) if n else (np.nan, np.nan)
        rows.append({"metric": m, "a": point["a"][m], "b": point["b"][m], "delta": point["b"][m] - point["a"][m],
                     "delta_lo": float(lo), "delta_hi": float(hi), "p": float(min(p, 1.0)), "n_boot": n})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="reference map, <embedding>/<map folder>, e.g. BERT_D3/c_ctr")
    ap.add_argument("--b", required=True, help="compared map, e.g. JEPA_D3_hist_z_code/c_ctr")
    ap.add_argument("--splits", nargs="*", default=["val", "test"])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--diseases", nargs="*", default=None, help="only these diseases (default: all scored by both maps)")
    ap.add_argument("--out-folder", default="paired", help="output folder under scores/ (default paired)")
    ap.add_argument("--seed", type=int, default=0, help="as score.py (tie order of the top q)")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    res_dir = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    scores_dir = res_dir / "scores"

    pts = pl.read_parquet(res_dir / "points.parquet").select("point_id", "subject_id", "split")
    labels = pl.read_parquet(res_dir / "labels.parquet").select("point_id", "disease", "horizon", "y")
    sc_a, met_a = load_map(scores_dir, args.a)
    sc_b, met_b = load_map(scores_dir, args.b)
    pairs = sc_a.select("disease", "horizon").unique().join(sc_b.select("disease", "horizon").unique(),
                                                            on=["disease", "horizon"]).sort(["horizon", "disease"])
    if args.diseases:
        pairs = pairs.filter(pl.col("disease").is_in(args.diseases))
    rows = []
    for disease, horizon in pairs.iter_rows():
        key = (pl.col("disease") == disease) & (pl.col("horizon") == horizon)
        t = (labels.filter(key & pl.col("y").is_not_null())
             .join(sc_a.filter(key).select("point_id", r_a="r"), on="point_id")
             .join(sc_b.filter(key).select("point_id", r_b="r"), on="point_id")
             .join(pts, on="point_id"))
        for sp in args.splits:
            ts = t.filter(pl.col("split") == sp)
            y = ts["y"].to_numpy().astype(float)
            if len(y) == 0 or (y == 1).sum() == 0:
                continue
            mk = key & (pl.col("split") == sp)
            ma, mb = met_a.filter(mk), met_b.filter(mk)
            pi_a, pi_b = ma["prevalence"][0], mb["prevalence"][0]
            for row in compare(y, ts["r_a"].to_numpy(), ts["r_b"].to_numpy(), pi_a, pi_b,
                               ts["subject_id"].to_numpy(), rcfg["top_q"], args.n_boot, args.seed):
                row = {"disease": disease, "horizon": horizon, "split": sp, **row}
                if row["metric"] in ma.columns:        # the point estimates must be those of score.py
                    row["match_a"] = bool(abs(ma[row["metric"]][0] - row["a"]) < 1e-9)
                    row["match_b"] = bool(abs(mb[row["metric"]][0] - row["b"]) < 1e-9)
                rows.append(row)
            print(f"{disease} H={horizon} {sp}: done", flush=True)

    out = pl.DataFrame(rows)
    out = pl.concat([g.with_columns(p_holm=pl.Series(holm(g["p"].to_numpy())))
                     for _, g in out.group_by(["split", "horizon", "metric"], maintain_order=True)])
    out = out.sort(["metric", "horizon", "split", "disease"])
    folder = scores_dir / args.out_folder
    folder.mkdir(exist_ok=True)
    path = folder / f"{map_tag(args.a)}__vs__{map_tag(args.b)}.csv"
    out.write_csv(path)
    with pl.Config(tbl_rows=100, tbl_cols=12, float_precision=3):
        print(out.filter(pl.col("metric").is_in(["auroc", "ppv_5"]))
              .select("metric", "horizon", "split", "disease", "a", "b", "delta", "delta_lo", "delta_hi", "p",
                      "p_holm"))
    if "match_a" in out.columns and not (out["match_a"].drop_nulls().all() and out["match_b"].drop_nulls().all()):
        print("WARNING: some point estimates differ from metrics.csv (see match_a / match_b)")
    print(f"written {path}")


if __name__ == "__main__":
    main()
