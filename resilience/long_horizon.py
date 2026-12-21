"""Longer horizons (2, 3, 5 years) without retraining: labels for the new windows, r from the cached neighbours, and
the metrics of each map with a paired patient bootstrap against a reference map.

Kept apart from the main pipeline: labels go to labels_long.parquet, scores to <map>/scores_long.parquet, results to
long_horizon/. labels.parquet, scores.parquet and metrics.csv are not touched.

1. labels   build_labels' rules (label_points) for --horizons, every disease of the config (or --diseases): a point
            is evaluated only if followed to T + H (else death / no_followup), as for H = 180 and 365.
2. counts   eligible points and patients, positive patients, per disease, horizon and split -> long_horizon/counts.csv
3. scores   r for every --embedding map from <map>/neighbours.npy (neighbours' statuses at the same horizon).
4. metrics  AUROC, PPV top 5 % (patient-weighted, unscored points get pi), 95 % patient-bootstrap intervals, and the
            paired difference --ref minus each other map on the same resamples, for horizons with at least
            --min-pos positive patients in the split -> long_horizon/metrics.csv, paired.csv

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python long_horizon.py --horizons 730 1095 1825 --ref JEPA_D2_hist_z_tg_label:c_ctr --embedding BERT_D2:c_ctr bag:bag_ctr demo:demo_ctr random:random_ctr
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import disease_events, label_points, load_sources  # noqa: E402
from score import COUNTABLE, Ranked, neighbour_score, patient_weights  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--horizons", nargs="+", type=int, required=True)
    ap.add_argument("--diseases", nargs="*", default=None)
    ap.add_argument("--ref", required=True, help="embedding:map of the reference (first) map")
    ap.add_argument("--embedding", nargs="*", default=[], help="other maps, embedding:map")
    ap.add_argument("--min-pos", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--reuse-labels", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    od = res_dir / "long_horizon"
    od.mkdir(exist_ok=True)
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    diseases = args.diseases or list(rcfg["diseases"])
    lp = res_dir / "labels_long.parquet"
    if args.reuse_labels and lp.exists():
        labels = pl.read_parquet(lp)
    else:
        src = load_sources(out, rcfg, diseases)
        parts = []
        for key in diseases:
            dcfg = rcfg["diseases"][key]
            ev = disease_events(src, key, dcfg, rcfg["thresholds"])
            for h in args.horizons:
                parts.append(label_points(pts, ev, src["death_day"], src["last_visit"], h, dcfg["gap"])
                             .select("point_id", "status", "y").with_columns(disease=pl.lit(key), horizon=pl.lit(h, pl.Int32)))
            print(f"{key} done", flush=True)
        labels = pl.concat(parts)
        labels.write_parquet(lp)
    split, patient = pts["split"].to_numpy(), pts["subject_id"].to_numpy()

    # counts
    cnt = (labels.join(pts.select("point_id", "subject_id", "split"), on="point_id")
                 .filter(pl.col("split").is_in(["val", "test"]) & pl.col("status").is_in(COUNTABLE))
                 .group_by("disease", "horizon", "split")
                 .agg(pl.len().alias("points"), pl.col("subject_id").n_unique().alias("patients"),
                      pl.col("subject_id").filter(pl.col("status") == "positive").n_unique().alias("positive_patients"))
                 .sort("disease", "horizon", "split"))
    cnt.write_csv(od / "counts.csv")
    with pl.Config(tbl_rows=200):
        print(cnt)

    maps = [args.ref] + args.embedding
    nbs = {m: np.load(res_dir / "scores" / m.split(":")[0] / m.split(":")[1] / "neighbours.npy") for m in maps}
    code = {s: 1 for s in COUNTABLE} | {"positive": 2}
    met_rows, pair_rows = [], []
    for (dis, h), lab in labels.group_by(["disease", "horizon"], maintain_order=True):
        lab = lab.sort("point_id")
        status = lab["status"].to_numpy()
        y = lab["y"].to_numpy(allow_copy=True).astype(float)
        sc = {}
        for m in maps:
            r, _ = neighbour_score(nbs[m], np.array([code.get(s, 0) for s in status], np.int8), rcfg["n_min"])
            sc[m] = r
            d = res_dir / "scores" / m.split(":")[0] / m.split(":")[1]
            pl.DataFrame({"point_id": lab["point_id"], "disease": dis, "horizon": h, "r": r}).write_parquet(d / f"scores_long_{dis}_{h}.parquet")
        ref = ~np.isnan(y) & (split == "train")
        wr = patient_weights(patient[ref])
        pi = float((wr * (y[ref] == 1)).sum() / wr.sum()) if ref.any() else np.nan
        for sp in ["val", "test"]:
            ev = ~np.isnan(y) & (split == sp)
            yy = y[ev].astype(np.int8)
            npos = len(np.unique(patient[ev][yy == 1]))
            if npos < args.min_pos:
                continue
            w = patient_weights(patient[ev])
            uniq, inv = np.unique(patient[ev], return_inverse=True)
            rng = np.random.default_rng(args.seed)
            B = [np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv] for _ in range(args.n_boot)]
            vals = {}
            for m in maps:
                s = np.where(np.isnan(sc[m][ev]), pi, sc[m][ev])
                rk = Ranked(yy, s, args.seed)
                pt = (rk.auroc(w), rk.ppv(w, 0.05))
                bs = np.array([(rk.auroc(w * b), rk.ppv(w * b, 0.05)) for b in B])
                vals[m] = (pt, bs)
                met_rows.append(dict(disease=dis, horizon=int(h), split=sp, map=m, points=int(ev.sum()), positive_patients=npos, pi=pi,
                                     auroc=pt[0], auroc_lo=float(np.nanpercentile(bs[:, 0], 2.5)), auroc_hi=float(np.nanpercentile(bs[:, 0], 97.5)),
                                     ppv_5=pt[1], ppv_5_lo=float(np.nanpercentile(bs[:, 1], 2.5)), ppv_5_hi=float(np.nanpercentile(bs[:, 1], 97.5)),
                                     lift_5=pt[1] / pi if pi else np.nan))
            for m in maps[1:]:
                for j, metric in enumerate(["auroc", "ppv_5"]):
                    dd = vals[args.ref][1][:, j] - vals[m][1][:, j]
                    p = min(1.0, 2 * min((dd <= 0).mean(), (dd >= 0).mean()))
                    pair_rows.append(dict(disease=dis, horizon=int(h), split=sp, metric=metric, ref=args.ref, other=m,
                                          value_ref=vals[args.ref][0][j], value_other=vals[m][0][j], delta=vals[args.ref][0][j] - vals[m][0][j],
                                          delta_lo=float(np.nanpercentile(dd, 2.5)), delta_hi=float(np.nanpercentile(dd, 97.5)), p=max(p, 1 / args.n_boot)))
        print(f"{dis} H={h} scored", flush=True)
    pl.DataFrame(met_rows).write_csv(od / "metrics.csv")
    pl.DataFrame(pair_rows).write_csv(od / "paired.csv")
    print(f"written {od}")


if __name__ == "__main__":
    main()
