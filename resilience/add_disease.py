"""Add (or rebuild) the labels and the scores r of some diseases without touching the others, and without a new
neighbour search: the cached neighbours.npy of each map are reused (the vectors never see a label).

1. labels  build_labels' rules for --diseases, every horizon of the config; their rows in labels.parquet are
           replaced, every other disease's rows are kept (build_labels.py --diseases would rewrite the whole file
           with those diseases only).
2. scores  for each --embedding / --map, r of those diseases from <map>/neighbours.npy (score.py's score_map,
           same n_min, gate and list); their rows in scores.parquet and metrics.csv are replaced, the others kept.
The old labels.parquet, scores.parquet and metrics.csv are copied to <out>/resilience/_backup_add_disease/<time>/.

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python add_disease.py --diseases delirium --embedding JEPA_D2_hist_z_tg_label:c_ctr BERT_D2:c_ctr bag:bag_ctr demo:demo_ctr random:random_ctr
"""
import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import disease_events, label_points, load_sources  # noqa: E402
from score import score_map  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diseases", nargs="+", required=True)
    ap.add_argument("--embedding", nargs="*", default=[], help="embedding:map folders under scores/")
    ap.add_argument("--skip-labels", action="store_true", help="labels already built: only score")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    bak = res_dir / "_backup_add_disease" / time.strftime("%Y%m%d_%H%M%S")
    bak.mkdir(parents=True)
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")

    if not args.skip_labels:
        shutil.copy2(res_dir / "labels.parquet", bak / "labels.parquet")
        old = pl.read_parquet(res_dir / "labels.parquet")
        src = load_sources(out, rcfg, args.diseases)
        new = []
        for key in args.diseases:
            dcfg = rcfg["diseases"][key]
            ev = disease_events(src, key, dcfg, rcfg["thresholds"])
            for h in rcfg["horizons"]:
                lab_ = label_points(pts, ev, src["death_day"], src["last_visit"], h, dcfg["gap"])
                new.append(lab_.with_columns(disease=pl.lit(key), horizon=pl.lit(h, pl.Int32), gap=pl.lit(dcfg["gap"], pl.Int32)))
            print(f"{key}: {ev['onsets']['subject_id'].n_unique():,} patients ever with X", flush=True)
        new = pl.concat(new).select(old.columns).cast(old.schema)
        lab_all = pl.concat([old.filter(~pl.col("disease").is_in(args.diseases)), new]).sort("disease", "horizon", "point_id")
        lab_all.write_parquet(res_dir / "labels.parquet")
        print(new.join(pts.select("point_id", "subject_id"), on="point_id").group_by("disease", "horizon", "status")
                 .agg(pl.len().alias("points"), pl.col("subject_id").n_unique().alias("patients")).sort("disease", "horizon", "status"))
    labels = pl.read_parquet(res_dir / "labels.parquet").filter(pl.col("disease").is_in(args.diseases))

    for spec in args.embedding:
        emb, mp = spec.split(":")
        d = res_dir / "scores" / emb / mp
        nb = np.load(d / "neighbours.npy")
        for f in ["scores.parquet", "metrics.csv"]:
            (bak / emb / mp).mkdir(parents=True, exist_ok=True)
            shutil.copy2(d / f, bak / emb / mp / f)
        sc, met = score_map(nb, pts, labels, {"metric": "cosine"}, rcfg, args.seed)
        old_sc = pl.read_parquet(d / "scores.parquet")
        pl.concat([old_sc.filter(~pl.col("disease").is_in(args.diseases)), sc.select(old_sc.columns).cast(old_sc.schema)]) \
          .write_parquet(d / "scores.parquet")
        old_m = pl.read_csv(d / "metrics.csv")
        met = met.select([c for c in old_m.columns if c in met.columns])
        pl.concat([old_m.filter(~pl.col("disease").is_in(args.diseases)), met], how="diagonal_relaxed").write_csv(d / "metrics.csv")
        v = met.filter((pl.col("split") == "val"))
        print(emb, mp, v.select("disease", "horizon", "auroc", "ppv_5").rows(), flush=True)
    print(f"backup of the old files: {bak}")


if __name__ == "__main__":
    main()
