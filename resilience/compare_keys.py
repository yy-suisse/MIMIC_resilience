"""Code vs label tokenization: the evaluation of every map, both output folders side by side.

Reads, in each folder, <out>/resilience/scores/metrics_all.csv (score.py) and order_check/order_all.csv
(order_check.py): aggregates only, no patient row.
  AUROC (95 % interval), PPV and lift of the top 5 %, coverage    plain and centred maps (map c and c_ctr)
  mean C, p_perm, tested_share of the risk-order check             centred maps only (order_check always centres),
                                                                   shown on the c_ctr row
One row per key, embedding, map and disease; written to --out and printed disease by disease.

Usage (PowerShell):
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  python compare_keys.py                        # val, H = 365
  python compare_keys.py --horizon 180
  python compare_keys.py --split test           # once, at the end
"""
import argparse
from pathlib import Path

import polars as pl

KEYS = {"code": r"D:\MIMIC\out_code", "label": r"D:\MIMIC\out_label"}
METRICS = ["auroc", "auroc_lo", "auroc_hi", "ppv_5", "lift_5", "coverage"]
ORDER = ["mean_C", "C_lo", "C_hi", "p_perm", "tested_share"]


def read_key(key, folder, split, horizon):
    """The metrics of one folder, with its order check joined on the centred map (c -> c_ctr)."""
    res = Path(folder) / "resilience"
    m = res / "scores" / "metrics_all.csv"
    if not m.exists():
        print(f"{key}: no {m}, skipped")
        return None
    met = pl.read_csv(m).filter((pl.col("split") == split) & (pl.col("horizon") == horizon))
    met = met.select(["embedding", "map", "disease"] + [c for c in METRICS if c in met.columns])
    o = res / "order_check" / "order_all.csv"
    if o.exists():
        order = pl.read_csv(o).filter((pl.col("split") == split) & (pl.col("horizon") == horizon))
        order = order.select(["embedding", pl.col("map") + "_ctr", "disease"] + [c for c in ORDER if c in order.columns])
        met = met.join(order, on=["embedding", "map", "disease"], how="left")
    return met.with_columns(key=pl.lit(key))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="val", choices=["val", "test"])
    ap.add_argument("--horizon", type=int, default=365)
    ap.add_argument("--out", default=r"D:\MIMIC\compare_keys.csv")
    args = ap.parse_args()

    tables = [t for k, f in KEYS.items() if (t := read_key(k, f, args.split, args.horizon)) is not None]
    if not tables:
        raise SystemExit("no metrics_all.csv found: run score.py first")
    allm = pl.concat(tables, how="diagonal_relaxed")
    first = ["disease", "key", "embedding", "map"]
    allm = allm.select(first + [c for c in allm.columns if c not in first]).sort(first)
    allm.write_csv(args.out)

    with pl.Config(tbl_rows=100, tbl_cols=20, tbl_width_chars=200, float_precision=3):
        for (disease,), d in allm.group_by(["disease"], maintain_order=True):
            print(f"\n{disease} ({args.split}, H = {args.horizon})")
            print(d.drop("disease").sort("auroc", descending=True))
    print(f"\nwritten {args.out} ({allm.height} rows)")


if __name__ == "__main__":
    main()
