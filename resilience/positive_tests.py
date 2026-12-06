"""Check of the test definitions: how were the positive points tested before their diagnosis?

For each disease and horizon, every positive point (first X in (T, T + g + H], onset day o) gets the same test
status as a non-case, but in the window up to its onset:
  up_to_onset    tests in (T, o]          the test at the diagnosis visit counts
  before_onset   tests in (T, o - 1]      only tests on an earlier day
  status         tested_abnormal (>= min_tests tests, one abnormal), tested_negative (>= min_tests, all normal),
                 untested (fewer than min_tests)
A test relevant to X should be done, and abnormal, for most positives (up_to_onset). Example: AKI positives
untested for creatinine up to their onset would mean the code came without the lab, or the test is ill chosen.
For comparison, the non-cases of the same disease and horizon are counted with their own status (labels.parquet).

Each patient weighs 1 / (its number of points in the group), as in score.py, so share_patients counts every
patient once. Output (aggregates only, no patient row): <out>/resilience/positive_tests.csv
  disease, horizon, group (positive / non_case), window, status, points, patients, share_points, share_patients

Usage (PowerShell), one tokenization folder is enough (the labels do not depend on the key):
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  $env:MIMIC_OUT = "D:\\MIMIC\\out_code"
  python positive_tests.py
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import DayIndex, disease_events, load_sources  # noqa: E402

NON_CASE = ["tested_abnormal", "tested_negative", "untested"]


def test_status(sid, lo, hi, ev):
    """Status of each point from its tests in (lo, hi], with the disease's min_tests rule."""
    n = DayIndex(ev["tests"]).count(sid, lo, hi)
    a = DayIndex(ev["tests"].filter(pl.col("abnormal"))).count(sid, lo, hi)
    tested = n >= ev["min_tests"]
    return np.where(tested & (a > 0), "tested_abnormal", np.where(tested, "tested_negative", "untested"))


def shares(df):
    """points, patients and both shares per status of one group (df: subject_id, status)."""
    w = df.with_columns(w=1.0 / pl.len().over("subject_id"))
    total_w, total_n = w["w"].sum(), w.height
    return (w.group_by("status")
              .agg(pl.len().alias("points"), pl.col("subject_id").n_unique().alias("patients"),
                   (pl.col("w").sum() / total_w).alias("share_patients"))
              .with_columns(share_points=pl.col("points") / total_n))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    pts = pl.read_parquet(res_dir / "points.parquet").select("point_id", "subject_id",
                                                             pl.col("T_day").cast(pl.Int32).alias("T"))
    labels = pl.read_parquet(res_dir / "labels.parquet").join(pts, on="point_id")
    diseases = list(rcfg["diseases"])
    t0 = time.time()
    print("reading the raw data ...", flush=True)
    src = load_sources(out, rcfg, diseases)

    rows = []
    for key in diseases:
        ev = disease_events(src, key, rcfg["diseases"][key], rcfg["thresholds"])
        for h in rcfg["horizons"]:
            lab_ = labels.filter((pl.col("disease") == key) & (pl.col("horizon") == h))
            pos = lab_.filter(pl.col("status") == "positive")
            sid, T, o = pos["subject_id"].to_numpy(), pos["T"].to_numpy(), pos["onset_day"].to_numpy()
            for window, hi in [("up_to_onset", o), ("before_onset", o - 1)]:
                st = test_status(sid, T, hi, ev)
                part = shares(pl.DataFrame({"subject_id": sid, "status": st}))
                rows.append(part.with_columns(group=pl.lit("positive"), window=pl.lit(window)))
            non = lab_.filter(pl.col("status").is_in(NON_CASE)).select("subject_id", "status")
            rows.append(shares(non).with_columns(group=pl.lit("non_case"), window=pl.lit("horizon")))
            rows[-3:] = [r.with_columns(disease=pl.lit(key), horizon=pl.lit(h, pl.Int32)) for r in rows[-3:]]
        print(f"{key} done ({time.time() - t0:.0f}s)", flush=True)

    table = (pl.concat(rows, how="diagonal")
               .select("disease", "horizon", "group", "window", "status", "points", "patients",
                       "share_points", "share_patients")
               .sort("disease", "horizon", "group", "window", "status"))
    table.write_csv(res_dir / "positive_tests.csv")
    with pl.Config(tbl_rows=300, tbl_cols=10, float_precision=3):
        print(table.filter(pl.col("horizon") == 365))
    print(f"written {res_dir / 'positive_tests.csv'} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
