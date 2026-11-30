"""Step 7: thin the numeric events to their extremes per 4-hour block (memory-safe version).

Input:  OUT/events_binned.parquet  (from quantiles/assign_bins.py)
Output: OUT/events_thinned_4h.parquet  (same columns as events_binned.parquet)

Rule, for each patient, each 4-hour block, and each measurement (source, ontology_version,
label, code, unit):
  - keep the event with the lowest numeric value
  - keep the event with the highest numeric value
  (one event if the lowest and highest are the same event)

Events that cannot be thinned are kept unchanged:
  - no numeric value
  - no clock time (time_of_day is null, i.e. date-only events)

The 4-hour block is counted from the patient's age origin:
  hours = days_since_birth * 24 + clock time in hours
  block = floor(hours / 4)

Memory plan:
  1. one streaming pass reads only the needed columns and writes the candidate events to disk;
  2. the candidates are split into N_BUCKETS groups by patient, one group at a time, and the
     lowest and highest event of each block are chosen in RAM;
     Each bucket's picks go to disk (thinning/_picks/), not to RAM;
  3. the final file is written in FINAL_BUCKETS patient groups: per group, the events of its patients are
     joined with that group's picks only (all events that are not candidates, plus the chosen extremes);
     the group files are then copied into one file in a streaming pass.
  A patient is in one bucket only (subject_id hash, seed 3), so no pick is shared between buckets.
  The row order of the output follows the patient groups; the master notebook sorts the events itself.

Usage (PowerShell):
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\thinning
  python thin_events_4h.py
"""
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vocabulary"))
import build_vocabulary as bv  # noqa: E402

INP = bv.OUT / "events_binned.parquet"
OUT_FILE = bv.OUT / "events_thinned_4h.parquet"
TMP_CAND = bv.OUT / "thinning" / "_candidates_tmp.parquet"
TMP_PICKS = bv.OUT / "thinning" / "_picks"     # one file per bucket
TMP_PARTS = bv.OUT / "thinning" / "_parts"     # one output file per final group
BLOCK_HOURS = 4
N_BUCKETS = 64      # raise it if one bucket still runs out of memory
FINAL_BUCKETS = 8   # groups for the final write; must divide N_BUCKETS (raise to 16, 32 or 64 if memory is short)
MEASURE = ["source", "ontology_version", "label", "code", "unit"]
NEEDED = ["subject_id", "event_row", "value", "days_since_birth", "time_of_day", *MEASURE]


def clock_hours():
    t = pl.col("time_of_day")
    return (t.str.slice(0, 2).cast(pl.Float64)
            + t.str.slice(3, 2).cast(pl.Float64) / 60
            + t.str.slice(6, 2).cast(pl.Float64) / 3600)


def candidate_expr(lf):
    """Rows that can be thinned, with the numeric value and the block number."""
    x = pl.col("value").cast(pl.Float64, strict=False)
    hours = pl.col("days_since_birth").cast(pl.Float64) * 24 + clock_hours()
    cand = (x.is_not_null() & hours.is_not_null()).fill_null(False)
    return lf.filter(cand).with_columns(
        x.alias("_x"),
        (hours / BLOCK_HOURS).floor().cast(pl.Int64).alias("_block"),
    )


def bucket(n):
    return pl.col("subject_id").hash(seed=3) % n


def clear(folder):
    folder.mkdir(parents=True, exist_ok=True)
    for f in folder.glob("*.parquet"):
        f.unlink()


def main():
    assert N_BUCKETS % FINAL_BUCKETS == 0, "FINAL_BUCKETS must divide N_BUCKETS"
    TMP_CAND.parent.mkdir(parents=True, exist_ok=True)
    clear(TMP_PICKS)
    clear(TMP_PARTS)

    # 1) candidates only, narrow columns, to disk
    narrow = pl.scan_parquet(INP).select(NEEDED)
    candidate_expr(narrow).select(
        "subject_id", "event_row", "_x", "_block", *MEASURE
    ).sink_parquet(TMP_CAND, engine="streaming")
    print("candidates written", flush=True)

    # 2) choose lowest and highest per (patient, block, measurement), one patient bucket at a time
    for b in range(N_BUCKETS):
        part = (pl.scan_parquet(TMP_CAND)
                .filter(bucket(N_BUCKETS) == b)
                .collect(engine="streaming"))
        if part.height == 0:
            continue
        picks = (part.group_by(["subject_id", "_block", *MEASURE])
                 .agg(
                     pl.col("event_row").sort_by("_x").first().alias("lo"),
                     pl.col("event_row").sort_by("_x").last().alias("hi"),
                 )
                 .select(pl.concat_list(["lo", "hi"]).alias("event_row"))
                 .explode("event_row")
                 .unique()
                 .with_columns(pl.lit(True).alias("_picked")))
        picks.write_parquet(TMP_PICKS / f"b{b:03d}.parquet")
        del part, picks
        print(f"picks: bucket {b + 1}/{N_BUCKETS} done", flush=True)

    # 3) final file, one patient group at a time: non-candidates, plus the chosen extremes
    x = pl.col("value").cast(pl.Float64, strict=False)
    hours = pl.col("days_since_birth").cast(pl.Float64) * 24 + clock_hours()
    cand = (x.is_not_null() & hours.is_not_null()).fill_null(False)
    for f in range(FINAL_BUCKETS):
        # bucket b (of N_BUCKETS) belongs to group b % FINAL_BUCKETS, because FINAL_BUCKETS divides N_BUCKETS
        files = [p for b in range(f, N_BUCKETS, FINAL_BUCKETS)
                 if (p := TMP_PICKS / f"b{b:03d}.parquet").exists()]
        ev = pl.scan_parquet(INP).filter(bucket(FINAL_BUCKETS) == f)
        if files:
            ev = (ev.join(pl.scan_parquet(files), on="event_row", how="left")
                  .filter(~cand | pl.col("_picked").fill_null(False))
                  .drop("_picked"))
        else:
            ev = ev.filter(~cand)
        ev.sink_parquet(TMP_PARTS / f"f{f:03d}.parquet", engine="streaming")
        print(f"final write: group {f + 1}/{FINAL_BUCKETS} done", flush=True)
    pl.scan_parquet(sorted(TMP_PARTS.glob("f*.parquet"))).sink_parquet(OUT_FILE, engine="streaming")

    TMP_CAND.unlink(missing_ok=True)
    clear(TMP_PICKS)
    clear(TMP_PARTS)
    before = pl.scan_parquet(INP).select(pl.len()).collect().item()
    after = pl.scan_parquet(OUT_FILE).select(pl.len()).collect().item()
    print(f"events before thinning: {before:,}")
    print(f"events after thinning:  {after:,}")
    print(f"written: {OUT_FILE}")


if __name__ == "__main__":
    main()
