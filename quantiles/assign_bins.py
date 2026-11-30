"""Step 6: assign each event its quantile bin, Q1 to Q10 or "unknown" (memory-safe version).

Input:  OUT/events.parquet
        OUT/quantiles/quantile_cutpoints.parquet  (from build_cutpoints.py: kind and cut points per token and unit)
        OUT/quantiles/quantile_levels.parquet     (from build_cutpoints.py: mid-rank bin per value, boolean / ordinal)
Output: OUT/events_binned.parquet = every original event column, plus
          ontology_version  "ICD-9" / "ICD-10" or null (null for every event with the label token key)
          label             readable name (lower case)
          code              replaced by the token's code (null with the label token key)
          raw_code          the source code, kept in both modes
          event_row         unique row number of the event (used by the thinning step)
          quantile_bin      "Q1".."Q10", "unknown" or null, by the kind of the (token, unit) pair:
                              continuous  decile from the cut points, middle bin when cut points are equal
                              boolean, ordinal  mid-rank bin of the value (quantile_levels)
                              rare        "unknown" (fewer than 100 values)
                              constant    null: concept token only, like an event with no number
                            null also for an event with no finite numeric value

Decile rule (continuous), with lt = number of cut points < x and le = number of cut points <= x:
  bin = 1 + floor((lt + le) / 2)
  - no equal cut points: the old rule, Q1 if x <= cut_1, Qk if cut_(k-1) < x <= cut_k, Q10 if x > cut_9
  - x equal to several cut points (cut_1..cut_6 = 0.01): the middle of those bins (Q4), not the lowest (Q1)

The master table (bert/build_bert_master.ipynb) writes the quantile, [VALUE] and unit tokens only when
quantile_bin is not null, so a constant flag becomes a concept token alone.

Memory plan: the events are processed in N_BUCKETS groups of patients, one group at a time,
each written to a small temporary file. The files are then joined into one file in a streaming pass.

Usage (PowerShell):
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\quantiles
  python assign_bins.py
"""
import json
import shutil
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vocabulary"))
import build_vocabulary as bv  # noqa: E402

CUT_COLS = [f"cut_{k}" for k in range(1, 10)]
EVENTS = bv.OUT / "events.parquet"
CUTS = bv.OUT / "quantiles" / "quantile_cutpoints.parquet"
LEVELS = bv.OUT / "quantiles" / "quantile_levels.parquet"
Q_INFO = bv.OUT / "quantiles" / "quantiles_info.json"
OUT_FILE = bv.OUT / "events_binned.parquet"
PARTS = bv.OUT / "quantiles" / "_binned_parts"
N_BUCKETS = 64  # raise it if one bucket still runs out of memory


def key_with_unit(df):
    """Join key: the vocabulary key plus the unit. Internal only, never written."""
    return df.with_columns(
        pl.concat_str([
            pl.col("source"), pl.lit("\x1f"),
            pl.col("ontology_version").fill_null("\x00"), pl.lit("\x1f"),
            pl.col("label"), pl.lit("\x1f"),
            pl.col("code").fill_null("\x00"), pl.lit("\x1f"),
            pl.col("unit").fill_null("\x00"),
        ]).alias("_ku")
    )


def q_token(k):
    """Bin number (integer expression) -> "Q1".."Q10"."""
    return pl.concat_str(pl.lit("Q"), k.cast(pl.String))


def bin_events(events_bucket, labels, cuts, levels, key_mode):
    """Add the token columns (as in the vocabulary), the numeric value and the bin to one bucket of events."""
    ev = (events_bucket
          .with_columns(pl.col("icd_version").fill_null(0).cast(pl.Int64).alias("_ver"))
          .join(labels, on=["source", "code", "_ver"], how="left"))
    ev = bv.token_columns(ev, key_mode)          # ontology_version, label, code, raw_code: same rule as the vocabulary

    x = pl.col("value").cast(pl.Float64, strict=False)
    ev = ev.with_columns(pl.when(x.is_finite()).then(x).alias("x"))   # text, NaN and inf: no number
    ev = (key_with_unit(ev)
          .join(cuts, on="_ku", how="left")
          .join(levels, on=["_ku", "x"], how="left"))

    lt = pl.sum_horizontal([(pl.col("x") > pl.col(c)).cast(pl.Int64) for c in CUT_COLS])
    le = pl.sum_horizontal([(pl.col("x") >= pl.col(c)).cast(pl.Int64) for c in CUT_COLS])
    decile = 1 + (lt + le) // 2
    kind = pl.col("kind")
    has_level = kind.is_in(["boolean", "ordinal"]) & pl.col("level_bin").is_not_null()
    bin_expr = (pl.when(pl.col("x").is_null()).then(pl.lit(None, pl.String))
                .when(kind == "constant").then(pl.lit(None, pl.String))           # concept token only
                .when(kind == "continuous").then(q_token(decile))
                .when(has_level).then(q_token(pl.col("level_bin")))
                .otherwise(pl.lit("unknown")))                                    # rare, or no row in the tables
    return ev.with_columns(bin_expr.alias("quantile_bin"))


def main():
    PARTS.mkdir(parents=True, exist_ok=True)

    key_mode = bv.saved_key_mode()
    q_mode = json.loads(Q_INFO.read_text())["token_key"] if Q_INFO.exists() else "code"
    if q_mode != key_mode:
        raise SystemExit(f"the vocabulary uses the {key_mode} token key but the cut points the {q_mode} key: "
                         "rerun build_cutpoints.py first")
    print(f"token key: {key_mode}", flush=True)
    labels = bv.dictionary_labels(key_mode).collect()
    cuts = key_with_unit(pl.scan_parquet(CUTS)).select("_ku", "kind", *CUT_COLS).collect()
    levels = (key_with_unit(pl.scan_parquet(LEVELS))
              .select("_ku", "x", pl.col("bin").cast(pl.Int64).alias("level_bin")).collect())

    events = pl.scan_parquet(EVENTS)
    original_cols = events.collect_schema().names()
    events = events.with_row_index("event_row")
    final_cols = [*original_cols, "ontology_version", "label", "raw_code", "event_row", "quantile_bin"]

    for b in range(N_BUCKETS):
        part = events.filter((pl.col("subject_id").hash(seed=3) % N_BUCKETS) == b)
        out = (bin_events(part, labels.lazy(), cuts.lazy(), levels.lazy(), key_mode)
               .select(final_cols)
               .collect(engine="streaming"))
        out.write_parquet(PARTS / f"b{b:02d}.parquet")
        print(f"bins: bucket {b + 1}/{N_BUCKETS} done ({out.height:,} events)", flush=True)

    # join the bucket files into one file (no join, streamed)
    (pl.scan_parquet(PARTS / "*.parquet")
       .sink_parquet(OUT_FILE, engine="streaming"))
    shutil.rmtree(PARTS, ignore_errors=True)

    counts = (pl.scan_parquet(OUT_FILE).group_by("quantile_bin").len()
              .sort("quantile_bin").collect(engine="streaming"))
    print(counts)
    print(f"written: {OUT_FILE}")


if __name__ == "__main__":
    main()
