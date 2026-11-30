"""Step 5: distribution check and quantile bins for every numeric (token, unit) pair, from the whole cohort.

Uses the same tokens as the vocabulary (imported from vocabulary/build_vocabulary.py), with the token key
saved by build_vocabulary.py (code or label, vocab_info.json), so the keys match vocab.parquet exactly.

Rules:
  - all numeric events (labs, vitals, chart values, ICU inputs and outputs), not only labs
  - one check and one set of bins per (source, ontology_version, label, code, unit)
  - computed on all patients in the cohort (no split), on the finite numeric values

1. Distribution check, per (token, unit):
     n            number of numeric values
     n_distinct   number of distinct values
     top_share    share of the most frequent value
   kind = the first rule that applies:
     rare         n < MIN_VALUES_UNIT                     bin "unknown" (too few values to place a value)
     constant     n_distinct = 1                          no bin: concept token only (a flag always recorded as 1)
     boolean      n_distinct = 2                          mid-rank bin per value
     ordinal      3 <= n_distinct <= MAX_LEVELS           mid-rank bin per value (scores, settings: Braden 1-4)
     continuous   n_distinct > MAX_LEVELS                 deciles from 9 cut points

2. Mid-rank bin of a value x (boolean, ordinal): the middle of the percentile range x occupies.
     p_mid(x) = (values < x + values == x / 2) / n,   bin = ceil(10 * p_mid), clipped to 1..10
   Integer arithmetic, so a boundary such as p_mid = 0.3 never rounds up by a float error.
   Example, Braden activity 1 / 2 / 3 / 4 with 62 / 20 / 12 / 6 % of the values: Q4 / Q8 / Q9 / Q10
   (the old decile rule gave Q1 / Q7 / Q9 / Q10).

3. Cut points (continuous): cut_k is the value below which k/10 of the values lie (linear interpolation).
   assign_bins.py gives bin = 1 + floor((#cuts < x + #cuts <= x) / 2): the old rule when no cut points are
   equal, the middle bin when one value fills several deciles (a detection limit, a common setting).

Outputs, OUT/quantiles/ (aggregates per token and unit, no patient-level data):
  quantile_cutpoints.parquet and .csv   one row per (token, unit):
                                        source, ontology_version, label, code, unit, n, n_distinct, top_share,
                                        kind, cut_1 ... cut_9 (cut points only for continuous pairs)
  quantile_levels.parquet and .csv      one row per value of a boolean or ordinal pair:
                                        source, ontology_version, label, code, unit, x, n_x, share, bin
  quantiles_info.json                   the token key used; assign_bins.py refuses a different one

Usage (PowerShell):
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\quantiles
  python build_cutpoints.py
"""
import json
import sys
from pathlib import Path

import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vocabulary"))
import build_vocabulary as bv  # noqa: E402

OUT_Q = bv.OUT / "quantiles"
TMP = OUT_Q / "_numeric_tmp.parquet"
INFO = OUT_Q / "quantiles_info.json"
MIN_VALUES_UNIT = 100
MAX_LEVELS = 10                      # more distinct values -> continuous; the 11-30 list is printed for a check
CUTS = [k / 10 for k in range(1, 10)]
CUT_COLS = [f"cut_{k}" for k in range(1, 10)]
KU = bv.KEY_COLS + ["unit"]          # token key + unit
LEVEL_KINDS = ["boolean", "ordinal"]


def write_numeric(key_mode):
    """One streaming pass: finite numeric values as Float64 with their keys, to a temporary file."""
    tokens = bv.add_key(bv.tokenize(pl.scan_parquet(bv.OUT / "events.parquet"),
                                    bv.dictionary_labels(key_mode), key_mode))
    (tokens.filter(pl.col("value").is_not_null())
     .select("_key", *bv.KEY_COLS, "unit",
             pl.col("value").cast(pl.Float64, strict=False).alias("x"))
     .filter(pl.col("x").is_finite())                  # drops text values ("120/80"), NaN and inf
     .sink_parquet(TMP, engine="streaming"))
    print("numeric values written to temporary file", flush=True)


def classify(n, n_distinct):
    """Kind of distribution of a (token, unit) pair: the first rule that applies."""
    return (pl.when(n < MIN_VALUES_UNIT).then(pl.lit("rare"))
            .when(n_distinct == 1).then(pl.lit("constant"))
            .when(n_distinct == 2).then(pl.lit("boolean"))
            .when(n_distinct <= MAX_LEVELS).then(pl.lit("ordinal"))
            .otherwise(pl.lit("continuous")))


def mid_rank_bins(counts):
    """counts: one row per (token, unit, x) with n_x values. Adds share and the mid-rank bin of each value."""
    n_total = pl.col("n_x").sum().over(KU)
    below = pl.col("n_x").cum_sum().over(KU) - pl.col("n_x")          # values strictly below x
    # bin = ceil(10 * (below + n_x / 2) / n_total), in integers: ceil(a / b) = (a + b - 1) // b
    a = 10 * (2 * below + pl.col("n_x"))
    b = 2 * n_total
    return (counts.sort([*KU, "x"], nulls_last=True)                   # cum_sum runs in x order
            .with_columns(share=pl.col("n_x") / n_total,
                          bin=((a + b - 1) // b).clip(1, 10).cast(pl.Int8)))


def distribution():
    """Check and bins per (token, unit), bucket by bucket.

    Buckets are by token: all values of one token sit in one bucket, because counts of distinct values and
    deciles cannot be added across buckets.
    """
    stats, levels = [], []
    for b in range(bv.N_BUCKETS):
        part = (pl.scan_parquet(TMP)
                .filter((pl.col("_key").hash(seed=7) % bv.N_BUCKETS) == b)
                .collect(engine="streaming"))
        counts = part.group_by([*KU, "x"]).agg(pl.len().cast(pl.Int64).alias("n_x"))
        prof = (counts.group_by(KU)
                .agg(pl.col("n_x").sum().alias("n"),
                     pl.len().cast(pl.Int64).alias("n_distinct"),
                     (pl.col("n_x").max() / pl.col("n_x").sum()).alias("top_share"))
                .with_columns(classify(pl.col("n"), pl.col("n_distinct")).alias("kind")))

        # cut points only for continuous pairs
        cont = prof.filter(pl.col("kind") == "continuous").select(KU)
        cuts = (part.join(cont, on=KU, how="semi", nulls_equal=True)
                .group_by(KU)
                .agg(*[pl.col("x").quantile(q, interpolation="linear").alias(c) for q, c in zip(CUTS, CUT_COLS)]))
        stats.append(prof.join(cuts, on=KU, how="left", nulls_equal=True))

        # mid-rank bins for boolean and ordinal pairs
        disc = prof.filter(pl.col("kind").is_in(LEVEL_KINDS)).select(KU)
        levels.append(mid_rank_bins(counts.join(disc, on=KU, how="semi", nulls_equal=True)))
        print(f"distribution: bucket {b + 1}/{bv.N_BUCKETS} done", flush=True)

    stats = (pl.concat(stats, how="diagonal_relaxed")
             .select(*KU, "n", "n_distinct", "top_share", "kind", *CUT_COLS)
             .sort("n", descending=True))
    levels = pl.concat(levels).select(*KU, "x", "n_x", "share", "bin").sort([*KU, "x"], nulls_last=True)
    return stats, levels


def report(stats):
    """Pairs and values per kind, and the pairs just above MAX_LEVELS, to check the threshold by eye."""
    print(stats.group_by("kind").agg(pl.len().alias("pairs"), pl.col("n").sum().alias("values")).sort("kind"))
    near = (stats.filter((pl.col("n_distinct") > MAX_LEVELS) & (pl.col("n_distinct") <= 3 * MAX_LEVELS)
                         & (pl.col("kind") == "continuous"))
            .select("source", "label", "unit", "n", "n_distinct", "top_share")
            .sort("n", descending=True))
    print(f"continuous pairs with {MAX_LEVELS + 1}-{3 * MAX_LEVELS} distinct values (check MAX_LEVELS): {near.height}")
    print(near.head(30))
    tied = stats.filter(pl.col("kind") == "continuous").filter(
        pl.concat_list(CUT_COLS).list.n_unique() < len(CUT_COLS))
    print(f"continuous pairs with equal cut points (middle bin applies): {tied.height}")


def main():
    OUT_Q.mkdir(parents=True, exist_ok=True)
    key_mode = bv.saved_key_mode()
    print(f"token key (from the vocabulary): {key_mode}", flush=True)
    write_numeric(key_mode)
    stats, levels = distribution()
    stats.write_parquet(OUT_Q / "quantile_cutpoints.parquet")
    stats.write_csv(OUT_Q / "quantile_cutpoints.csv")
    levels.write_parquet(OUT_Q / "quantile_levels.parquet")
    levels.write_csv(OUT_Q / "quantile_levels.csv")
    INFO.write_text(json.dumps({"token_key": key_mode}, indent=2))
    TMP.unlink(missing_ok=True)
    report(stats)
    print(f"written: {stats.height:,} (token, unit) pairs, {levels.height:,} levels of boolean / ordinal pairs")


if __name__ == "__main__":
    main()
