"""Precision of the note tags from the hand check, counts only.

Reads <out>/resilience/notes_lists/validation_sample_claude.csv after a person filled claude_ok in Excel
(1 = the item is about X and its tag is right, 0 = wrong, ? = unsure). Only the columns disease, tag, historical,
claude_ok and clinician_check are read: no note text is opened. Writes validation_precision_claude.csv next to
it: per disease and tag, items checked, right, wrong, unsure, and precision with ? left out and with ? counted
as wrong (Wilson 95 % interval).

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_code"
  python note_precision.py
"""
import math
import os
from pathlib import Path

import polars as pl

COLS = ["disease", "tag", "historical", "claude_ok", "clinician_check"]


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main():
    nd = Path(os.environ.get("MIMIC_OUT", r"D:\MIMIC\out_code")) / "resilience" / "notes_lists"
    v = pl.read_csv(nd / "validation_sample_claude.csv", columns=COLS, infer_schema_length=0)
    v = v.with_columns(pl.col("claude_ok").fill_null("").str.strip_chars())
    rows = []
    for (dis, tag), g in v.group_by(["disease", "tag"], maintain_order=True):
        ok = g["claude_ok"].to_list()
        right, wrong, unsure = ok.count("1"), ok.count("0"), ok.count("?")
        n1, n2 = right + wrong, right + wrong + unsure
        lo1, hi1 = wilson(right, n1)
        lo2, hi2 = wilson(right, n2)
        rows.append({"disease": dis, "tag": tag, "items": g.height, "checked": n2, "right": right, "wrong": wrong,
                     "unsure": unsure, "precision": right / n1 if n1 else None, "lo": lo1, "hi": hi1,
                     "precision_unsure_wrong": right / n2 if n2 else None, "lo_uw": lo2, "hi_uw": hi2})
    out = pl.DataFrame(rows).sort("disease", "tag")
    out.write_csv(nd / "validation_precision_claude.csv")
    with pl.Config(tbl_rows=40, tbl_width_chars=200):
        print(out)
    print(f"written {nd / 'validation_precision_claude.csv'}")


if __name__ == "__main__":
    main()
