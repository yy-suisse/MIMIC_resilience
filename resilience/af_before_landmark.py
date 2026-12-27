"""Did the warfarin patients of the AF regions already have AF before the landmark T, without an AF code?

partial_pooling.py found two regions of high-r patients (3 years) with more new AF than expected; most of them take
warfarin. A patient with an AF code at or before T is already out (status prevalent), so this looks at what the codes
miss, always at or before T:
  AF in the notes      atrial fibrillation / flutter affirmed in the past medical history or discharge diagnosis lists
                       (MIMIC-IV-Ext Note Extract); share among the patients with at least one discharge summary
  rhythm drugs         amiodarone, sotalol, digoxin ... (diltiazem and metoprolol are left out: too many other uses)
  other reason for     venous clot (acute, old), clotting disorder, heart valve disease: warfarin without AF
  warfarin
and, for the converters, the days from T to the first AF code.
Groups: each flagged region, the warfarin users of the other regions, the high-risk patients without warfarin.
The same note check is done for every flagged region of liver.

Only aggregates are printed or written; a cell with fewer than 10 patients on either side is left empty.
Output: <out>/resilience/pooling/before_landmark.csv      patient-level data and note mentions stay in pooling/cache/

Usage (PowerShell), in this order:
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python af_before_landmark.py --extract          # note lists -> cache/mentions.parquet (af, liver)
  python partial_pooling.py --diseases af --outcome-horizon 1095 --same-follow-up --n-sim 0 --extra-risk anticoagulation
  python partial_pooling.py --diseases liver --outcome-horizon 1095 --same-follow-up --n-sim 0 --extra-risk hepatitis
  python af_before_landmark.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))

FLAGGED = {"af": [7, 24], "liver": [1, 38]}                      # regions of the 2026-12-27 run (k-means seed 0)
MEMBERS = {"af": "members_af_h1095_fu_x-anticoagulation.parquet",  # same regions as the base run: k-means never
           "liver": "members_liver_h1095_fu_x-hepatitis.parquet"}  # sees the outcome nor the risk model
RHYTHM_DRUGS = "amiodarone|sotalol|dofetilide|flecainide|propafenone|dronedarone|digoxin|pacerone|multaq|tikosyn"


def share(hit, base):
    """Share of the base with the property; empty when fewer than 10 on either side."""
    n, k = int(base.sum()), int((hit & base).sum())
    return k / n if min(k, n - k) >= 10 else None


def upper(hit, base):
    """For an empty share: an upper bound that does not give the count (k < 10 -> 10 / n)."""
    n, k = int(base.sum()), int((hit & base).sum())
    return 10 / n if k < 10 <= n else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extract", action="store_true", help="only read the note lists into cache/mentions.parquet")
    ap.add_argument("--extract-dir", default=r"D:\MIMIC\mimic-iv-ext-note-extract\1.0")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    from bert_data import load_yaml
    from build_labels import code_days, day_of, load_sources
    from note_audit import extract_lists
    from partial_pooling import in_notes_before
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    od = out / rcfg["out_dir"] / "pooling"
    pts = pl.read_parquet(out / rcfg["out_dir"] / "points.parquet").sort("point_id")

    if args.extract:
        men, nts = extract_lists(Path(args.extract_dir), Path(rcfg["raw"]["hosp"]), pts, ["af", "liver"])
        men.select("subject_id", "day", "disease", "tag", "section").write_parquet(od / "cache" / "mentions.parquet")   # no text kept
        nts.select("subject_id", "day").write_parquet(od / "cache" / "notes.parquet")
        return

    men, nts = pl.read_parquet(od / "cache" / "mentions.parquet"), pl.read_parquet(od / "cache" / "notes.parquet")
    T = pts["T_day"].to_numpy()

    def before(days):                                            # an event of the patient on or before T, per point
        first = days.group_by("subject_id").agg(pl.col("day").min().cast(pl.Int64).alias("_d"))
        d = pts.join(first, on="subject_id", how="left", maintain_order="left")["_d"].cast(pl.Float64).fill_null(np.inf).to_numpy()
        return d <= T

    has_note = before(nts)
    extra = pl.read_parquet(od / "cache" / "extra_risk.parquet").sort("point_id")
    x = {c: extra[c].to_numpy() == 1 for c in extra.columns if c != "point_id"}
    risk = pl.read_parquet(od / "cache" / "risk.parquet").sort("point_id")
    past_vte = risk["past_vte"].to_numpy() == 1
    src = load_sources(out, rcfg, ["t2d"])
    rhythm = before(src["drugs"].filter(pl.col("drug").str.contains(RHYTHM_DRUGS))
                                .select("subject_id", day_of(pl.col("time")).alias("day")))
    af_first = (code_days(src["dx"], rcfg["diseases"]["af"]["codes"]).group_by("subject_id")
                  .agg(pl.col("day").min().cast(pl.Int64).alias("_d")))
    to_af = (pts.join(af_first, on="subject_id", how="left", maintain_order="left")["_d"].cast(pl.Float64)
                .fill_null(np.nan).to_numpy() - T)

    rows = []
    for dis, flagged in FLAGGED.items():
        m = pl.read_parquet(od / "cache" / MEMBERS[dis])
        i, g, z = m["point_id"].to_numpy(), m["region"].to_numpy(), m["z"].to_numpy()
        noted = in_notes_before(pts, men, dis)[i]
        inside = np.isin(g, flagged)
        sel = {f"region {r}": g == r for r in flagged}
        if dis == "af":
            wf = x["x_warfarin"][i]
            assert not (to_af[i] <= 0).any(), "a high-risk AF point has an AF code at or before T"
            sel |= {"flagged regions, warfarin": inside & wf, "other regions, warfarin": ~inside & wf, "no warfarin": ~wf}
        else:
            sel["other regions"] = ~inside
        reason = past_vte[i] | x["x_old_clot"][i] | x["x_thrombophilia"][i] | x["x_heart_valve"][i]
        for name, s in sel.items():
            for who, keep in [("all", s), ("converters", s & (z == 0)), ("X-free", s & (z == 1))]:
                n = int(keep.sum())
                if who != "all" and min((s & (z == 0)).sum(), (s & (z == 1)).sum()) < 10:
                    continue                                     # the two halves would give the small count away
                row = {"disease": dis, "group": name, "patients": who, "n": n if n >= 10 else None}
                b = keep & has_note[i]
                row |= {"with_summary": share(has_note[i], keep), "disease_in_notes": share(noted, b), "disease_in_notes_below": upper(noted, b)}
                if dis == "af":
                    row |= {"warfarin": share(wf, keep), "clot": share(past_vte[i] | x["x_old_clot"][i], keep), "thrombophilia": share(x["x_thrombophilia"][i], keep),
                            "heart_valve": share(x["x_heart_valve"][i], keep), "no_other_reason": share(~reason, keep),
                            "rhythm_drug": share(rhythm[i], keep), "rhythm_drug_below": upper(rhythm[i], keep),
                            "notes_or_rhythm_drug": share(noted | rhythm[i], keep), "other_rhythm_code": share(x["x_other_rhythm"][i], keep)}
                    if who == "converters" and n >= 20:
                        t = to_af[i][keep]
                        row |= {"days_to_af_median": float(np.median(t)), "af_within_90_days": share(to_af[i] <= 90, keep)}
                rows.append(row)
            # X-free share without the patients whose notes already list the disease, against the expected share
            clean = s & ~noted
            if min((z[clean] == 1).sum(), (z[clean] == 0).sum(), (s & noted).sum()) >= 10:
                rows.append({"disease": dis, "group": name, "patients": "not in notes", "n": int(clean.sum()),
                             "xfree_all": float(z[s].mean()), "xfree": float(z[clean].mean())})
        a, b = inside & has_note[i], ~inside & has_note[i]
        if dis == "af":
            a, b = a & wf, b & wf
        t = [[int((noted & a).sum()), int((~noted & a).sum())], [int((noted & b).sum()), int((~noted & b).sum())]]
        print(f"{dis}: disease in the notes, flagged against other regions{' (warfarin users)' if dis == 'af' else ''}: "
              f"odds ratio {fisher_exact(t)[0]:.2f}, Fisher p {fisher_exact(t)[1]:.2g}")
    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_csv(od / "before_landmark.csv")
    with pl.Config(tbl_rows=60, tbl_cols=30, tbl_width_chars=260, float_precision=3):
        print(df)


if __name__ == "__main__":
    main()
