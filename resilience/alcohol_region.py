"""Region 1 of the liver map (partial_pooling.py, 3 years, same follow-up): alcohol patients who get liver disease more
often than expected, also with hepatitis and other liver signs in the risk model. What does the map know there?

Fixed before looking at the results (2026-12-27, yy chose this follow-up):
  1. A specific group, or alcohol in general?   observed against expected X-free (log odds) in region 1, in the other
     high-risk patients with an alcohol code, and in the high-risk patients without one. The region was chosen on the
     train patients, so the test region 1 against other alcohol patients uses validation + test only.
  2. What does the map know beyond the codes?   the risk model is refitted by partial_pooling.py with
       sev_   how severe the alcohol use is: visits with an alcohol code (all, last year), days since the last one,
              dependence, withdrawal, thiamine, withdrawal drugs, relapse drugs, all visits of the last year
       blab_  blood tests: FIB-4, AST / ALT, MCV, RDW, albumin, INR, GGT, alkaline phosphatase, sodium, magnesium, ethanol
     and u of region 1 is read again. If u goes to 0 with one group, that group is what the map knows.
  3. Who stays X-free?   the same features, X-free against converters, adjusted for p_i: inside region 1 (all splits) and,
     as a replication, among the other high-risk alcohol patients. Benjamini-Hochberg over the features.
  4. Was the damage already there?   FIB-4 at T (> 2.67 = probable advanced fibrosis; FIB-4 = age x AST / (platelets x
     sqrt(ALT)), units years, IU/L, 10^9/L), days to the first liver code and its kind, liver tests of the X-free after T.

Everything is measured at or before T, except the lines marked "after T" (description only, not a cause).
Only aggregates are printed or written. A share is shown only when both outcome groups have >= 10 patients with and
without the property; otherwise both halves are left empty.
Outputs: <out>/resilience/pooling/alcohol_{groups,profile,features,timing}.csv; cache/extra_alcohol.parquet (patient-level)

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python alcohol_region.py --build
  python partial_pooling.py --diseases liver --outcome-horizon 1095 --same-follow-up --n-sim 0 --extra-risk hepatitis liver_signs --extra-cols sev_
  python partial_pooling.py ... --extra-cols blab_          and          --extra-cols sev_ blab_
  python alcohol_region.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))

REGION, HORIZON = 1, 1095
MEMBERS = "members_liver_h1095_fu_x-hepatitis.parquet"          # regions do not depend on the risk model
ALCOHOL = [[10, "^F10"], [9, "^30[35]0"], [9, "^303"], [9, "^291"]]
CODES = {"dependence": [[10, "^F102"], [9, "^303"]],
         "withdrawal": [[10, "^F10[129]3"], [9, "^2910"], [9, "^29181"]],
         "remission": [[10, "^F1021"], [10, "^F1011"], [9, "^303[09]3"], [9, "^30503"]],
         "nerve_or_stomach": [[10, "^G621"], [10, "^K292"], [9, "^3575"], [9, "^5353"]]}
DRUGS = {"thiamine": "thiamine", "withdrawal_drug": "diazepam|valium|chlordiazepoxide|librium|phenobarbital",
         "relapse_drug": "naltrexone|acamprosate|disulfiram"}
LABS = {"mcv": r"^MCV$", "rdw": r"^RDW$", "albumin": r"^Albumin$", "inr": r"^INR\(PT\)$", "ggt": r"^Gamma Glutamyltransferase$",
        "alk_phos": r"^Alkaline Phosphatase$", "sodium": r"^Sodium$", "magnesium": r"^Magnesium$", "ethanol": r"^Ethanol$"}
AST, ALT, PLATELETS = "lab_50878", "lab_50861", "lab_51265"     # columns of cache/risk.parquet (last value at or before T)
KINDS = {"alcoholic liver disease": [[10, "^K70"], [9, "^571[0-3]"]], "cirrhosis, not alcoholic": [[10, "^K74"], [9, "^571[56]"]],
         "portal hypertension or liver failure only": [[10, "^K721"], [10, "^K766"], [9, "^5723"]]}


def last_before(pts, ev, name):
    """Per point: day of the last event at or before T, number of events up to T and in the last 365 days."""
    e = ev.select("subject_id", pl.col("day").cast(pl.Int64)).unique().sort("subject_id", "day")
    e = e.with_columns(pl.int_range(1, pl.len() + 1).over("subject_id").alias("_n")).sort("day")
    p = pts.select("point_id", "subject_id", pl.col("T_day").cast(pl.Int64).alias("T")).with_columns(pl.col("T").sub(365).alias("T0"))
    a = p.sort("T").join_asof(e.with_columns(pl.col("day").alias("_day")), left_on="T", right_on="day", by="subject_id",
                              strategy="backward", check_sortedness=False)
    b = p.sort("T0").join_asof(e, left_on="T0", right_on="day", by="subject_id", strategy="backward", check_sortedness=False)
    a, b = a.sort("point_id"), b.sort("point_id")
    n, n0 = a["_n"].fill_null(0).to_numpy(), b["_n"].fill_null(0).to_numpy()
    return pl.DataFrame({f"{name}_n": n, f"{name}_n_year": n - n0, f"{name}_since": a["T"] - a["_day"]})


def fib4(age, ast, alt, platelets):
    with np.errstate(divide="ignore", invalid="ignore"):
        v = age * ast / (platelets * np.sqrt(alt))
    return np.where((ast > 0) & (alt > 0) & (platelets > 0), v, np.nan)


def build(pts, risk, src, items, labs):
    """Severity (sev_) and blood test (blab_) columns of every point, all at or before T."""
    from build_labels import code_days, day_of
    drugs = src["drugs"].select("subject_id", day_of(pl.col("time")).alias("day"), "drug")
    f = [pts.select("point_id")]
    f.append(last_before(pts, code_days(src["dx"], ALCOHOL), "sev_alcohol"))
    f.append(last_before(pts, src["episodes"].filter(pl.col("kind").is_in(["admission", "ed_only"]))
                         .select("subject_id", pl.col("start_day").alias("day")), "sev_visits").drop("sev_visits_since"))
    for n, c in CODES.items():
        f.append(last_before(pts, code_days(src["dx"], c), f"sev_{n}").select(f"sev_{n}_n"))
    for n, rx in DRUGS.items():
        f.append(last_before(pts, drugs.filter(pl.col("drug").str.contains(rx)), f"sev_{n}").select((pl.col(f"sev_{n}_n") > 0).cast(pl.Int8).alias(f"sev_{n}")))
    p = pts.select("point_id", "subject_id", pl.col("T_day").cast(pl.Int64).alias("T")).sort("T")
    for n, ids in items.items():
        s = (labs.filter(pl.col("itemid").is_in(ids) & pl.col("value").is_not_null()).sort("subject_id", "time")
                 .select("subject_id", day_of(pl.col("time")).cast(pl.Int64).alias("day"), pl.col("value").alias(f"blab_{n}"),
                         pl.col("value").cum_max().over("subject_id").alias(f"blab_{n}_max"), pl.col("value").cum_min().over("subject_id").alias(f"blab_{n}_min"))
                 .group_by("subject_id", "day", maintain_order=True).last().sort("day"))
        f.append(p.join_asof(s, left_on="T", right_on="day", by="subject_id", strategy="backward", check_sortedness=False)
                  .sort("point_id").select(f"blab_{n}", f"blab_{n}_max", f"blab_{n}_min"))
    ast, alt, plt = (risk[c].cast(pl.Float64).to_numpy() for c in (AST, ALT, PLATELETS))
    age = pts["T_day"].to_numpy() / 365.25
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(alt > 0, ast / alt, np.nan)
    f.append(pl.DataFrame({"blab_fib4": fib4(age, ast, alt, plt), "blab_ast_alt": ratio}).fill_nan(None))
    return pl.concat(f, how="horizontal")


def excess(z, eta):
    """Observed against expected X-free as a log odds shift, with its standard error (> 0 = more X-free)."""
    from partial_pooling import fit_fixed
    b, cov, _ = fit_fixed(z, np.ones((len(z), 1)), eta)
    return float(b[0]), float(np.sqrt(cov[0, 0]))


def halves(hit, z, base):
    """Shares among the converters and the X-free of base, both or none (>= 10 patients on each side of both)."""
    cells = [int((hit & base & (z == o)).sum()) for o in (0, 1)] + [int((~hit & base & (z == o)).sum()) for o in (0, 1)]
    if min(cells) < 10:
        return None, None
    return cells[0] / (cells[0] + cells[2]), cells[1] / (cells[1] + cells[3])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--build", action="store_true", help="only write cache/extra_alcohol.parquet")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    from bert_data import load_yaml
    from build_labels import code_days, load_sources, part_events, read_raw
    from partial_pooling import bh, fit_fixed
    from scipy.special import logit
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    od = out / rcfg["out_dir"] / "pooling"
    pts = pl.read_parquet(out / rcfg["out_dir"] / "points.parquet").sort("point_id")
    risk = pl.read_parquet(od / "cache" / "risk.parquet").sort("point_id")
    src = load_sources(out, rcfg, ["t2d", "liver"])             # t2d: its sources hold every drug name

    if args.build:
        d = read_raw(Path(rcfg["raw"]["hosp"]) / "d_labitems.csv.gz", ["itemid", "label", "fluid"]).filter(pl.col("fluid") == "Blood").collect()
        items = {n: d.filter(pl.col("label").str.contains(rx))["itemid"].to_list() for n, rx in LABS.items()}
        print("lab items:", items)
        assert all(items.values()), "a blood test was not found in d_labitems"
        labs = part_events(out, "labevents", [i for v in items.values() for i in v]).collect()
        t = build(pts, risk, src, items, labs)
        t.write_parquet(od / "cache" / "extra_alcohol.parquet")
        print("share of points with a value: " + ", ".join(f"{c} {1 - t[c].null_count() / t.height:.0%}" for c in t.columns if c.startswith("blab_") and c[-4:] not in ("_max", "_min")))
        return

    m = pl.read_parquet(od / "cache" / MEMBERS)
    i, z, tr = m["point_id"].to_numpy(), m["z"].to_numpy().astype(int), (m["split"] == "train").to_numpy()
    eta, ho = logit(m["expected"].to_numpy()), (m["split"] != "train").to_numpy()
    X = pl.read_parquet(od / "cache" / "extra_alcohol.parquet").sort("point_id")[i]
    T = pts["T_day"].to_numpy()[i].astype(np.int64)
    r1, alc = m["region"].to_numpy() == REGION, X["sev_alcohol_n"].to_numpy() > 0
    G = {"region 1": r1, "region 1, alcohol code": r1 & alc, "other regions, alcohol code": ~r1 & alc, "no alcohol code": ~r1 & ~alc}
    if any((r1 & ~alc & (z == o)).sum() < 10 for o in (0, 1)):   # the difference of the two groups would show a small count
        n = int((r1 & alc).sum()) / int(r1.sum())
        print(f"region 1: {'more than 95 %' if n > 0.95 else f'about {n:.0%}'} have an alcohol code; not shown as its own group")
        del G["region 1, alcohol code"]

    # 1. a specific group, or alcohol in general?  held-out level shift removed, as in partial_pooling.held_out
    shift = excess(z[ho], eta[ho])[0]
    rows, est = [], {}
    for name, s in G.items():
        for sp, k, e in [("train", s & tr, eta), ("held-out", s & ho, eta + shift)]:
            conv = int((1 - z[k]).sum())
            if min(conv, int(z[k].sum())) < 10:
                rows.append({"group": name, "split": sp})
                continue
            b, se = excess(z[k], e[k])
            est[name, sp] = b, se
            rows.append({"group": name, "split": sp, "patients": int(k.sum()), "xfree": float(z[k].mean()),
                         "expected": float((1 / (1 + np.exp(-e[k]))).mean()), "excess": b, "lo": b - 1.96 * se, "hi": b + 1.96 * se})
    a, b = est.get(("region 1", "held-out")), est.get(("other regions, alcohol code", "held-out"))
    if a and b:
        d_, se = a[0] - b[0], np.hypot(a[1], b[1])
        print(f"region 1 against other alcohol patients, held-out: difference {d_:.2f} ({d_ - 1.96 * se:.2f} to {d_ + 1.96 * se:.2f}), p {2 * norm.sf(abs(d_ / se)):.2g}")
    groups = pl.DataFrame(rows, infer_schema_length=None)

    # features: yes / no ones as they are, numbers also as a value per standard deviation
    num = lambda c: X[c].cast(pl.Float64).fill_null(np.nan).to_numpy()  # noqa: E731
    age = T / 365.25
    F = {"dependence code": num("sev_dependence_n") > 0, "withdrawal code": num("sev_withdrawal_n") > 0, "remission code": num("sev_remission_n") > 0,
         "alcohol nerve or stomach damage": num("sev_nerve_or_stomach_n") > 0, "thiamine": num("sev_thiamine") > 0, "withdrawal drug": num("sev_withdrawal_drug") > 0,
         "relapse drug": num("sev_relapse_drug") > 0, "female": risk["female"].to_numpy()[i] == 1, "FIB-4 > 2.67": num("blab_fib4") > 2.67}
    N = {"age": age, "alcohol visits": np.log1p(num("sev_alcohol_n")), "alcohol visits, last year": np.log1p(num("sev_alcohol_n_year")),
         "all visits, last year": np.log1p(num("sev_visits_n_year")), "FIB-4 (log)": np.log(num("blab_fib4")), "AST / ALT (log)": np.log(num("blab_ast_alt")),
         "AST (log)": np.log(np.maximum(risk[AST].cast(pl.Float64).fill_null(np.nan).to_numpy()[i], 1)),
         "platelets": risk[PLATELETS].cast(pl.Float64).fill_null(np.nan).to_numpy()[i], "bilirubin (log)": np.log(np.maximum(risk["lab_50885"].cast(pl.Float64).fill_null(np.nan).to_numpy()[i], .1))}
    N |= {n: num(f"blab_{c}") for n, c in [("MCV", "mcv"), ("RDW", "rdw"), ("albumin", "albumin"), ("INR", "inr"), ("sodium", "sodium"), ("magnesium", "magnesium")]}
    N |= {n: np.log(np.maximum(num(f"blab_{c}"), 1)) for n, c in [("GGT (log)", "ggt"), ("alkaline phosphatase (log)", "alk_phos"), ("highest ethanol (log)", "ethanol_max")]}

    # 2. profile of the groups, at T
    prof = []
    for name, s in G.items():
        for f, h in F.items():
            has = s & (np.isfinite(num("blab_fib4")) if f.startswith("FIB") else True)
            k, n = int((h & has).sum()), int(has.sum())
            prof.append({"group": name, "feature": f, "patients": n, "share": k / n if min(k, n - k) >= 10 else None})
        for f, v in N.items():
            ok = s & np.isfinite(v)
            if ok.sum() >= 40:
                q = np.percentile(np.expm1(v[ok]) if "visits" in f else np.exp(v[ok]) if "(log)" in f else v[ok], [25, 50, 75])
                prof.append({"group": name, "feature": f, "patients": int(ok.sum()), "q25": q[0], "median": q[1], "q75": q[2]})
    profile = pl.DataFrame(prof, infer_schema_length=None)

    # 3. X-free against converters, adjusted for p_i: log odds ratio per property, or per standard deviation
    rows = []
    for name in ["region 1", "other regions, alcohol code"]:
        s, part = G[name], []
        for f, v in {**F, **N}.items():
            binary = f in F
            x = v.astype(float)
            if f == "FIB-4 > 2.67":
                x = np.where(np.isfinite(num("blab_fib4")), x, np.nan)
            k = s & np.isfinite(x)
            row = {"group": name, "feature": f, "patients": int(k.sum())}
            if min(z[k].sum(), (1 - z[k]).sum()) < 10 or x[k].std() == 0:
                continue
            c, y = halves(x == 1, z, k) if binary else (None, None)
            if binary and c is None:                              # too few patients: not tested
                rows.append(row | {"too_few": True})
                continue
            xs = x[k] if binary else (x[k] - x[k].mean()) / x[k].std()
            b, cov, _ = fit_fixed(z[k], np.column_stack([np.ones(k.sum()), eta[k], xs]))
            se = np.sqrt(cov[2, 2])
            row |= {"per": "yes / no" if binary else "1 SD", "converters": c, "xfree": y, "or_xfree": float(np.exp(b[2])),
                    "lo": float(np.exp(b[2] - 1.96 * se)), "hi": float(np.exp(b[2] + 1.96 * se)), "p": float(2 * norm.sf(abs(b[2] / se))), "too_few": False}
            if not binary:
                med = [float(np.median(x[k & (z == o)])) for o in (0, 1)]
                back = np.expm1 if "visits" in f else np.exp if "(log)" in f else (lambda q: q)
                row |= {"converters": float(back(med[0])), "xfree": float(back(med[1]))}
            part.append(row)
        for r_, q in zip(part, bh([r_["p"] for r_ in part])):
            r_["q"] = float(q)
        rows += part
    features = pl.DataFrame(rows, infer_schema_length=None)

    # 4. was the damage already there, and what happened after T
    dx, sid = src["dx"], pts["subject_id"].to_numpy()[i]
    liver = dx.join(pl.concat([code_days(dx, c).with_columns(pl.lit(k).alias("kind")) for k, c in KINDS.items()]).unique(), on=["subject_id", "day"]
                    ).select("subject_id", "day", "kind").unique()
    first = liver.filter(pl.col("day") == pl.col("day").min().over("subject_id")).group_by("subject_id").agg(pl.col("day").first(), pl.col("kind"))
    who = pl.DataFrame({"subject_id": sid}).join(first, on="subject_id", how="left", maintain_order="left")
    days = who["day"].cast(pl.Float64).fill_null(np.nan).to_numpy() - T
    kinds = who["kind"].to_list()
    has_kind = {k: np.array([bool(v) and k in v for v in kinds]) for k in KINDS}
    alc_after = pl.DataFrame({"subject_id": sid, "T": T}).with_row_index("_r").join(code_days(dx, ALCOHOL), on="subject_id").filter(
        (pl.col("day") > pl.col("T")) & (pl.col("day") <= pl.col("T") + 365))["_r"].unique().to_numpy()
    after = np.zeros(len(i), bool)
    after[alc_after] = True
    status = (pl.read_parquet(out / rcfg["out_dir"] / "labels_long.parquet").filter((pl.col("horizon") == HORIZON) & (pl.col("disease") == "liver"))
                .sort("point_id")["status"].to_numpy()[i])
    fib = num("blab_fib4")
    rows = []
    for name, s in G.items():
        conv, free = s & (z == 0), s & (z == 1)
        n = int(conv.sum())
        if n < 20:
            continue
        cell = lambda hit, base: (lambda k, n_: k / n_ if min(k, n_ - k) >= 10 else None)(int((hit & base).sum()), int(base.sum()))  # noqa: E731
        q = np.percentile(days[conv], [25, 50, 75])
        late = s & ~(days <= 365)                                 # still X-free after one year, so both had the same time to drink
        c_, y_ = halves(fib > 2.67, z, s & np.isfinite(fib))
        a_, b_ = halves(after, z, late)
        rows.append({"group": name, "converters": n, "days_q25": q[0], "days_median": q[1], "days_q75": q[2], "within_90_days": cell(days <= 90, conv)}
                    | {k: cell(h, conv) for k, h in has_kind.items()}
                    | {"fib4_high_converters": c_, "fib4_high_xfree": y_, "after_T_alcohol_code_year1_converters": a_, "after_T_alcohol_code_year1_xfree": b_,
                       "after_T_xfree_tested": cell(status != "untested", free),
                       "after_T_xfree_abnormal_among_tested": cell(status == "tested_abnormal", free & (status != "untested"))})
    timing = pl.DataFrame(rows, infer_schema_length=None)

    for name, df in [("groups", groups), ("profile", profile), ("features", features), ("timing", timing)]:
        df.write_csv(od / f"alcohol_{name}.csv", float_precision=4)
        with pl.Config(tbl_rows=120, tbl_cols=30, tbl_width_chars=250, float_precision=3, fmt_str_lengths=45):
            print(name, df)


if __name__ == "__main__":
    main()
