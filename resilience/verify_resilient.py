"""Checks 6 and 7 of the artifact tab "Verification of the mapping", on the confirmed resilient patients of check 5.

Groups (one map, one disease; validation and test points pooled; r at H = 365, top 5 % cut per split as in
verify_map.py; one point per patient, its first qualifying point; only patients alive and followed to T + 1095):
  R  confirmed resilient     top 5 % of r, X-free at 1 year and still X-free at 3 years
  C  high-r converters       top 5 % of r, X-free at 1 year, first X in (T + 365, T + 1095]
  P  high-r positives        top 5 % of r, first X in (T, T + 365]
  L  low-r X-free            rest of r, X-free at 1 year and at 3 years (reference)

Check 6  outcomes in (T, T + 1095]: admissions, ED visits without admission, ICU stays (count and share with at
         least one); crude, and standardised to R's age (5 bands) and sex mix. Death cannot be compared: R and L
         are alive at 3 years by definition, so all groups are restricted to survivors.
Check 7  protective / risk factors: ICD diagnosis categories (3 characters, per ICD version) and drugs (first word
         of the name, prescriptions and ED home medications) recorded at or before T, and labs: the last result of
         each lab at or before T in its top two (high) or bottom two (low) quantile bins. R vs C + P (same high r,
         X within 3 years) and R vs the general cohort (validation / test patients not prevalent at T, alive and
         followed to 3 years, first point; R included): share in each group, odds ratio (Haldane), Fisher p, Benjamini-Hochberg q.
         Only features present in at least 20 patients of the two groups; aggregates only.

Outputs: <out>/resilience/verify/<embedding>_<map>_outcomes.csv and _factors.csv.
Usage (PowerShell, MIMIC_OUT set):  python verify_resilient.py --embedding JEPA_D3_hist_z_code --map c_ctr
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import fisher_exact

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import load_sources, on_clock, read_raw, day_of  # noqa: E402
from score import patient_weights  # noqa: E402
from verify_map import XFREE, late_labels, prevalence_of, weighted_cut  # noqa: E402

LATE_END = 1095
GROUPS = ["R", "C", "P", "L"]
MIN_PATIENTS = 20


def groups_of(dis, lab365, late, pts, r_all):
    """Point-level group labels (or None) for one disease; first qualifying point per patient."""
    split, patient, T = pts["split"].to_numpy(), pts["subject_id"].to_numpy(), pts["T_day"].to_numpy()
    s365 = lab365["status"].to_numpy()
    sl = late["status"].to_numpy()
    grp = np.full(pts.height, "", dtype=object)
    for sp in ["val", "test"]:
        m = split == sp
        ev = m & np.isin(s365, ["positive"] + XFREE)
        cut = weighted_cut(r_all[ev], patient_weights(patient[ev]), 0.05)
        hi = m & (r_all >= cut)
        lo = m & (r_all < cut)
        xfree1 = np.isin(s365, XFREE)
        grp[hi & xfree1 & np.isin(sl, XFREE)] = "R"
        grp[hi & xfree1 & (sl == "positive")] = "C"
        grp[hi & (s365 == "positive")] = "P"
        grp[lo & xfree1 & np.isin(sl, XFREE)] = "L"
    df = pl.DataFrame({"point_id": pts["point_id"], "subject_id": patient, "T": T, "grp": grp.astype(str),
                       "age": pts["age_years"], "gender": pts["gender"]}).filter(pl.col("grp") != "")
    return df.sort("T").unique("subject_id", keep="first").with_columns(disease=pl.lit(dis))


def counts_in_window(df, events, name):
    """Number of events (subject_id, day) in (T, T + 1095] per row of df."""
    j = (df.select("point_id", "subject_id", "T").join(events, on="subject_id", how="inner")
           .filter((pl.col("day") > pl.col("T")) & (pl.col("day") <= pl.col("T") + LATE_END))
           .group_by("point_id").agg(pl.len().alias(name)))
    return df.join(j, on="point_id", how="left").with_columns(pl.col(name).fill_null(0))


def standardised(df, col, ref):
    """Mean of col standardised to the age-band x sex mix of the reference rows."""
    bands = lambda d: d.with_columns(band=pl.col("age").cut([40, 55, 65, 75]).cast(pl.String))  # noqa: E731
    d, rf = bands(df), bands(ref)
    w = rf.group_by("band", "gender").len().with_columns(w=pl.col("len") / pl.col("len").sum())
    m = d.group_by("band", "gender").agg(pl.col(col).mean().alias("m"))
    j = w.join(m, on=["band", "gender"], how="left")
    if j["m"].null_count():
        j = j.drop_nulls("m").with_columns(w=pl.col("w") / pl.col("w").sum())
    return float((j["w"] * j["m"]).sum())


def present_features(grp, feats):
    """Patients per feature among grp (subject_id, T): diagnoses and drugs ever at or before T; labs: the last result
    of each lab at or before T, as 'lab <label> high' / 'low' (normal results give no feature)."""
    codes, labs = feats
    c = (grp.join(codes, on="subject_id", how="inner").filter(pl.col("day") <= pl.col("T"))
            .select("subject_id", "feature").unique())
    l = (grp.join(labs, on="subject_id", how="inner").filter(pl.col("day") <= pl.col("T"))
            .sort("day").group_by("subject_id", "label").agg(pl.col("level").last())
            .filter(pl.col("level") != "normal")
            .select("subject_id", (pl.lit("lab ") + pl.col("label") + " " + pl.col("level")).alias("feature")))
    return pl.concat([c, l]).group_by("feature").len()


def compare(a, b, feats):
    """Features present at or before T: shares in a and b, Haldane odds ratio, Fisher p, BH q (all features with at
    least MIN_PATIENTS patients in a + b)."""
    present = lambda grp: present_features(grp, feats)  # noqa: E731
    f = (present(a).rename({"len": "x1"}).join(present(b).rename({"len": "x2"}), on="feature", how="full", coalesce=True)
           .with_columns(pl.col("x1", "x2").fill_null(0)).filter(pl.col("x1") + pl.col("x2") >= MIN_PATIENTS))
    na, nb = a.height, b.height
    rows = []
    for feat, x1, x2 in f.select("feature", "x1", "x2").iter_rows():
        orr = ((x1 + 0.5) * (nb - x2 + 0.5)) / ((na - x1 + 0.5) * (x2 + 0.5))
        rows.append({"feature": feat, "share_resilient": x1 / na, "share_other": x2 / nb, "odds_ratio": orr,
                     "p": fisher_exact([[x1, na - x1], [x2, nb - x2]])[1], "n_resilient": na, "n_other": nb})
    if rows:
        ps = np.array([r["p"] for r in rows])
        order = np.argsort(ps)
        q = np.empty_like(ps)
        q[order] = np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
        for r, qq in zip(rows, q):
            r["q_bh"] = float(min(qq, 1.0))
    return rows


def three_way(res, diag, cohort, feats):
    """Per feature: share in the general cohort, the diagnosed and the confirmed resilient; odds ratios of the
    diagnosed and of the resilient against the cohort, and of the resilient against the diagnosed (BH q)."""
    present = lambda grp: present_features(grp, feats)  # noqa: E731
    f = (present(cohort).rename({"len": "xc"})
           .join(present(diag).rename({"len": "xd"}), on="feature", how="full", coalesce=True)
           .join(present(res).rename({"len": "xr"}), on="feature", how="full", coalesce=True)
           .with_columns(pl.col("xc", "xd", "xr").fill_null(0))
           .filter((pl.col("xd") + pl.col("xr") >= MIN_PATIENTS) & (pl.col("xc") >= MIN_PATIENTS)))
    nc, nd, nr = cohort.height, diag.height, res.height
    o = lambda x1, n1, x2, n2: ((x1 + 0.5) * (n2 - x2 + 0.5)) / ((n1 - x1 + 0.5) * (x2 + 0.5))  # noqa: E731
    rows = []
    for feat, xc, xd, xr in f.select("feature", "xc", "xd", "xr").iter_rows():
        rows.append({"feature": feat, "share_cohort": xc / nc, "share_diagnosed": xd / nd, "share_resilient": xr / nr,
                     "or_diagnosed_vs_cohort": o(xd, nd, xc, nc), "or_resilient_vs_cohort": o(xr, nr, xc, nc),
                     "or_resilient_vs_diagnosed": o(xr, nr, xd, nd),
                     "p": fisher_exact([[xr, nr - xr], [xd, nd - xd]])[1], "n_cohort": nc, "n_diagnosed": nd, "n_resilient": nr})
    if rows:
        ps = np.array([r["p"] for r in rows])
        order = np.argsort(ps)
        q = np.empty_like(ps)
        q[order] = np.minimum.accumulate((ps[order] * len(ps) / np.arange(1, len(ps) + 1))[::-1])[::-1]
        for r, qq in zip(rows, q):
            r["q_resilient_vs_diagnosed"] = float(min(qq, 1.0))
            del r["p"]
    return rows


def lab_results(out, res_dir, pts):
    """Lab results of the validation / test patients: subject_id, day, label, quantile bin (cached). Read row group
    by row group from events_binned.parquet (too large to scan at once)."""
    path = res_dir / "verify" / "labs_valtest.parquet"
    if path.exists():
        return pl.read_parquet(path)
    import pyarrow.parquet as pq
    subjects = pl.Series(pts.filter(pl.col("split").is_in(["val", "test"]))["subject_id"].unique())
    f = pq.ParquetFile(out / "events_binned.parquet")
    parts = []
    for i in range(f.metadata.num_row_groups):
        t = pl.from_arrow(f.read_row_group(i, columns=["subject_id", "days_since_birth", "source", "label", "quantile_bin"]))
        t = t.filter((pl.col("source") == "labevents") & pl.col("quantile_bin").is_in(["Q1", "Q2", "Q9", "Q10", "Q3", "Q4", "Q5", "Q6", "Q7", "Q8"])
                     & pl.col("subject_id").is_in(subjects.implode()))
        if t.height:
            parts.append(t.select("subject_id", pl.col("days_since_birth").alias("day"), "label", "quantile_bin"))
        if i % 500 == 0:
            print(f"  labs: row group {i} / {f.metadata.num_row_groups}", flush=True)
    labs = pl.concat(parts)
    labs.write_parquet(path)
    return labs


def lab_features(labs):
    """Feature rows (subject_id, day, feature) with the day of each result; at use the LAST result at or before T
    decides: 'lab <label> high' (Q9-Q10) or 'lab <label> low' (Q1-Q2)."""
    return labs.with_columns(
        level=pl.when(pl.col("quantile_bin").is_in(["Q9", "Q10"])).then(pl.lit("high"))
                .when(pl.col("quantile_bin").is_in(["Q1", "Q2"])).then(pl.lit("low")).otherwise(pl.lit("normal")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--map", default="c_ctr")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    labels = pl.read_parquet(res_dir / "labels.parquet").filter((pl.col("horizon") == 365) & (pl.col("gap") == 0))
    scores = pl.read_parquet(res_dir / "scores" / args.embedding / args.map / "scores.parquet").filter(pl.col("horizon") == 365)
    late = late_labels(out, rcfg, res_dir, pts)
    t0 = time.time()
    src = load_sources(out, rcfg, list(rcfg["diseases"]))
    survive = (pts.select("point_id", "subject_id", pl.col("T_day").alias("T"))
                  .join(src["death_day"], on="subject_id", how="left").join(src["last_visit"], on="subject_id", how="left")
                  .filter(((pl.col("death_day") > pl.col("T") + LATE_END) | pl.col("death_day").is_null())
                          & (pl.col("last_visit") >= pl.col("T") + LATE_END))["point_id"])

    # outcome events: admissions, ED visits without admission, ICU stays (day since birth)
    eps = src["episodes"]
    adm = eps.filter(pl.col("kind") == "admission").select("subject_id", pl.col("start_day").cast(pl.Int64).alias("day"))
    ed = eps.filter(pl.col("kind") == "ed_only").select("subject_id", pl.col("start_day").cast(pl.Int64).alias("day"))
    raw_icu = Path(rcfg["raw"]["hosp"]).parent / "icu" / "icustays.csv.gz"
    patients = read_raw(Path(rcfg["raw"]["hosp"]) / "patients.csv.gz", ["subject_id", "anchor_age", "anchor_year"])
    icu = (on_clock(read_raw(raw_icu, ["subject_id", "intime"], times=("intime",)), patients, "intime")
             .select("subject_id", day_of(pl.col("time")).cast(pl.Int64).alias("day")).collect())

    # factors before T: ICD 3-character categories and drug first words
    titles = (read_raw(Path(rcfg["raw"]["hosp"]) / "d_icd_diagnoses.csv.gz", ["icd_code", "icd_version", "long_title"])
                .collect().with_columns(pl.col("icd_version").cast(pl.Int64)))
    dx = src["dx"].select("subject_id", pl.col("day").cast(pl.Int64),
                          (pl.lit("ICD") + pl.col("icd_version").cast(pl.String) + " " + pl.col("icd_code").str.slice(0, 3)).alias("feature"))
    drugs = (src["drugs"].select("subject_id", day_of(pl.col("time")).cast(pl.Int64).alias("day"),
                                 (pl.lit("drug ") + pl.col("drug").str.extract(r"^([a-z][a-z\-]+)", 1)).alias("feature"))
               .drop_nulls("feature"))
    feats = (pl.concat([dx, drugs]), lab_features(lab_results(out, res_dir, pts)))
    cat_title = {}                    # the category's own title, else the title of its shortest code
    for c, v, t in (titles.with_columns(n=pl.col("icd_code").str.len_chars()).sort("n")
                          .select("icd_code", "icd_version", "long_title").iter_rows()):
        cat_title.setdefault(f"ICD{v} {c[:3]}", t)
    print(f"sources ready ({time.time() - t0:.0f}s)", flush=True)

    out_rows, fac_rows, three_rows = [], [], []
    for dis, lab in labels.group_by("disease", maintain_order=True):
        dis = dis[0]
        lab = lab.sort("point_id")
        sc = scores.filter(pl.col("disease") == dis)
        r = np.full(pts.height, np.nan)
        r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
        r = np.where(np.isnan(r), prevalence_of(lab, pts), r)
        lt = late.filter(pl.col("disease") == dis).sort("point_id")
        g = groups_of(dis, lab, lt, pts, r).filter(pl.col("point_id").is_in(survive.implode()))
        g = counts_in_window(g, adm, "admissions")
        g = counts_in_window(g, ed, "ed_visits")
        g = counts_in_window(g, icu, "icu_stays")
        g = g.with_columns(any_adm=(pl.col("admissions") > 0).cast(pl.Float64), any_icu=(pl.col("icu_stays") > 0).cast(pl.Float64))
        ref = g.filter(pl.col("grp") == "R")
        for k in GROUPS:
            x = g.filter(pl.col("grp") == k)
            if x.height == 0:
                continue
            row = {"embedding": args.embedding, "map": args.map, "disease": dis, "group": k, "patients": x.height,
                   "age_mean": float(x["age"].mean()), "female_share": float((x["gender"] == "female").mean())}
            for c in ["admissions", "ed_visits", "icu_stays", "any_adm", "any_icu"]:
                row[c] = float(x[c].mean())
                row[c + "_std"] = standardised(x, c, ref) if ref.height else np.nan
            out_rows.append(row)

        # factors: R vs C + P (high r, X within 3 years) and R vs the general cohort of the same splits (every
        # validation / test patient not prevalent at T, alive and followed to 3 years; R included)
        a = g.filter(pl.col("grp") == "R").select("subject_id", "T")
        b = g.filter(pl.col("grp").is_in(["C", "P"])).select("subject_id", "T")
        st = lab["status"].to_numpy()
        cohort = (pts.select("point_id", "subject_id", pl.col("T_day").alias("T"), "split")
                     .filter(pl.Series(np.isin(st, ["positive"] + XFREE + ["death", "no_followup"]))
                             & pl.col("split").is_in(["val", "test"]) & pl.col("point_id").is_in(survive.implode()))
                     .sort("T").unique("subject_id", keep="first").select("subject_id", "T"))
        # diagnosed: validation / test patients with a first X within 3 years (year 1 or years 2-3), any r
        lt_st = lt["status"].to_numpy()
        diag_mask = (st == "positive") | (np.isin(st, XFREE) & (lt_st == "positive"))
        diagnosed = (pts.select("point_id", "subject_id", pl.col("T_day").alias("T"), "split")
                        .filter(pl.Series(diag_mask) & pl.col("split").is_in(["val", "test"])
                                & pl.col("point_id").is_in(survive.implode()))
                        .sort("T").unique("subject_id", keep="first").select("subject_id", "T"))
        if min(a.height, diagnosed.height, cohort.height) >= MIN_PATIENTS:
            three_rows.extend({"embedding": args.embedding, "map": args.map, "disease": dis,
                               "title": cat_title.get(x["feature"], ""), **x} for x in three_way(a, diagnosed, cohort, feats))
        for comp, other in [("vs_high_r_with_x", b), ("vs_general_cohort", cohort)]:
            if a.height < MIN_PATIENTS or other.height < MIN_PATIENTS:
                continue
            for row in compare(a, other, feats):
                fac_rows.append({"embedding": args.embedding, "map": args.map, "disease": dis, "comparison": comp,
                                 "title": cat_title.get(row["feature"], ""), **row})
        print(f"{dis}: R {a.height}, C+P {b.height}, cohort {cohort.height} ({time.time() - t0:.0f}s)", flush=True)

    base = res_dir / "verify" / f"{args.embedding}_{args.map}"
    outc = pl.DataFrame(out_rows)
    outc.write_csv(f"{base}_outcomes.csv")
    fac = pl.DataFrame(fac_rows)
    fac.write_csv(f"{base}_factors.csv")
    pl.DataFrame(three_rows).write_csv(f"{base}_factors3.csv")
    with pl.Config(tbl_rows=80, tbl_width_chars=230, tbl_cols=14):
        print(outc.select("disease", "group", "patients", "age_mean", "female_share", "admissions_std", "ed_visits_std",
                          "icu_stays_std", "any_icu_std").with_columns(pl.selectors.float().round(3)))
        top = (fac.filter(pl.col("q_bh") < 0.05).sort("disease", "odds_ratio", descending=[False, True])
                  .group_by("disease", maintain_order=True).head(6))
        print(top.select("disease", "comparison", "feature", "title", "share_resilient", "share_other", "odds_ratio", "q_bh")
                 .with_columns(pl.selectors.float().round(3)))
    print(f"written {base}_outcomes.csv and _factors.csv")


if __name__ == "__main__":
    main()
