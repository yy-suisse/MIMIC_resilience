"""Note audit check without reading any note: agreement of the matched list items (past medical history,
discharge diagnosis) with the ICD codes of the config, at the same admission and up to it, per disease, list and
tag; and per matched word. Output: <out>/resilience/notes_lists/code_agreement.csv (aggregates only).
Usage: python note_code_agreement.py   (after note_audit.py --source lists)
"""
import sys, polars as pl, yaml
cfg = yaml.safe_load(open(r"C:\Users\yy\Desktop\codes_PhD\jepa_mimic\config\resilience_config.yaml"))
men = pl.read_parquet(r"D:\MIMIC\out_code\resilience\notes_lists\mentions.parquet")
men = men.with_columns(hadm_id=pl.col("note_key").str.slice(2).cast(pl.Int64))
dx = pl.read_csv(r"D:\MIMIC\mimic-iv-3.1\hosp\diagnoses_icd.csv.gz", columns=["subject_id", "hadm_id", "icd_code", "icd_version"],
                 schema_overrides={"icd_code": pl.String})
adm = pl.read_csv(r"D:\MIMIC\mimic-iv-3.1\hosp\admissions.csv.gz", columns=["subject_id", "hadm_id", "admittime"])
rows = []
for dis in ["ckd", "hf", "liver", "vte", "mi", "pancreatitis", "delirium"]:
    hit = pl.lit(False)
    for v, rx in cfg["diseases"][dis]["codes"]:
        hit = hit | ((pl.col("icd_version") == v) & pl.col("icd_code").str.contains(rx))
    coded = dx.filter(hit).select("subject_id", "hadm_id").unique()
    same = set(coded["hadm_id"].to_list())
    # coded at this admission or any earlier one of the patient
    ca = coded.join(adm, on=["subject_id", "hadm_id"]).group_by("subject_id").agg(pl.col("admittime").min().alias("first"))
    m = men.filter((pl.col("disease") == dis)).join(adm.rename({"admittime": "this"}), on=["subject_id", "hadm_id"], how="left").join(ca, on="subject_id", how="left")
    m = m.with_columns(same=pl.col("hadm_id").is_in(list(same)), ever=pl.col("first").is_not_null() & (pl.col("first") <= pl.col("this")))
    for (sec, tag), g in m.group_by(["section", "tag"]):
        rows.append({"disease": dis, "section": sec, "tag": tag, "items": g.height,
                     "coded_same_admission": round(g["same"].mean(), 3), "coded_by_this_admission": round(g["ever"].mean(), 3)})
    print(dis, m.filter(pl.col("tag") == "affirmed").group_by("term").agg(pl.len(), pl.col("same").mean().round(3)).sort("len", descending=True).head(12).rows())
out = pl.DataFrame(rows).sort("disease", "section", "tag")
pl.Config.set_tbl_rows(50); pl.Config.set_tbl_width_chars(200)
print(out)
out.write_csv(r"D:\MIMIC\out_code\resilience\notes_lists\code_agreement.csv")
