"""Note audit: the free text of the notes as an after-the-fact label of the X-free points (no retraining).

Question: among the X-free points with a high r (the candidate list), how many have X written in their notes but
not coded? Before T (prevalent, not coded) or in the horizon (new, not coded)? And how many have X ruled out?
The model, its scores r and the training labels never change: the notes only clean the evaluation and the
resilient cohort.

1. Mentions (cached in <out>/resilience/notes_lists/ or notes/: mentions.parquet, notes.parquet; --rebuild to redo)
   --source lists (default, 2026-12-21, yy: keep it simple): the Extract's structured lists only. Items of
   past_medical_history.csv.gz (historical; a relative's condition = family) and discharge_diagnosis.csv.gz
   (current) matching a word list; a note = an admission of the Extract's admissions table. No ruled_out from
   the lists (they hold present conditions), so the tiers become strict = tested negative and silent_observed.
   --source text: the sentence rules below on the narrative sections.
   Discharge summaries from MIMIC-IV-Ext Note Extract (discharge_sections.csv.gz: one row per admission, one
   column per section), optionally radiology reports from MIMIC-IV-Note (--radiology). Sections read:
   chief complaint, history of present illness, past medical history, brief hospital course, discharge diagnosis,
   pertinent results, physical exam (discharge instructions, medications, allergies are left out).
   Each match of a disease word list (LEXICON) gets one tag, first that applies, from a ConText-like rule in its
   sentence (NegEx window: the 7 words before the match, up to a terminator such as "but"):
     family      a relative is named in the sentence ("mother with CHF")
     negated     "no", "denies", "without", "negative for", "no evidence of" ... before, or "ruled out" after
     uncertain   "possible", "concern for", "rule out", "risk of", "?" ...
     affirmed    the rest; flagged historical (past medical history section, or "history of", "h/o", "known",
                 "prior", "chronic", "s/p" ... before it) and new ("new", "newly", "new-onset" before it)
   Note day (days since birth, the clock of T): discharge summary = T_day of its admission's point (the day of
   the admission's last token, as T), else the discharge day of hosp admissions; radiology = its charttime.

2. Note group of every point, disease and horizon H (first that applies). pre = notes on days <= T (the
   landmark admission's own summary included: it was written by T), horizon = notes in (T, T + H]:
     prevalent_note   affirmed in a pre note, or affirmed historical in a horizon note ("known CKD")   P1
     new_note         affirmed (not historical) in a horizon note                                      P2
     ruled_out        negated, never affirmed, in a note up to T + H                                   P3
     silent_observed  no mention, at least one horizon note                                            P4
     silent_pre_only  no mention, notes before T only
     no_note          no note up to T + H                                                              P0
   Saved in <out>/resilience/notes/groups.parquet with the counts behind (pre_aff, hor_hist, hor_cur, hor_new,
   neg, pre_notes, hor_notes); prevalent_strict = pre_aff > 0 (a pre note only).

3. Per map (--embedding, --map), disease, horizon and split (val, test), patient-weighted as score.py:
   _eval.csv     AUROC, PPV_5, PPV_10 and lift with 95 % patient-bootstrap intervals for
                   original          the labels of score.py
                   drop_prevalent    X-free points of group prevalent_note left out (as a coded X before T)  MAIN
                   drop_strict       only the X-free points with X in a pre note left out
                   new_as_positive   drop_prevalent, and the X-free points of group new_note count as y = 1  SENSITIVITY
                 Unscored points get pi, as score.py (pi of the original labels, so r never changes).
   _groups.csv   share of each note group (patient-weighted) in: top_xfree (the list: X-free points in the top
                 5 % of r, cut on all evaluated points), rest_xfree, bottom50_xfree, all_xfree, coded_positive
                 (coded X in the horizon: the extractor's recall check). Plus the share with X hidden in the
                 notes (prevalent_note or new_note) in top_xfree vs all_xfree, ratio and bootstrap interval.
   cohorts/<embedding>_<map>.parquet   the X-free top-5 % points (train, val, test) with r, status, note group and
                 tier: strict (tested negative and ruled out in the notes), standard (ruled out or silent with a
                 horizon note), loose (also silent with notes before T only), excluded (X in the notes, or no note).
4. validation_sample.csv: up to --n-sample mentions per disease and tag (X-free evaluated val points), with the
   sentence, for checking by hand (column ok). Report the precision per tag.

Everything stays on this disk (PhysioNet rules): no note leaves the machine, the CSVs of step 3 are aggregates.

Usage (PowerShell), once per tokenization folder:
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  $env:MIMIC_OUT = "D:\\MIMIC\\out_code"
  python note_audit.py --embedding BERT_D3 JEPA_D3_hist_z_code                  # structured lists
  python note_audit.py --source text --embedding BERT_D3 JEPA_D3_hist_z_code    # narrative sections
  python note_audit.py --embedding bag --map bag_ctr
  python note_audit.py --extract-only --radiology          # only steps 1, 2 and 4
"""
import argparse
import bisect
import csv
import gzip
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from score import Ranked, patient_weights  # noqa: E402
from verify_map import XFREE, boot_mult, weighted_cut  # noqa: E402

# ---- word lists: the config's codes in words (check with the clinician) -----------------------------------------
I = re.IGNORECASE
LEXICON = {
    "ckd": re.compile(r"\bCKD\b(?![- ]?EPI)|\bchronic (kidney|renal) (disease|failure|insufficiency)\b|\bESRD\b|\bESKD\b"
                      r"|\bend[- ]stage (renal|kidney) (disease|failure)\b", I),
    "hf": re.compile(r"\b(congestive )?(heart|cardiac) failure\b|\b[ads]?CHF\b|\bHF(r|p|mr|rec)EF\b|\bADHF\b", I),
    "liver": re.compile(r"(?<!non)(?<!non-)(?<!non )(?<!pre)\bcirrho(sis|tic)\b"
                        r"|(?<!non-)(?<!non )\b(alcoholic|alcohol[- ]related|etoh|alcohol[- ]induced) (liver disease|hepatitis)\b"
                        r"|\bportal (hypertension|hypertensive|htn)\b|\bESLD\b|\bchronic (liver|hepatic) failure\b", I),
    # 2026-12-21 (yy): "alcoholic fatty liver", "liver / hepatic fibrosis", "end-stage liver disease" dropped, as
    # their list items agree with the liver codes in 24-62 % only (note_code_agreement.py)
    # 2026-12-21 (yy): diseases often written but not coded (feasibility count: notes-only share 10-20 %)
    "vte": re.compile(r"\bpulmonary embol(ism|us|i)\b|\bdeep (vein|venous) thrombos[ie]s\b|\bDVT\b|\bVTE\b"
                      r"|\bvenous thromboembolism\b", I),
    "mi": re.compile(r"\bmyocardial infarction\b|\bN?STEMI\b|\bheart attack\b|\bMI\b"),   # case kept: "mi" is common
    "pancreatitis": re.compile(r"(?<!chronic )\bpancreatitis\b", I),
    "delirium": re.compile(r"\bdelirium\b|\bacute confusional state\b", I),
    # 2026-12-27: used by af_before_landmark.py; "AF" / "PAF" in capitals only
    "af": re.compile(r"(?i:\batrial[- ](fibrillation|flutter|fib)\b|\ba[-. ]{0,2}(fib|flutter)\b)|\bP?AF\b"),
}
# sections of discharge_sections.csv.gz read, True = historical by place (past medical history)
SECTIONS = {"chief_complaint": False, "history_of_present_illness": False, "past_medical_history": True,
            "brief_hospital_course": False, "discharge_diagnosis": False, "pertinent_results": False,
            "physical_examination": False}
TAGS = ["affirmed", "negated", "uncertain", "family"]

BOUNDARY = re.compile(r"[.;!?](?=\s)|\n\s*\n|\n(?=\s*(?:[-*#\u2022]|\d+[.)]\s))")
TERMINATOR = re.compile(r"\b(but|however|although|though|except|aside from|apart from|other than|which|who|whereas)\b", I)
NEG_PRE = re.compile(r"\b(no|not|denies|denied|deny|without|w/o|negative for|neg for|no evidence of|no signs? of|"
                     r"no history of|no h/o|no hx of|free of|absence of|absent|never had|not consistent with)\b", I)
PSEUDO_NEG = re.compile(r"\b(no (change|further|increase|new|significant change|worsening)|not only|not certain if|"
                        r"without (any )?(further|difficulty))\b", I)
NEG_POST = re.compile(r"^\W*((was|is|has been|were|been) )?(ruled out|excluded|unlikely|not (present|seen|found|supported))", I)
EXACERBATION = re.compile(r"^\W*(exacerbation|decompensation|flare)", I)     # "no CHF exacerbation": the patient has CHF
UNCERTAIN = re.compile(r"\b(possible|possibly|probable|questionable|question of|suspect|suspected|suspicious for|"
                       r"concern|concerning for|consider|considered|rule out|r/o|evaluate for|evaluation for|eval for|"
                       r"work ?up for|w/u for|risk of|risk for|at risk|prevent|prevention|prophylaxis|if|in case|"
                       r"unclear if|cannot exclude|could be|may have|may be|vs|versus|differential)\b", I)
FAMILY = re.compile(r"\b(family history|fhx|fh|mother|father|mom|dad|brother|sister|sibling|son|daughter|aunt|uncle|"
                    r"grandmother|grandfather|grandparent|cousin|niece|nephew)\b", I)
HIST_PRE = re.compile(r"\b(history of|hx of|hx|h/o|pmhx?|known|prior|previous|previously|longstanding|long-standing|"
                      r"chronic|acute on|baseline|underlying|past medical history|s/p|status post|existing|established)\b", I)
HIST_POST = re.compile(r"^\W*((diagnosed|dx'?d?) (in|at|\d)|(since|for) (\d+|many|several) (years|yrs|months))", I)
NEW_PRE = re.compile(r"\b(new|newly|new-onset|de novo|first (episode|presentation))\b", I)
WINDOW_WORDS = 7


def boundaries(text):
    return [m.end() for m in BOUNDARY.finditer(text)]


def tag_mention(text, bnd, start, end, historical_place):
    """Tag, historical, new and the sentence of one match."""
    i = bisect.bisect_right(bnd, start)
    s0 = bnd[i - 1] if i > 0 else 0
    s1 = bnd[i] if i < len(bnd) else len(text)
    sentence = text[s0:s1]
    pre = text[s0:start]
    cut = list(TERMINATOR.finditer(pre))
    if cut:
        pre = pre[cut[-1].end():]
    pre = " ".join(pre.split()[-WINDOW_WORDS:])
    post = text[end:s1][:60]
    hist = historical_place or bool(HIST_PRE.search(pre)) or bool(HIST_POST.search(post))
    new = bool(NEW_PRE.search(pre))
    if FAMILY.search(sentence):
        tag = "family"
    elif (NEG_PRE.search(pre) and not PSEUDO_NEG.search(pre) and not EXACERBATION.search(post)) or NEG_POST.search(post):
        tag = "negated"
    elif UNCERTAIN.search(pre) or post.lstrip().startswith("?") or pre.rstrip().endswith("?"):
        tag = "uncertain"
    else:
        tag = "affirmed"
    return tag, hist, new, " ".join(sentence.split())[:300]


def find_mentions(text, diseases, historical_place):
    out = []
    bnd = None
    for dis in diseases:
        for m in LEXICON[dis].finditer(text):
            if bnd is None:
                bnd = boundaries(text)
            tag, hist, new, snip = tag_mention(text, bnd, m.start(), m.end(), historical_place)
            out.append((dis, m.group(0).lower(), tag, hist, new, snip))
    return out


# ---- 1. mentions -------------------------------------------------------------------------------------------------
def birth_dates(hosp):
    pat = pl.read_csv(hosp / "patients.csv.gz", columns=["subject_id", "anchor_age", "anchor_year"])
    return {s: datetime(y - a, 1, 1) for s, a, y in pat.iter_rows()}


def discharge_days(hosp, pts, births):
    """hadm_id -> note day: T_day of the admission's point, else the discharge day of hosp admissions."""
    adm = pts.filter(pl.col("episode_id").str.starts_with("H"))
    days = dict(zip(adm["episode_id"].str.slice(1).cast(pl.Int64).to_list(), adm["T_day"].to_list()))
    raw = pl.read_csv(hosp / "admissions.csv.gz", columns=["subject_id", "hadm_id", "dischtime"])
    fallback = 0
    for s, h, t in raw.iter_rows():
        if h not in days and t and s in births:
            days[h] = (datetime.strptime(t, "%Y-%m-%d %H:%M:%S") - births[s]).days
            fallback += 1
    print(f"  note days: {len(days) - fallback:,} admissions from the points, {fallback:,} from hosp admissions")
    return days


def rows_of(path):
    csv.field_size_limit(2**31 - 1)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def extract(sections_path, note_dir, hosp, pts, diseases, radiology, max_rows=None):
    subjects = set(pts["subject_id"].unique().to_list())
    births = birth_dates(hosp)
    days = discharge_days(hosp, pts, births)
    mentions, notes = [], []
    t0 = time.time()
    for n, row in enumerate(rows_of(sections_path)):
        if max_rows and n >= max_rows:
            break
        s = int(row["subject_id"])
        if s not in subjects:
            continue
        h = int(row["hadm_id"])
        d = days.get(h)
        if d is None:
            continue
        notes.append((s, f"DS{h}", "discharge", d))
        for sec, hist in SECTIONS.items():
            text = row.get(sec) or ""
            if text:
                for m in find_mentions(text, diseases, hist):
                    mentions.append((s, f"DS{h}", "discharge", sec, d) + m)
        if n % 50000 == 0:
            print(f"  discharge {n:,} rows, {len(mentions):,} mentions ({time.time() - t0:.0f}s)", flush=True)
    if radiology:
        for n, row in enumerate(rows_of(note_dir / "radiology.csv.gz")):
            if max_rows and n >= max_rows:
                break
            s = int(row["subject_id"])
            if s not in subjects or not row["charttime"] or s not in births:
                continue
            d = (datetime.strptime(row["charttime"], "%Y-%m-%d %H:%M:%S") - births[s]).days
            notes.append((s, row["note_id"], "radiology", d))
            for m in find_mentions(row["text"] or "", diseases, False):
                mentions.append((s, row["note_id"], "radiology", "report", d) + m)
            if n % 200000 == 0:
                print(f"  radiology {n:,} rows, {len(mentions):,} mentions ({time.time() - t0:.0f}s)", flush=True)
    mcols = ["subject_id", "note_key", "source", "section", "day", "disease", "term", "tag", "historical", "new", "sentence"]
    men = pl.DataFrame(mentions, schema=mcols, orient="row").with_columns(pl.col("day").cast(pl.Int64))
    nts = pl.DataFrame(notes, schema=["subject_id", "note_key", "source", "day"], orient="row").with_columns(
        pl.col("day").cast(pl.Int64))
    print(f"  {nts.height:,} notes, {men.height:,} mentions ({time.time() - t0:.0f}s)")
    return men, nts


def extract_lists(extract_dir, hosp, pts, diseases):
    """--source lists: the structured lists of the Extract, no sentence rules on the narrative.
    past_medical_history (concept_name; historical; a relative's condition = family) and discharge_diagnosis
    (title; current). The word lists match the items; an item's own wording can still negate it ("CHF ruled out").
    A note = an admission of the Extract's admissions table."""
    subjects = pts["subject_id"].unique()
    births = birth_dates(hosp)
    days = discharge_days(hosp, pts, births)
    day = lambda df: df.with_columns(pl.col("hadm_id").replace_strict(days, default=None).alias("day")).drop_nulls("day")  # noqa: E731
    adm = day(pl.read_csv(extract_dir / "admissions.csv.gz", columns=["subject_id", "hadm_id"])
                .filter(pl.col("subject_id").is_in(subjects.implode())))
    nts = adm.select("subject_id", ("DS" + pl.col("hadm_id").cast(pl.String)).alias("note_key"),
                     pl.lit("discharge").alias("source"), pl.col("day").cast(pl.Int64))
    rows = []
    pmh = day(pl.read_csv(extract_dir / "past_medical_history.csv.gz", infer_schema_length=0)
                .with_columns(pl.col("subject_id", "hadm_id").cast(pl.Int64))
                .filter(pl.col("subject_id").is_in(subjects.implode())))
    print("  past_medical_history subject:", pmh["subject"].value_counts(sort=True).head(6).rows())
    if "temporal_status" in pmh.columns:
        print("  past_medical_history temporal_status:", pmh["temporal_status"].value_counts(sort=True).head(8).rows())
    for s, h, subj, rel, name, d in pmh.select("subject_id", "hadm_id", "subject", "family_relation",
                                               "concept_name", "day").iter_rows():
        relative = bool(rel) or (subj or "patient").strip().lower() not in ("patient", "self", "")
        for m in find_mentions(name or "", diseases, True):
            m = (m[0], m[1], "family" if relative else m[2]) + m[3:]
            rows.append((s, f"DS{h}", "discharge", "past_medical_history", d) + m)
    dx = day(pl.read_csv(extract_dir / "discharge_diagnosis.csv.gz", columns=["subject_id", "hadm_id", "title"])
               .filter(pl.col("subject_id").is_in(subjects.implode())))
    for s, h, title, d in dx.iter_rows():
        for m in find_mentions(title or "", diseases, False):
            rows.append((s, f"DS{h}", "discharge", "discharge_diagnosis", d) + m)
    mcols = ["subject_id", "note_key", "source", "section", "day", "disease", "term", "tag", "historical", "new", "sentence"]
    men = pl.DataFrame(rows, schema=mcols, orient="row").with_columns(pl.col("day").cast(pl.Int64))
    print(f"  {nts.height:,} notes, {men.height:,} list items matching a word list")
    return men, nts


# ---- 2. note groups ------------------------------------------------------------------------------------------------
B = 1_000_000                                                    # key = subject index * B + day (days < 1e6)


class Counter:
    """Number of events of a patient in (a, b], for many points at once."""

    def __init__(self, uniq, subject, day):
        self.uniq = uniq
        self.keys = np.sort(np.searchsorted(uniq, subject).astype(np.int64) * B + day)

    def count(self, si, a, b):
        base = si.astype(np.int64) * B
        return (np.searchsorted(self.keys, base + b, side="right")
                - np.searchsorted(self.keys, base + a, side="right"))


GROUPS = ["prevalent_note", "new_note", "ruled_out", "silent_observed", "silent_pre_only", "no_note"]


def note_groups(pts, men, nts, diseases, horizons):
    uniq = np.unique(pts["subject_id"].to_numpy())
    si = np.searchsorted(uniq, pts["subject_id"].to_numpy())
    T = pts["T_day"].to_numpy().astype(np.int64)
    known = np.isin(nts["subject_id"].to_numpy(), uniq)
    notes = Counter(uniq, nts["subject_id"].to_numpy()[known], nts["day"].to_numpy()[known])
    out = []
    for dis in diseases:
        md = men.filter((pl.col("disease") == dis) & pl.col("subject_id").is_in(uniq))
        c = lambda f: Counter(uniq, md.filter(f)["subject_id"].to_numpy(), md.filter(f)["day"].to_numpy())  # noqa: E731
        aff = pl.col("tag") == "affirmed"
        c_aff, c_hist = c(aff), c(aff & pl.col("historical"))
        c_cur, c_new = c(aff & ~pl.col("historical")), c(aff & ~pl.col("historical") & pl.col("new"))
        c_neg = c(pl.col("tag") == "negated")
        for h in horizons:
            pre_aff = c_aff.count(si, -1, T)
            hor_hist, hor_cur, hor_new = (x.count(si, T, T + h) for x in (c_hist, c_cur, c_new))
            neg = c_neg.count(si, -1, T + h)
            pre_n, hor_n = notes.count(si, -1, T), notes.count(si, T, T + h)
            group = np.select([(pre_aff > 0) | (hor_hist > 0), hor_cur > 0, neg > 0, hor_n > 0, pre_n > 0],
                              GROUPS[:5], default="no_note")
            out.append(pl.DataFrame({"point_id": pts["point_id"], "disease": dis, "horizon": np.int32(h),
                                     "note_group": group, "prevalent_strict": pre_aff > 0,
                                     "pre_aff": pre_aff.astype(np.int32), "hor_hist": hor_hist.astype(np.int32),
                                     "hor_cur": hor_cur.astype(np.int32), "hor_new": hor_new.astype(np.int32),
                                     "neg": neg.astype(np.int32), "pre_notes": pre_n.astype(np.int32),
                                     "hor_notes": hor_n.astype(np.int32)}))
    return pl.concat(out)


# ---- 3. evaluation -------------------------------------------------------------------------------------------------
def metrics(y, s, patient, n_boot, seed):
    w = patient_weights(patient)
    rk = Ranked(y, s, seed)
    res = {"points": int(len(y)), "patients": int(len(np.unique(patient))),
           "positive_patients": int(len(np.unique(patient[y == 1]))),
           "auroc": rk.auroc(w), "ppv_5": rk.ppv(w, 0.05), "ppv_10": rk.ppv(w, 0.10)}
    mult = boot_mult(patient, np.random.default_rng(seed))
    boots = {k: [] for k in ("auroc", "ppv_5", "ppv_10")}
    for _ in range(n_boot):
        wb = w * mult()
        boots["auroc"].append(rk.auroc(wb))
        boots["ppv_5"].append(rk.ppv(wb, 0.05))
        boots["ppv_10"].append(rk.ppv(wb, 0.10))
    for k, v in boots.items():
        res[f"{k}_lo"], res[f"{k}_hi"] = (float(x) for x in np.nanpercentile(v, [2.5, 97.5]))
    return res


def share_rows(base, group, patient, masks):
    rows = []
    for name, m in masks.items():
        if m.sum() == 0:
            continue
        w = patient_weights(patient[m])
        for g in GROUPS:
            rows.append({**base, "set": name, "note_group": g, "points": int((group[m] == g).sum()),
                         "share_patients": float((w * (group[m] == g)).sum() / w.sum()),
                         "set_patients": int(len(np.unique(patient[m])))})
    return rows


def hidden_ratio(group, patient, top, allx, n_boot, seed):
    hid = np.isin(group, ["prevalent_note", "new_note"])
    rate = lambda m, wb: float((wb[m] * hid[m]).sum() / wb[m].sum())  # noqa: E731
    w = patient_weights(patient)                                     # one weight per point of the X-free set
    a, b = rate(top, w), rate(allx, w)
    mult = boot_mult(patient, np.random.default_rng(seed))
    rr = []
    for _ in range(n_boot):
        wb = w * mult()
        x, z = rate(top, wb), rate(allx, wb)
        rr.append(x / z if z > 0 else np.nan)
    lo, hi = np.nanpercentile(rr, [2.5, 97.5])
    return {"hidden_top": a, "hidden_all_xfree": b, "ratio": a / b if b > 0 else np.nan,
            "ratio_lo": float(lo), "ratio_hi": float(hi)}


def audit_map(emb, mp, res_dir, nd, pts, labels, groups, diseases, args):
    sc_path = res_dir / "scores" / emb / mp / "scores.parquet"
    if not sc_path.exists():
        print(f"  {sc_path} missing: skipped")
        return
    scores = pl.read_parquet(sc_path).filter(pl.col("disease").is_in(diseases))
    split, patient = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    eval_rows, group_rows, cohort = [], [], []
    for (dis, h), lab in labels.group_by(["disease", "horizon"], maintain_order=True):
        sc = scores.filter((pl.col("disease") == dis) & (pl.col("horizon") == h))
        if sc.height == 0:
            continue
        lab = lab.sort("point_id")
        gr = groups.filter((pl.col("disease") == dis) & (pl.col("horizon") == h)).sort("point_id")
        status, group = lab["status"].to_numpy(), gr["note_group"].to_numpy()
        strict_groups = ["ruled_out"] if args.source == "text" else ["ruled_out", "silent_observed"]
        strict_prev = gr["prevalent_strict"].to_numpy()
        y0 = lab["y"].to_numpy(allow_copy=True).astype(float)
        ref = ~np.isnan(y0) & (split == "train")
        wr = patient_weights(patient[ref])
        pi = float((wr * (y0[ref] == 1)).sum() / wr.sum())
        r = np.full(pts.height, np.nan)
        r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
        s = np.where(np.isnan(r), pi, r)
        pos, xfree = status == "positive", np.isin(status, XFREE)
        ev = pos | xfree
        variants = {
            "original": (ev, pos),
            "drop_prevalent": (ev & ~(xfree & (group == "prevalent_note")), pos),
            "drop_strict": (ev & ~(xfree & strict_prev), pos),
            "new_as_positive": (ev & ~(xfree & (group == "prevalent_note")), pos | (xfree & (group == "new_note"))),
        }
        base = {"embedding": emb, "map": mp, "disease": dis, "horizon": int(h)}
        for sp in ["train", "val", "test"]:
            m_sp = split == sp
            cut = weighted_cut(s[ev & m_sp], patient_weights(patient[ev & m_sp]), args.q)
            top = m_sp & xfree & (s >= cut)
            if sp != "train":
                for name, (keep, ypos) in variants.items():
                    k = keep & m_sp
                    pi_v = (lambda kt: float((patient_weights(patient[kt]) * ypos[kt]).sum()
                                             / patient_weights(patient[kt]).sum()))(variants[name][0] & ref)
                    res = metrics(ypos[k].astype(np.int8), s[k], patient[k], args.n_boot, args.seed)
                    res["pi"] = pi_v
                    res["lift_5"] = res["ppv_5"] / pi_v if pi_v > 0 else np.nan
                    eval_rows.append({**base, "split": sp, "variant": name, **res})
                med = weighted_cut(s[xfree & m_sp], patient_weights(patient[xfree & m_sp]), 0.5)
                masks = {"top_xfree": top, "rest_xfree": m_sp & xfree & ~top,
                         "bottom50_xfree": m_sp & xfree & (s <= med), "all_xfree": m_sp & xfree,
                         "coded_positive": m_sp & pos}
                rows = share_rows({**base, "split": sp}, group, patient, masks)
                xm = m_sp & xfree
                hr = hidden_ratio(group[xm], patient[xm], top[xm], np.ones(xm.sum(), bool), args.n_boot, args.seed)
                for row in rows:
                    row.update(hr)
                group_rows += rows
            tier = np.select([np.isin(group[top], ["prevalent_note", "new_note", "no_note"]),
                              (status[top] == "tested_negative") & np.isin(group[top], strict_groups),
                              np.isin(group[top], ["ruled_out", "silent_observed"])],
                             ["excluded", "strict", "standard"], default="loose")
            cohort.append(pl.DataFrame({"point_id": pts["point_id"].to_numpy()[top], "split": sp, "disease": dis,
                                        "horizon": np.int32(h), "r": r[top], "status": status[top],
                                        "note_group": group[top], "tier": tier}))
        print(f"  {emb} {mp} {dis} H={h} done", flush=True)
    od = nd / "audit"
    (od / "cohorts").mkdir(parents=True, exist_ok=True)
    pl.DataFrame(eval_rows).write_csv(od / f"{emb}_{mp}_eval.csv")
    pl.DataFrame(group_rows).write_csv(od / f"{emb}_{mp}_groups.csv")
    pl.concat(cohort).write_parquet(od / "cohorts" / f"{emb}_{mp}.parquet")
    ev = pl.DataFrame(eval_rows).filter((pl.col("split") == "val") & (pl.col("horizon") == 365))
    with pl.Config(tbl_rows=40, tbl_width_chars=200):
        print(ev.select("disease", "variant", "points", "auroc", "auroc_lo", "auroc_hi", "ppv_5", "lift_5"))
        print(pl.DataFrame(group_rows).filter((pl.col("split") == "val") & (pl.col("horizon") == 365)
                                              & pl.col("set").is_in(["top_xfree", "all_xfree"]))
              .pivot(on="note_group", index=["disease", "set"], values="share_patients"))
    print(f"written {od / (emb + '_' + mp)}_eval.csv, _groups.csv and cohorts/{emb}_{mp}.parquet")


# ---- 4. sample for checking by hand --------------------------------------------------------------------------------
def validation_sample(men, pts, labels, n, seed, path):
    val = pts.filter(pl.col("split") == "val").select("point_id", "subject_id")
    parts = []
    for dis in men["disease"].unique().sort().to_list():
        subj = (labels.filter((pl.col("disease") == dis) & (pl.col("horizon") == 365) & pl.col("status").is_in(XFREE))
                      .join(val, on="point_id")["subject_id"].unique())
        md = men.filter((pl.col("disease") == dis) & pl.col("subject_id").is_in(subj.implode()))
        for tag in TAGS:
            for hist in ([False, True] if tag == "affirmed" else [None]):
                g = md.filter(pl.col("tag") == tag)
                if hist is not None:
                    g = g.filter(pl.col("historical") == hist)
                if g.height:
                    parts.append(g.sample(min(n, g.height), seed=seed))
    if parts:
        (pl.concat(parts).select("disease", "tag", "historical", "new", "source", "section", "term", "sentence")
           .with_columns(ok=pl.lit("")).write_csv(path))
        print(f"written {path} (column ok: 1 if the tag is right, 0 if not)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", nargs="*", default=[])
    ap.add_argument("--map", default="c_ctr")
    ap.add_argument("--diseases", nargs="+", default=["ckd", "hf", "liver"])
    ap.add_argument("--source", choices=["lists", "text"], default="lists",
                    help="lists: structured past medical history and discharge diagnosis lists (default); "
                         "text: sentence rules on the narrative sections")
    ap.add_argument("--extract-dir", default=r"D:\MIMIC\mimic-iv-ext-note-extract\1.0")
    ap.add_argument("--sections", default=r"D:\MIMIC\mimic-iv-ext-note-extract\1.0\discharge_sections.csv.gz")
    ap.add_argument("--note-dir", default=r"D:\MIMIC\mimic-iv-note\2.2\note")
    ap.add_argument("--radiology", action="store_true", help="also the radiology reports of MIMIC-IV-Note")
    ap.add_argument("--rebuild", action="store_true", help="extract the mentions again")
    ap.add_argument("--extract-only", action="store_true")
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--n-sample", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-rows", type=int, default=None, help="test: read only the first rows of each note file")
    ap.add_argument("--notes-subdir", default=None,
                    help="output folder under <out>/resilience (default notes_lists or notes)")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    bad = [d for d in args.diseases if d not in LEXICON]
    if bad:
        sys.exit(f"no word list for {bad}: add it to LEXICON")
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    res_dir = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    nd = res_dir / (args.notes_subdir or ("notes_lists" if args.source == "lists" else "notes"))
    nd.mkdir(exist_ok=True)
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    labels = pl.read_parquet(res_dir / "labels.parquet").filter(
        (pl.col("gap") == 0) & pl.col("disease").is_in(args.diseases))

    men_path, nts_path = nd / "mentions.parquet", nd / "notes.parquet"
    if args.rebuild or not men_path.exists():
        print("1. mentions ...", flush=True)
        if args.source == "lists":
            men, nts = extract_lists(Path(args.extract_dir), Path(rcfg["raw"]["hosp"]), pts, args.diseases)
        else:
            men, nts = extract(Path(args.sections), Path(args.note_dir), Path(rcfg["raw"]["hosp"]), pts, args.diseases,
                               args.radiology, args.max_rows)
        men.write_parquet(men_path)
        nts.write_parquet(nts_path)
        print(men.group_by("disease", "tag").agg(pl.len()).sort("disease", "tag"))
    men, nts = pl.read_parquet(men_path), pl.read_parquet(nts_path)
    missing = set(args.diseases) - set(men["disease"].unique().to_list())
    if missing:
        print(f"warning: no mention cached for {sorted(missing)}: run with --rebuild")

    print("2. note groups ...", flush=True)
    horizons = sorted(labels["horizon"].unique().to_list())
    groups = note_groups(pts, men, nts, args.diseases, horizons)
    groups.write_parquet(nd / "groups.parquet")
    with pl.Config(tbl_rows=40):
        print(groups.join(labels.select("point_id", "disease", "horizon", "status"), on=["point_id", "disease", "horizon"])
                    .filter(pl.col("status").is_in(XFREE) & (pl.col("horizon") == 365))
                    .group_by("disease", "note_group").agg(pl.len().alias("xfree_points")).sort("disease", "note_group"))
    try:
        validation_sample(men, pts, labels, args.n_sample, args.seed, nd / "validation_sample.csv")
    except OSError as e:                                    # e.g. the file is open in Excel: keep it as it is
        print(f"validation_sample.csv not rewritten ({e})")
    if args.extract_only:
        return
    print("3. evaluation ...", flush=True)
    for emb in args.embedding:
        audit_map(emb, args.map, res_dir, nd, pts, labels, groups, args.diseases, args)


if __name__ == "__main__":
    main()
