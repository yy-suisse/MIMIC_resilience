"""Verification checks of a map beyond AUROC and PPV (artifact tab "Verification of the mapping").

Check 4  AUROC against verified negatives. Same r, same evaluated points and patient weights as score.py, but the
         negatives are restricted: all X-free (= score.py), tested negative only, untested only, tested abnormal
         only. Paired patient bootstrap of AUROC(subset) - AUROC(all). If the map is right and missed cases hide
         among the untested: AUROC(tested negative) > AUROC(all) > AUROC(untested).
Check 5  Longer horizon ("not yet" patients). Points X-free and followed to T + 365 (status tested abnormal /
         tested negative / untested at H = 365). New window (T + 365, T + 1095]: late positive = first X in it;
         late X-free = followed to T + 1095 without X; death, no follow-up or exclusion = left out. Compares the
         late conversion rate of the top 5 % of r (cut on all evaluated points of the split, as score.py) with
         the rest: rates, relative risk with a patient-bootstrap 95 % interval, and the AUROC of r for late
         conversion. High-r points still X-free at 3 years = "confirmed resilient".

Patient-level data never leave the folder: the outputs are aggregates per map, disease, horizon and split.
Outputs: <out>/resilience/verify/<embedding>_<map>_neg.csv and _late.csv (late labels cached in late_labels.parquet).

Usage (PowerShell, MIMIC_OUT set):
  python verify_map.py --embedding BERT_D3 --map c_ctr
  python verify_map.py --embedding JEPA_D3_hist_z_code --map c_ctr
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
from build_labels import disease_events, label_points, load_sources  # noqa: E402
from score import Ranked, patient_weights  # noqa: E402

XFREE = ["tested_abnormal", "tested_negative", "untested"]
NEG_SETS = {"all": XFREE, "tested_negative": ["tested_negative"], "untested": ["untested"],
            "tested_abnormal": ["tested_abnormal"]}
LATE_GAP, LATE_H = 365, 730                                   # window (T + 365, T + 1095]


def prevalence_of(lab, pts):
    """pi as in score.py: train points with a known outcome, each patient counted once."""
    y = lab["y"].to_numpy(allow_copy=True).astype(float)
    ref = ~np.isnan(y) & (pts["split"].to_numpy() == "train")
    w = patient_weights(pts["subject_id"].to_numpy()[ref])
    return float((w * (y[ref] == 1)).sum() / w.sum())


def boot_mult(patient, rng):
    uniq, inv = np.unique(patient, return_inverse=True)
    return lambda: np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]


def check_neg(status, r, patient, n_boot, seed):
    """AUROC per negative set; paired bootstrap of the difference with the full set."""
    pos = status == "positive"
    ev = pos | np.isin(status, XFREE)
    rng = np.random.default_rng(seed)
    mult = boot_mult(patient[ev], rng)
    sets = {}
    for name, neg in NEG_SETS.items():
        sub = (pos | np.isin(status, neg))[ev]
        if (~pos[ev] & sub).sum() == 0:
            continue
        y = pos[ev][sub].astype(np.int8)
        w = patient_weights(patient[ev][sub])
        sets[name] = (sub, Ranked(y, r[ev][sub], seed), w)
    point = {k: rk.auroc(w) for k, (_, rk, w) in sets.items()}
    boots = {k: [] for k in sets}
    for _ in range(n_boot):
        m = mult()
        for k, (sub, rk, w) in sets.items():
            boots[k].append(rk.auroc(w * m[sub]))
    rows = []
    for k in sets:
        b = np.array(boots[k])
        d = b - np.array(boots["all"])
        delta = point[k] - point["all"]
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if k != "all" else np.nan
        rows.append({"negatives": k, "n_neg_points": int((~pos[ev] & sets[k][0]).sum()), "auroc": point[k],
                     "auroc_lo": float(np.nanpercentile(b, 2.5)), "auroc_hi": float(np.nanpercentile(b, 97.5)),
                     "delta_vs_all": delta if k != "all" else np.nan,
                     "delta_lo": float(np.nanpercentile(d, 2.5)) if k != "all" else np.nan,
                     "delta_hi": float(np.nanpercentile(d, 97.5)) if k != "all" else np.nan,
                     "p": max(p, 1 / n_boot) if k != "all" else np.nan})
    return rows


def weighted_cut(s, w, q):
    """Score above which the top q of the weight lies (ties included)."""
    order = np.argsort(-s, kind="mergesort")
    cw = np.cumsum(w[order])
    return s[order][int(np.searchsorted(cw, q * cw[-1], side="left"))]


def check_late(status365, late_status, r, patient, n_boot, seed, q=0.05):
    pos = status365 == "positive"
    ev = pos | np.isin(status365, XFREE)
    cut = weighted_cut(r[ev], patient_weights(patient[ev]), q)
    keep = np.isin(status365, XFREE) & np.isin(late_status, ["positive"] + XFREE)
    y = (late_status[keep] == "positive").astype(np.int8)
    hi = r[keep] >= cut
    pt = patient[keep]
    w = patient_weights(pt)
    rate = lambda w_, m: float((w_[m] * y[m]).sum() / w_[m].sum()) if w_[m].sum() > 0 else np.nan  # noqa: E731
    rk = Ranked(y, r[keep], seed)
    res = {"points": int(keep.sum()), "patients": int(len(np.unique(pt))), "late_positive_patients": int(len(np.unique(pt[y == 1]))),
           "high_r_patients": int(len(np.unique(pt[hi]))), "rate_high_r": rate(w, hi), "rate_rest": rate(w, ~hi),
           "auroc_late": rk.auroc(w) if 0 < y.sum() < len(y) else np.nan,
           "confirmed_resilient_patients": int(len(np.unique(pt[hi & (y == 0)])))}
    res["rr"] = res["rate_high_r"] / res["rate_rest"] if res["rate_rest"] > 0 else np.nan
    rng = np.random.default_rng(seed)
    mult = boot_mult(pt, rng)
    rr, au = [], []
    for _ in range(n_boot):
        wb = w * mult()
        a, b = rate(wb, hi), rate(wb, ~hi)
        rr.append(a / b if b and b > 0 else np.nan)
        au.append(rk.auroc(wb))
    res["rr_lo"], res["rr_hi"] = (float(x) for x in np.nanpercentile(rr, [2.5, 97.5]))
    res["auroc_late_lo"], res["auroc_late_hi"] = (float(x) for x in np.nanpercentile(au, [2.5, 97.5]))
    return res


def late_labels(out, rcfg, res_dir, pts):
    path = res_dir / "verify" / "late_labels.parquet"
    if path.exists():
        return pl.read_parquet(path)
    t0 = time.time()
    print("late labels: reading the raw data ...", flush=True)
    src = load_sources(out, rcfg, list(rcfg["diseases"]))
    parts = []
    for key, dcfg in rcfg["diseases"].items():
        ev = disease_events(src, key, dcfg, rcfg["thresholds"])
        lab = label_points(pts, ev, src["death_day"], src["last_visit"], LATE_H, LATE_GAP)
        parts.append(lab.select("point_id", "status").with_columns(disease=pl.lit(key)))
        print(f"  {key} ({time.time() - t0:.0f}s)", flush=True)
    lab = pl.concat(parts)
    lab.write_parquet(path)
    return lab


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--map", default="c_ctr")
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    (res_dir / "verify").mkdir(exist_ok=True)
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    labels = pl.read_parquet(res_dir / "labels.parquet")
    scores = pl.read_parquet(res_dir / "scores" / args.embedding / args.map / "scores.parquet")
    late = late_labels(out, rcfg, res_dir, pts)
    split, patient = pts["split"].to_numpy(), pts["subject_id"].to_numpy()

    neg_rows, late_rows = [], []
    for (dis, h), lab in labels.filter(pl.col("gap") == 0).group_by(["disease", "horizon"], maintain_order=True):
        lab = lab.sort("point_id")
        sc = scores.filter((pl.col("disease") == dis) & (pl.col("horizon") == h))
        if sc.height == 0:
            continue
        pi = prevalence_of(lab, pts)
        r = np.full(pts.height, np.nan)
        r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
        r = np.where(np.isnan(r), pi, r)                      # no score: the prevalence, as in score.py
        status = lab["status"].to_numpy()
        lt = late.filter(pl.col("disease") == dis).sort("point_id")["status"].to_numpy()
        for sp in ["val", "test"]:
            m = split == sp
            for row in check_neg(status[m], r[m], patient[m], args.n_boot, args.seed):
                neg_rows.append({"embedding": args.embedding, "map": args.map, "disease": dis, "horizon": h,
                                 "split": sp, **row})
            if h == 365:
                late_rows.append({"embedding": args.embedding, "map": args.map, "disease": dis, "split": sp,
                                  **check_late(status[m], lt[m], r[m], patient[m], args.n_boot, args.seed)})
        print(f"{dis} H={h} done", flush=True)

    neg = pl.DataFrame(neg_rows)
    # Holm over the 10 diseases, per (horizon, split, negative set)
    neg = neg.with_columns(p_holm=pl.lit(None, pl.Float64))
    out_neg = []
    for _, g in neg.group_by(["horizon", "split", "negatives"], maintain_order=True):
        p = g["p"].to_numpy()
        if np.all(np.isnan(p)):
            out_neg.append(g)
            continue
        order = np.argsort(p)
        adj = np.maximum.accumulate(np.minimum(1.0, p[order] * (len(p) - np.arange(len(p)))))
        ph = np.empty_like(p)
        ph[order] = adj
        out_neg.append(g.with_columns(p_holm=pl.Series(ph)))
    neg = pl.concat(out_neg).sort("horizon", "split", "disease", "negatives")
    base = res_dir / "verify" / f"{args.embedding}_{args.map}"
    neg.write_csv(f"{base}_neg.csv")
    pl.DataFrame(late_rows).write_csv(f"{base}_late.csv")
    with pl.Config(tbl_rows=60, tbl_width_chars=220):
        print(neg.filter((pl.col("horizon") == 365) & (pl.col("split") == "val"))
                 .select("disease", "negatives", "auroc", "delta_vs_all", "p_holm"))
        print(pl.DataFrame(late_rows).filter(pl.col("split") == "val")
                .select("disease", "points", "late_positive_patients", "rate_high_r", "rate_rest", "rr", "rr_lo",
                        "rr_hi", "auroc_late", "confirmed_resilient_patients"))
    print(f"written {base}_neg.csv and _late.csv")


if __name__ == "__main__":
    main()
