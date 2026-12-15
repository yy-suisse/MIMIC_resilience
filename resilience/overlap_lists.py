"""Patient overlap of the high-r lists of two maps (maps may come from two token keys: out_code, out_label).

For a pair of maps A and B (scores/<embedding>/<map>/ of score.py), per disease, horizon H (default 365):
  top5     validation patients whose point is in the top q (5 %) of r, selected as score.py selects the PPV top q
           (prevalence fill of missing r, Ranked(...).top with the same seed, so the same tie order; the same
           selection as compare_maps.candidates). --top5-set candidate keeps only points with an X-free status
           (compare_maps' candidate list); all (default) keeps every evaluated point of the top q.
  hr_res   high-r resilient train patients of resilient_tests.py at K = --k (100): unique train points among the
           first K neighbours of at least one val positive anchor, X-free in (T, T + H], own r in the top q of the
           train evaluated points (= the group resilient_r of resilient_tests.py)
For each list: patients in A, in B, shared, Jaccard |A & B| / |A | B|, share of A = |A & B| / |A|.
Patients are subject_ids; points.parquet is the same in out_code and out_label, so cross-key pairs are fine.

Output: --out (CSV) with pair,disease,top5_val_a,top5_val_b,top5_shared,top5_jaccard,top5_share_of_a,
        hr_res_a,hr_res_b,hr_res_shared,hr_res_jaccard,hr_res_share_of_a

Usage (PowerShell):
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  python overlap_lists.py --pairs BERT_D3@code:JEPA_D3_hist_z_code@code --out D:\\MIMIC\\overlap_check.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from positive_tests import NON_CASE  # noqa: E402
from score import CANDIDATE, Ranked, patient_weights  # noqa: E402


def lists(res_dir, emb, map_name, horizon, q, k, split, seed, top5_set, diseases=None):
    """{disease: (top5 patient set, hr_res patient set)} for one map."""
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    assert (pts["point_id"].to_numpy() == np.arange(pts.height)).all(), "point_id must be the row index"
    sp, patient = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    labels = pl.read_parquet(res_dir / "labels.parquet", columns=["point_id", "disease", "horizon", "y", "status"])
    sdir = res_dir / "scores" / emb / map_name
    scores = pl.read_parquet(sdir / "scores.parquet")
    nb = np.load(sdir / "neighbours.npy", mmap_mode="r")
    out = {}
    for d in diseases or labels["disease"].unique().sort().to_list():
        lab = labels.filter((pl.col("disease") == d) & (pl.col("horizon") == horizon)).sort("point_id")
        sc = scores.filter((pl.col("disease") == d) & (pl.col("horizon") == horizon)).sort("point_id")
        if sc.height == 0:
            continue
        assert (lab["point_id"].to_numpy() == np.arange(pts.height)).all(), "labels: one row per point"
        # --- top5: as compare_maps.candidates / score.py
        y = lab["y"].to_numpy(allow_copy=True).astype(float)
        status = lab["status"].to_numpy()
        r = np.full(pts.height, np.nan)
        r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
        known = ~np.isnan(y)
        ref = known & (sp == "train")
        w_ref = patient_weights(patient[ref])
        prevalence = float((w_ref * (y[ref] == 1)).sum() / w_ref.sum())
        ev = known & (sp == split)
        w = patient_weights(patient[ev])
        s = np.where(np.isnan(r[ev]), prevalence, r[ev])
        top = Ranked(y[ev], s, seed).top(w, q)
        keep = np.isin(status[ev][top], CANDIDATE) if top5_set == "candidate" else np.ones(len(top), bool)
        top5 = set(patient[ev][top][keep].tolist())
        # --- hr_res: as resilient_tests.main (group resilient_r)
        ev_train = (sp == "train") & np.isin(status, NON_CASE + ["positive"]) & ~np.isnan(r)
        r_cut = np.quantile(r[ev_train], 1 - q)
        anchors = np.nonzero((sp == split) & (status == "positive"))[0]
        free = (sp == "train") & np.isin(status, NON_CASE)
        nbk = np.asarray(nb[anchors, :k]).ravel()
        nbk = np.unique(nbk[nbk >= 0])
        res = nbk[free[nbk]]
        res_r = res[r[res] >= r_cut]
        out[d] = (top5, set(patient[res_r].tolist()))
    return out


def compare(a, b):
    shared = len(a & b)
    union = len(a | b)
    return len(a), len(b), shared, (shared / union if union else None), (shared / len(a) if a else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True, help="emb@key:emb@key (key = code or label)")
    ap.add_argument("--map", default="c_ctr")
    ap.add_argument("--base", default=r"D:\MIMIC", help="folder holding out_code and out_label")
    ap.add_argument("--horizon", type=int, default=365)
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=100)
    ap.add_argument("--split", default="val")
    ap.add_argument("--seed", type=int, default=0, help="same as score.py, so the lists are the same")
    ap.add_argument("--top5-set", choices=["all", "candidate"], default="all")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    rcfg = load_yaml(args.config)
    cache = {}

    def get(spec):
        if spec not in cache:
            emb, key = spec.split("@")
            res_dir = Path(args.base) / f"out_{key}" / rcfg["out_dir"]
            cache[spec] = lists(res_dir, emb, args.map, args.horizon, args.q, args.k, args.split, args.seed,
                                args.top5_set)
            print(f"lists of {spec} done", flush=True)
        return cache[spec]

    rows = []
    for pair in args.pairs:
        sa, sb = pair.split(":")
        A, B = get(sa), get(sb)
        name = f"{sa.replace('@', ' (')}) vs {sb.replace('@', ' (')})"
        for d in sorted(set(A) & set(B)):
            t = compare(A[d][0], B[d][0])
            h = compare(A[d][1], B[d][1])
            rows.append({"pair": name, "disease": d,
                         "top5_val_a": t[0], "top5_val_b": t[1], "top5_shared": t[2], "top5_jaccard": t[3],
                         "top5_share_of_a": t[4],
                         "hr_res_a": h[0], "hr_res_b": h[1], "hr_res_shared": h[2], "hr_res_jaccard": h[3],
                         "hr_res_share_of_a": h[4]})
    out = pl.DataFrame(rows)
    with pl.Config(tbl_rows=400, tbl_cols=12, float_precision=3, tbl_width_chars=220):
        print(out)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.write_csv(args.out)
    print(f"written {args.out}")


if __name__ == "__main__":
    main()
