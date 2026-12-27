"""What does a map embedding add to a normal risk model? Eleven diseases, all evaluated patients.

alcohol_model.py asked it for one small group (gain +0.005 AUROC, not specific to JEPA). Here the same test is done for
every disease and every patient (yy chose it, 2026-12-27).

Points     evaluated points of the disease, outcome in (T, T + H], everyone seen again after T + H (converters too), so an
           embedding cannot win by knowing who comes back. Each patient weighs 1. Fit on train, compare on val + test.
Risk model ("tabular")  gradient boosting and ridge logistic regression on age, sex, visits, past diseases, risk codes, labs,
           blood tests, alcohol severity, anticoagulation (the caches of partial_pooling.py and alcohol_region.py);
           logit P = c0 + c1 logit p_trees + c2 logit p_linear
Embedding  ridge logistic regression on the embedding, p_emb; "tabular + E" adds c3 logit p_emb.
           All p are out of fold by patient on train (5 folds); c is fitted there. One penalty per embedding and disease,
           chosen by log-loss on one fifth of the train patients.
Fixed before looking at the results
  1. E adds to tabular      AUROC gain on val + test > 0, p (patient bootstrap, two-sided) Holm-corrected over 11 diseases
  2. the gain is useful     1 and gain >= 0.01
  3. JEPA adds to tabular + bag of codes       same test: does it know more than the list of past codes?
  4. JEPA against BERT, both on top of tabular same test
  Main horizon 1 year (the horizon of the maps' r); 3 years is the second look.
Limit: tabular has no drugs (except anticoagulants and alcohol drugs) and no procedures; the bag of codes covers them.

Only aggregates are printed or written. Outputs: <out>/resilience/pooling/map_value_h<H>.csv (one row per disease and model),
map_value_tests_h<H>.csv; cache/map_value_h<H>_<disease>.npz (patient-level, lets a stopped run continue)

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python map_value.py                                # 1 year
  python map_value.py --outcome-horizon 1095
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))

EMBEDDINGS = {"JEPA": ("JEPA_D2_hist_z_tg_label", "c"), "bag": ("bag", "bag"), "BERT": ("BERT_D2", "c")}
PENALTIES = [1e5, 1e4, 1e3, 1e2, 1e1]                    # strongest first: each fit starts from the one before
CLIP = 1e-5


def standardise(X, rows):
    mu, sd = X[rows].mean(0), X[rows].std(0)
    return mu, np.where(sd > 1e-6, sd, 1.0)


def ridge(X, y, w, lam, start=None, n_iter=30):
    """Weighted ridge logistic regression by Newton steps, intercept (last column of ones) not penalised."""
    k = X.shape[1]
    b = np.zeros(k) if start is None else start.copy()
    if start is None:
        b[-1] = logit(np.average(y, weights=w))
    pen = np.r_[np.full(k - 1, lam), 0.0]

    def loss(b):
        e = (X @ b.astype(np.float32)).astype(np.float64)
        return (w * (np.logaddexp(0, e) - y * e)).sum() + 0.5 * (pen * b * b).sum()

    f = loss(b)
    for _ in range(n_iter):
        p = expit(X @ b.astype(np.float32)).astype(np.float64)
        g = X.T @ (w * (y - p)).astype(np.float32) - pen * b
        H = ((X * (w * p * (1 - p)).astype(np.float32)[:, None]).T @ X).astype(np.float64)
        step = np.linalg.solve(H + np.diag(pen + 1e-6), g)
        while (new := loss(b + step)) > f + 1e-7 * abs(f) and np.abs(step).max() >= 1e-4:      # overshoot: halve the step
            step = step / 2
        b, f = b + step, new
        if np.abs(step).max() < 1e-4:
            break
    else:
        print(f"  WARNING: ridge did not converge (penalty {lam:g}, last step {np.abs(step).max():.2g})", flush=True)
    return b


def linear_oof(X, y, w, patient, train):
    """P(X-free) by ridge regression: out of fold on train, the model of all train rows on the others."""
    tr = np.nonzero(train)[0]
    folds = [(tr[a], tr[b]) for a, b in GroupKFold(5).split(tr, groups=patient[tr])]

    def design(fit):
        mu, sd = standardise(X, fit)
        return np.hstack([(X - mu) / sd, np.ones((len(X), 1))]).astype(np.float32)

    a, b = folds[0]
    Z, loss, beta, path = design(a), [], None, []
    for lam in PENALTIES:
        beta = ridge(Z[a], y[a], w[a], lam, beta)
        q = np.clip(expit(Z[b] @ beta), CLIP, 1 - CLIP)
        loss.append(-np.average(np.where(y[b] == 1, np.log(q), np.log(1 - q)), weights=w[b]))
        path.append(beta)
    j = int(np.argmin(loss))
    p = np.full(len(y), np.nan)
    p[b] = expit(Z[b] @ path[j])
    for a, b in folds[1:]:
        Z = design(a)
        p[b] = expit(Z[b] @ ridge(Z[a], y[a], w[a], PENALTIES[j], path[j]))
    Z = design(tr)
    p[~train] = expit(Z[~train] @ ridge(Z[tr], y[tr], w[tr], PENALTIES[j], path[j]))
    return np.clip(p, CLIP, 1 - CLIP), PENALTIES[j]


def stack(terms, y, w, train):
    Z = np.column_stack([logit(np.clip(t, CLIP, 1 - CLIP)) for t in terms] + [np.ones(len(y))])
    b = ridge(Z[train].astype(np.float32), y[train], w[train], 1e-3)
    return expit(Z @ b), b[:-1]


class Fast:
    """AUROC, average precision, PPV of the top 5 % for the disease (y = 0); the sort is done once per model."""

    def __init__(self, y, risk):
        self.o = np.argsort(-risk, kind="stable")
        self.sick = (y[self.o] == 0)

    def __call__(self, w):
        w = w[self.o]
        tp, n = np.cumsum(w * self.sick), np.cumsum(w)
        P, N, fp = tp[-1], n[-1] - tp[-1], n - tp
        ws = np.where(self.sick, w, 0)
        auc = 1 - (ws * fp).sum() / (P * N)                 # share of (sick, free) pairs with the sick ranked first
        with np.errstate(invalid="ignore", divide="ignore"):
            ap = np.nansum(ws * tp / n) / P
        c = np.searchsorted(n, 0.05 * n[-1])
        return np.array([auc, ap, tp[c] / n[c]])


def holm(p):
    p = np.asarray(p, float)
    o, h = np.argsort(p), np.empty(len(p))
    h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    return h


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--diseases", nargs="*", default=None)
    ap.add_argument("--outcome-horizon", type=int, default=365)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    from bert_data import load_yaml
    from partial_pooling import XFREE, expected_xfree
    from score import patient_weights
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    res = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    od, t0, H = res / "pooling", time.time(), args.outcome_horizon
    diseases = args.diseases or list(rcfg["diseases"])
    emb = {n: np.load(res / "embeddings" / e / f"{f}.npy", mmap_mode="r") for n, (e, f) in EMBEDDINGS.items()}

    pts = pl.read_parquet(res / "points.parquet").sort("point_id")
    lab = pl.read_parquet(res / "labels.parquet").filter(pl.col("gap") == 0) if H == 365 else pl.read_parquet(res / "labels_long.parquet")
    lab = lab.filter(pl.col("horizon") == H)
    risk = pl.read_parquet(od / "cache" / "risk.parquet").sort("point_id")
    X = pl.concat([risk.drop("point_id", "subject_id", "T", "last_visit"),
                   pl.read_parquet(od / "cache" / "extra_risk.parquet").sort("point_id").drop("point_id"),
                   pl.read_parquet(od / "cache" / "extra_alcohol.parquet").sort("point_id").drop("point_id")], how="horizontal").cast(pl.Float32).to_numpy()
    seen = risk["last_visit"].to_numpy() >= pts["T_day"].to_numpy() + H
    split, sid = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    assert all(len(v) == pts.height for v in emb.values()), "an embedding does not have one row per point"
    print(f"{X.shape[1]} tabular features; embeddings " + ", ".join(f"{n} {v.shape[1]}" for n, v in emb.items()), flush=True)

    rows, tests = [], []
    for d in diseases:
        status = lab.filter(pl.col("disease") == d).sort("point_id")["status"].to_numpy()
        keep = np.nonzero(((status == "positive") | np.isin(status, XFREE)) & seen)[0]
        y, patient, train = (status[keep] != "positive").astype(int), sid[keep], split[keep] == "train"
        w = np.zeros(len(y))
        for part in (train, ~train):
            w[part] = patient_weights(patient[part])
        f = od / "cache" / f"map_value_h{H}_{d}.npz"
        P = {}
        if f.exists():
            z = np.load(f)
            P = {k: z[k] for k in z.files if k != "keep"} if np.array_equal(z["keep"], keep) else {}
        if not P:
            Xd = X[keep]
            P["trees"] = expected_xfree(Xd, y, w, train, patient, args.seed)
            med = np.nan_to_num(np.nanmedian(Xd[train], 0))
            L = np.hstack([np.where(np.isnan(Xd), med, Xd), np.isnan(Xd)]).astype(np.float32)
            P["linear"], lam = linear_oof(L, y, w, patient, train)
            lams = [f"linear {lam:g}"]
            for n, v in emb.items():
                P[n], lam = linear_oof(v[keep].astype(np.float32), y, w, patient, train)
                lams.append(f"{n} {lam:g}")
            np.savez(f, keep=keep, **P)
            print(f"  {d}: penalties " + ", ".join(lams), flush=True)
        base = [P["trees"], P["linear"]]
        M, note = {"tabular": stack(base, y, w, train)[0]}, []
        for n in EMBEDDINGS:
            M[f"{n} alone"] = P[n]
            M[f"tabular + {n}"], c = stack(base + [P[n]], y, w, train)
            note.append(f"{n} {c[-1]:.2f}")
        M["tabular + bag + JEPA"] = stack(base + [P["bag"], P["JEPA"]], y, w, train)[0]

        ho, rng = ~train, np.random.default_rng(args.seed)
        yh, wh = y[ho], w[ho]
        uniq, inv = np.unique(patient[ho], return_inverse=True)
        S = {m: Fast(yh, 1 - q[ho]) for m, q in M.items()}
        point = {m: s(wh) for m, s in S.items()}
        D = {m: np.empty((args.n_boot, 3)) for m in M}
        for b in range(args.n_boot):
            k = wh * np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
            for m, s in S.items():
                D[m][b] = s(k)
        sick = float(1 - np.average(yh, weights=wh))
        for m in M:
            r = {"disease": d, "model": m, "patients_train": len(np.unique(patient[train])), "patients_held_out": len(uniq), "share_sick": sick}
            for j, k in enumerate(["auroc", "auprc", "ppv5"]):
                lo, hi = np.percentile(D[m][:, j], [2.5, 97.5])
                r |= {k: point[m][j], f"{k}_lo": lo, f"{k}_hi": hi}
            rows.append(r)
        for a, b in [("tabular + JEPA", "tabular"), ("tabular + bag", "tabular"), ("tabular + BERT", "tabular"),
                     ("tabular + bag + JEPA", "tabular + bag"), ("tabular + JEPA", "tabular + BERT")]:
            r = {"disease": d, "comparison": f"{a} - {b}"}
            for j, k in enumerate(["auroc", "auprc", "ppv5"]):
                g, dd = point[a][j] - point[b][j], D[a][:, j] - D[b][:, j]
                lo, hi = np.percentile(dd, [2.5, 97.5])
                r |= {k: g, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_p": float(2 * norm.sf(abs(g) / max(dd.std(), 1e-12)))}
            tests.append(r)
        print(f"{d}: n {len(uniq):,} held-out, {sick:.1%} sick, AUROC tabular {point['tabular'][0]:.3f}, "
              + ", ".join(f"+{n} {point[f'tabular + {n}'][0]:.3f}" for n in EMBEDDINGS) + f", weights {' '.join(note)} ({time.time() - t0:.0f}s)", flush=True)

    table, tests = pl.DataFrame(rows), pl.DataFrame(tests)
    parts = []
    for c in tests["comparison"].unique(maintain_order=True):
        t = tests.filter(pl.col("comparison") == c)
        t = t.with_columns(pl.Series("auroc_holm", holm(t["auroc_p"])), pl.Series("auprc_holm", holm(t["auprc_p"])), pl.Series("ppv5_holm", holm(t["ppv5_p"])))
        parts.append(t.with_columns(adds=(pl.col("auroc") > 0) & (pl.col("auroc_holm") < 0.05), useful=(pl.col("auroc") >= 0.01) & (pl.col("auroc_holm") < 0.05),
                                    worse=(pl.col("auroc") < 0) & (pl.col("auroc_holm") < 0.05)))
    tests = pl.concat(parts)
    table.write_csv(od / f"map_value_h{H}.csv", float_precision=5)
    tests.write_csv(od / f"map_value_tests_h{H}.csv", float_precision=6)
    with pl.Config(tbl_rows=200, tbl_cols=30, tbl_width_chars=250, float_precision=4, fmt_str_lengths=40):
        print(table.select("disease", "model", "auroc", "auprc", "ppv5"))
        print(tests.select("disease", "comparison", "auroc", "auroc_lo", "auroc_hi", "auroc_holm", "adds", "useful", "worse"))
        print(tests.group_by("comparison", maintain_order=True).agg(pl.col("adds").sum(), pl.col("useful").sum(), pl.col("worse").sum(), pl.col("auroc").mean(),
                                                                    pl.col("auprc").mean(), pl.col("ppv5").mean()))
    print(f"done ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
