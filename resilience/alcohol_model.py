"""Risk of liver disease in alcohol patients: does the map embedding add something to codes and blood tests?

alcohol_region.py left two explanations for the extra risk of liver region 1: the risk model learns from every patient
and may underestimate alcohol patients, or the map knows something the codes and blood tests do not say. Here the risk
model is trained on alcohol patients only, without and with the embedding (yy chose this experiment, 2026-12-27).

Patients   every evaluated point with an alcohol code at or before T (not only the high-r ones), outcome = liver code in
           (T, T + 3 years], same follow-up asked of everyone. Each patient weighs 1. Train / validation + test as usual.
Models     p = P(X-free); on train always out of fold by patient (5 folds)
  general      gradient boosting on codes, labs, severity, blood tests; trained on every patient
  trees        the same features and settings, trained on the alcohol patients only
  linear       ridge logistic regression on the same features (median for a missing value, plus a missing flag)
  tabular      logit P = c0 + c1 logit p_general + c2 logit p_trees + c3 logit p_linear, fitted on the train out-of-fold p:
               the best use of codes and blood tests, so that the embedding cannot win only by being a linear model
  emb          ridge logistic regression on the embedding (standardised, penalty chosen inside the train folds)
  tab+emb      the same with + c4 logit p_emb
  trees+PCA    sensitivity: trees on the features + 32 principal components of the embedding
Fixed before looking at the results: the map adds something if, on validation + test, the AUROC gain of tab+emb over
  tabular has a 95 % patient-bootstrap interval above 0 AND logit p_emb has p < 0.05 next to the three tabular terms.
  Main embedding: JEPA c. Controls, same steps: bag of codes and BERT (if they gain as much, the gain is not JEPA's).
Region     excess of X-free in region 1 and in the other high-risk alcohol patients under each model, and the difference.

Only aggregates are printed or written. Outputs: <out>/resilience/pooling/alcohol_model_{metrics,gain,region,importance}.csv

Usage (PowerShell), after alcohol_region.py --build:
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python alcohol_model.py
"""
import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
from scipy.special import expit, logit
from scipy.stats import norm
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))

HORIZON, REGION = 1095, 1
MEMBERS = "members_liver_h1095_fu_x-hepatitis.parquet"
EMBEDDINGS = {"JEPA": ("JEPA_D2_hist_z_tg_label", "c"), "bag of codes": ("bag", "bag"), "BERT": ("BERT_D2", "c")}
PENALTIES = [1e-5, 1e-4, 1e-3, 1e-2]                              # C of the logistic regression, weights summing to n


warnings.filterwarnings("ignore", message=".*C.*deprecated", category=FutureWarning)      # scikit-learn >= 1.10


def ridge(x, y, w, c):
    return LogisticRegression(C=c, max_iter=2000).fit(x, y, sample_weight=w)


def emb_model(E, y, w, patient, train):
    """P(X-free) from an embedding: out of fold on train, one model of all train patients on the others."""
    tr, p = np.nonzero(train)[0], np.full(len(y), np.nan)

    def choose(ix):                                               # penalty by log-loss, folds inside ix
        loss = np.zeros(len(PENALTIES))
        for a, b in GroupKFold(4).split(ix, groups=patient[ix]):
            sc = StandardScaler().fit(E[ix[a]])
            for j, c in enumerate(PENALTIES):
                q = ridge(sc.transform(E[ix[a]]), y[ix[a]], w[ix[a]], c).predict_proba(sc.transform(E[ix[b]]))[:, 1]
                loss[j] += log_loss(y[ix[b]], q, sample_weight=w[ix[b]], labels=[0, 1])
        return PENALTIES[int(loss.argmin())]

    for a, b in GroupKFold(5).split(tr, groups=patient[tr]):
        c, sc = choose(tr[a]), StandardScaler().fit(E[tr[a]])
        p[tr[b]] = ridge(sc.transform(E[tr[a]]), y[tr[a]], w[tr[a]], c).predict_proba(sc.transform(E[tr[b]]))[:, 1]
    c, sc = choose(tr), StandardScaler().fit(E[tr])
    p[~train] = ridge(sc.transform(E[tr]), y[tr], w[tr], c).predict_proba(sc.transform(E[~train]))[:, 1]
    return np.clip(p, 1e-4, 1 - 1e-4), c


def wlogit(y, X, w, n_iter=50):
    """Weighted logistic regression by Newton steps: coefficients and a sandwich covariance (rows of a patient share w)."""
    b = np.zeros(X.shape[1])
    for _ in range(n_iter):
        p = expit(X @ b)
        H = (X * (w * p * (1 - p))[:, None]).T @ X + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (w * (y - p)))
        b = b + np.clip(step, -3, 3)
        if np.abs(step).max() < 1e-8:
            break
    return b, np.linalg.inv(H), X * (w * (y - expit(X @ b)))[:, None]


def clustered(y, X, w, patient):
    """wlogit with standard errors clustered by patient."""
    b, Hi, s = wlogit(y, X, w)
    _, inv = np.unique(patient, return_inverse=True)
    S = np.zeros((inv.max() + 1, X.shape[1]))
    np.add.at(S, inv, s)
    return b, np.sqrt(np.diag(Hi @ (S.T @ S) @ Hi))


def scores(y, p, w):
    """AUROC and average precision for getting liver disease (y = 1 is X-free), log-loss."""
    return np.array([roc_auc_score(y, p, sample_weight=w), average_precision_score(1 - y, 1 - p, sample_weight=w),
                     log_loss(y, p, sample_weight=w)])


def boot(y, P, w, patient, base, n_boot, rng):
    """Patient bootstrap of the three scores of every model (same draws, so gains over base are paired)."""
    uniq, inv = np.unique(patient, return_inverse=True)
    draws = {m: [] for m in P}
    while len(draws[base]) < n_boot:
        k = w * np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
        s = k > 0
        if len(np.unique(y[s])) < 2:
            continue
        for m in P:
            draws[m].append(scores(y[s], P[m][s], k[s]))
    return {m: np.array(v) for m, v in draws.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    from alcohol_region import excess
    from bert_data import load_yaml
    from partial_pooling import EXTRA_RISK, XFREE, expected_xfree
    from score import patient_weights
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    res = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    od, rng, t0 = res / "pooling", np.random.default_rng(args.seed), time.time()
    for e, f in EMBEDDINGS.values():
        assert (res / "embeddings" / e / f"{f}.npy").exists(), f"embeddings/{e}/{f}.npy is missing"

    pts = pl.read_parquet(res / "points.parquet").sort("point_id")
    status = (pl.read_parquet(res / "labels_long.parquet").filter((pl.col("horizon") == HORIZON) & (pl.col("disease") == "liver"))
                .sort("point_id")["status"].to_numpy())
    risk = pl.read_parquet(od / "cache" / "risk.parquet").sort("point_id")
    extra = pl.read_parquet(od / "cache" / "extra_risk.parquet").sort("point_id").select(
        [f"x_{c}" for g in ("hepatitis", "liver_signs") for c in EXTRA_RISK[g]])
    alcohol = pl.read_parquet(od / "cache" / "extra_alcohol.parquet").sort("point_id").drop("point_id")
    X = pl.concat([risk.drop("point_id", "subject_id", "T", "last_visit"), extra, alcohol], how="horizontal").cast(pl.Float32)
    names, seen = X.columns, risk["last_visit"].to_numpy() >= pts["T_day"].to_numpy() + HORIZON
    keep = np.nonzero(((status == "positive") | np.isin(status, XFREE)) & seen)[0]
    X, split = X.to_numpy()[keep], pts["split"].to_numpy()[keep]
    patient, y = pts["subject_id"].to_numpy()[keep], (status[keep] != "positive").astype(int)
    train, alc = split == "train", X[:, names.index("sev_alcohol_n")] > 0

    def weights(mask):
        w = np.zeros(len(y))
        for part in (train, ~train):
            w[mask & part] = patient_weights(patient[mask & part])
        return w

    wall, w = weights(np.ones(len(y), bool)), weights(alc)
    print(f"alcohol patients: train {len(np.unique(patient[alc & train]))}, held-out {len(np.unique(patient[alc & ~train]))}; points {alc.sum():,}, "
          f"weighted share with liver disease {1 - np.average(y[alc & train], weights=w[alc & train]):.3f} / {1 - np.average(y[alc & ~train], weights=w[alc & ~train]):.3f}", flush=True)

    p_all = expected_xfree(X, y, wall, train, patient, args.seed)
    A = np.nonzero(alc)[0]
    Xa, ya, wa, ta, pa = X[A], y[A], w[A], train[A], patient[A]
    p_tab = expected_xfree(Xa, ya, wa, ta, pa, args.seed)
    med = np.nan_to_num(np.nanmedian(Xa[ta], 0))
    L = np.hstack([np.where(np.isnan(Xa), med, Xa), np.isnan(Xa)]).astype(np.float32)
    p_lin, c = emb_model(L, ya, wa, pa, ta)
    print(f"gradient boosting models ({time.time() - t0:.0f}s)", flush=True)
    one, ho = np.ones(len(A)), ~ta
    B = np.column_stack([one, logit(p_all[A]), logit(p_tab), logit(p_lin)])       # the tabular terms
    b, *_ = wlogit(ya[ta], B[ta], wa[ta])
    print(f"weights of general / trees / linear in the tabular model: {b[1]:.2f} / {b[2]:.2f} / {b[3]:.2f}")
    P = {"general (trained on everyone)": p_all[A], "trees, alcohol only": p_tab, "linear, alcohol only": p_lin, "tabular": expit(B @ b)}
    # is the general model too optimistic in alcohol patients? observed against expected, one number per half
    for nm, s in [("train", ta), ("held-out", ho)]:
        for m, q in [("general", p_all[A]), ("alcohol only", p_tab), ("tabular", P["tabular"])]:
            c, se = calibration(ya[s], logit(q[s]), wa[s], pa[s])
            print(f"  {nm} | {m} model: X-free {np.average(ya[s], weights=wa[s]):.3f}, expected {np.average(q[s], weights=wa[s]):.3f}, "
                  f"log odds shift {c:+.3f} ({c - 1.96 * se:+.3f} to {c + 1.96 * se:+.3f})", flush=True)

    gain = []
    for name, (e, f) in EMBEDDINGS.items():
        E = np.load(res / "embeddings" / e / f"{f}.npy", mmap_mode="r")[keep[A]].astype(np.float32)
        p_emb, c = emb_model(E, ya, wa, pa, ta)
        Z = np.column_stack([B, logit(p_emb)])
        b, *_ = wlogit(ya[ta], Z[ta], wa[ta])
        P |= {f"{name} embedding": p_emb, f"tabular + {name}": expit(Z @ b)}
        bh, se = clustered(ya[ho], Z[ho], wa[ho], pa[ho])
        gain.append({"embedding": name, "C": c, "weight_embedding": b[-1], "coef_held_out": bh[-1], "se": se[-1],
                     "p_held_out": float(norm.sf(bh[-1] / se[-1]))})
        if name == "JEPA":
            pc = PCA(32, random_state=args.seed).fit(E[ta])
            P["trees + 32 JEPA components"] = expected_xfree(np.hstack([Xa, pc.transform(E)]), ya, wa, ta, pa, args.seed)
        print(f"{name}: C {c}, weight {b[-1]:.2f} ({time.time() - t0:.0f}s)", flush=True)
    # does JEPA add to the tabular model and the bag of codes together?
    Z = np.column_stack([B, logit(P["bag of codes embedding"]), logit(P["JEPA embedding"])])
    bh, se = clustered(ya[ho], Z[ho], wa[ho], pa[ho])
    print(f"JEPA next to tabular and bag of codes, held-out: coefficient {bh[-1]:.2f}, one-sided p {norm.sf(bh[-1] / se[-1]):.2g}")

    D = boot(ya[ho], {m: q[ho] for m, q in P.items()}, wa[ho], pa[ho], "tabular", args.n_boot, rng)
    rows, base = [], scores(ya[ho], P["tabular"][ho], wa[ho])
    for m, q in P.items():
        s, d = scores(ya[ho], q[ho], wa[ho]), D[m] - D["tabular"]
        row = {"model": m}
        for j, k in enumerate(["auroc", "auprc", "logloss"]):
            lo, hi = np.percentile(D[m][:, j], [2.5, 97.5])
            glo, ghi = np.percentile(d[:, j], [2.5, 97.5])
            row |= {k: s[j], f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_gain": s[j] - base[j], f"{k}_gain_lo": glo, f"{k}_gain_hi": ghi}
        rows.append(row)
    for a, b_ in [("tabular + JEPA", "tabular + bag of codes"), ("tabular + JEPA", "tabular + BERT")]:
        d = D[a][:, 0] - D[b_][:, 0]
        print(f"AUROC {a} minus {b_}: {scores(ya[ho], P[a][ho], wa[ho])[0] - scores(ya[ho], P[b_][ho], wa[ho])[0]:+.4f} ({np.percentile(d, 2.5):+.4f} to {np.percentile(d, 97.5):+.4f})")
    metrics, gain = pl.DataFrame(rows), pl.DataFrame(gain)
    j = metrics.filter(pl.col("model") == "tabular + JEPA").row(0, named=True)
    ok = j["auroc_gain_lo"] > 0 and gain["p_held_out"][0] < 0.05
    print(f"DECISION RULE: the JEPA embedding {'adds' if ok else 'does not add'} to codes and blood tests in alcohol patients")

    # region 1 against the other high-risk alcohol patients, under each model
    m = pl.read_parquet(od / "cache" / MEMBERS)
    pos = np.full(pts.height, -1)
    pos[keep[A]] = np.arange(len(A))
    i = pos[m["point_id"].to_numpy()]
    g, i = m["region"].to_numpy()[i >= 0], i[i >= 0]
    rows = []
    for name, q in P.items():
        for nm, s in [("train", ta[i]), ("held-out", ho[i])]:
            r, o = i[s & (g == REGION)], i[s & (g != REGION)]
            (a, sa), (b_, sb) = excess(ya[r], logit(q[r])), excess(ya[o], logit(q[o]))
            d, se = a - b_, np.hypot(sa, sb)
            rows.append({"model": name, "split": nm, "n_region": len(r) // 10 * 10, "n_other": len(o) // 10 * 10, "region_excess": a, "region_lo": a - 1.96 * sa,
                         "region_hi": a + 1.96 * sa, "other_excess": b_, "other_lo": b_ - 1.96 * sb, "other_hi": b_ + 1.96 * sb,
                         "difference": d, "diff_lo": d - 1.96 * se, "diff_hi": d + 1.96 * se, "p": float(2 * norm.sf(abs(d / se)))})
    region = pl.DataFrame(rows)

    # what the alcohol-only model uses: AUROC lost on held-out when one column family is shuffled between points
    fam = {}
    for k, n in enumerate(names):
        root = n
        for end in ("_min", "_max", "_n_year", "_since", "_n"):
            root = root.removesuffix(end)
        fam.setdefault(root, []).append(k)
    tr = np.nonzero(ta)[0]
    gb = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=100, l2_regularization=1.0,
                                        random_state=args.seed).fit(Xa[tr], ya[tr], sample_weight=wa[tr])
    Xh, full = Xa[ho], roc_auc_score(ya[ho], gb.predict_proba(Xa[ho])[:, 1], sample_weight=wa[ho])
    rows = []
    for root, cols in fam.items():
        drop = []
        for _ in range(5):
            Xs = Xh.copy()
            Xs[:, cols] = Xh[rng.permutation(len(Xh))][:, cols]
            drop.append(full - roc_auc_score(ya[ho], gb.predict_proba(Xs)[:, 1], sample_weight=wa[ho]))
        rows.append({"feature": root, "auroc_drop": float(np.mean(drop)), "sd": float(np.std(drop))})
    importance = pl.DataFrame(rows).sort("auroc_drop", descending=True).head(15)

    for n, df in [("metrics", metrics), ("gain", gain), ("region", region), ("importance", importance)]:
        df.write_csv(od / f"alcohol_model_{n}.csv", float_precision=4)
        with pl.Config(tbl_rows=40, tbl_cols=30, tbl_width_chars=260, float_precision=3, fmt_str_lengths=45):
            print(n, df)
    print(f"done ({time.time() - t0:.0f}s)")


def calibration(y, eta, w, patient):
    """Log odds shift between observed and expected X-free (offset eta), standard error clustered by patient."""
    c = 0.0
    for _ in range(50):
        p = expit(eta + c)
        step = (w * (y - p)).sum() / (w * p * (1 - p)).sum()
        c += step
        if abs(step) < 1e-9:
            break
    p = expit(eta + c)
    _, inv = np.unique(patient, return_inverse=True)
    s = np.bincount(inv, w * (y - p))
    return c, float(np.sqrt((s ** 2).sum()) / (w * p * (1 - p)).sum())


if __name__ == "__main__":
    main()
