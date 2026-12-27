"""Partial pooling of the resilience rate over regions of a map: do some latent regions keep high-risk patients
X-free more often than their known risk factors explain, and is that more than luck?

Question (yy, 2026-12-27): among the patients with a high score r, find the regions of the map with an excess of
X-free patients. A small region gives an extreme rate by chance, so each region's excess is pulled towards 0, a lot
when the region is small and little when it is large.

Patients   high-risk = top q of r (cut per split on the evaluated points, as score.py), known outcome at T + H (X-free
           needs follow-up to T + H, build_labels.py); one point per patient, the first one. Z = 1 when X-free.
Expected   p_i = P(X-free) from a separate risk model that never sees the map nor r: gradient boosting on age, sex,
           visits, past diseases, risk-factor codes and labs at or before T; fitted on all evaluated train points
           (each patient weighs 1), 5 folds by patient, so no patient is scored by a model that saw its outcome.
           r itself cannot be the expected risk: r is already the outcome share of the neighbours (circular).
Regions    k-means (cosine) on the centred vectors of the high-risk TRAIN patients, without the outcome;
           validation / test patients go to the nearest centre.
Model      logit P(Z_i = 1) = a + b logit(p_i) + u_j,   u_j ~ N(0, tau^2),   j = region of patient i
           a, b recalibrate the risk model on the high-risk patients. (a, b, tau) by marginal maximum likelihood, u_j
           integrated on a grid; u_j is reported as its posterior mean and 95 % credible interval, averaged over tau.
Tests      1. tau > 0 on train: likelihood ratio, p-value from data simulated without regions (tau = 0)
           2. held-out: do the train u_j predict the X-free patients of validation + test beyond p_i?
              slope of u_j (1 = the pooled values have the right size, 0 = nothing), one-sided p
           3. held-out log-loss: no region / raw region rate / pooled region rate
           Decision rule, fixed before looking at the results: regions really differ if 1 AND 2 have p < 0.05.
           Extension (2026-12-27, after the CKD 1-year run, before the others): k-means depends on its start, so
           each p is combined over 5 starts as 2 x median (valid whatever their dependence); the larger of the two
           p is corrected over the diseases (Holm); and the result must hold with the same follow-up for everyone.
Features   per feature at or before T (ICD category, drug, lab high / low): log odds ratio of X-free among the
           high-risk train patients, adjusted for p_i; pooled over features, beta_f ~ N(m, s^2); then the same
           estimate on validation + test for the features whose pooled interval excludes 0.

Patient-level data stay in the folder (cache/). The CSV outputs are aggregates; counts below 10 are left empty.
Outputs in <out>/resilience/pooling/: settings.csv, regions.csv, region_features.csv, features.csv, calibration.csv

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python partial_pooling.py --diseases ckd
  python partial_pooling.py --outcome-horizon 1095 --n-sim 0      # X-free at 3 years, every disease
  python partial_pooling.py                       # every disease (the cache is reused)
  python partial_pooling.py --diseases liver --outcome-horizon 1095 --same-follow-up --n-sim 0 --extra-risk hepatitis
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from joblib import Parallel, delayed
from scipy.optimize import minimize
from scipy.sparse import csr_matrix
from scipy.special import expit, log_expit, logit
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))

XFREE = ["tested_abnormal", "tested_negative", "untested"]
GRID = np.linspace(-5, 5, 51)                        # standardised region effect z = u / tau
U = np.linspace(-4, 4, 401)                          # region effect u
TAUS = np.linspace(0.02, 2, 100)
LOG_W = norm.logpdf(GRID) - np.log(np.exp(norm.logpdf(GRID)).sum())
RISK_CODES = {                                       # risk factors outside the diseases of the config
    "hypertension": [[10, "^I1[0-6]"], [9, "^40[1-5]"]], "obesity": [[10, "^E66"], [9, "^2780"]],
    "lipids": [[10, "^E78"], [9, "^272"]], "proteinuria": [[10, "^R80"], [9, "^7910"]],
    "smoking": [[10, "^F17"], [10, "^Z87891"], [9, "^3051"], [9, "^V1582"]],
    "cancer": [[10, "^C"], [9, "^(1[4-9]|20)"]], "copd": [[10, "^J44"], [9, "^49[126]"]],
    "coronary": [[10, "^I25"], [9, "^414"]], "stroke": [[10, "^I6[0-9]"], [9, "^43[0-8]"]],
    "anaemia": [[10, "^D[56]"], [9, "^28[0-5]"]], "alcohol": [[10, "^F10"], [9, "^30[35]0"]],
    "gout": [[10, "^M10"], [9, "^274"]], "stones": [[10, "^N20"], [9, "^592"]]}
# extra risk factors, added on request (--extra-risk) after the liver and AF regions of 2026-12-27 pointed to them:
# {group: {column: codes, or a drug-name regex}}, each known at or before T
EXTRA_RISK = {
    "hepatitis": {"viral_hepatitis": [[10, "^B1[5-9]"], [10, "^Z225"], [9, "^070"], [9, "^V026"]]},
    "liver_signs": {                                 # liver disease that is not the outcome, alcohol harm, HIV
        "other_liver": [[10, "^K7[1356]"], [9, "^571[489]"], [9, "^573"], [9, "^7948"], [10, "^R74"], [9, "^7904"]],
        "alcohol_mental": [[9, "^291"]], "drug_use": [[10, "^F1[1-69]"], [9, "^30[45]"]],
        "varices": [[10, "^I85"], [9, "^456[0-2]"]], "low_platelets": [[10, "^D69[56]"], [9, "^287[345]"]],
        "hiv": [[10, "^B20"], [10, "^Z21"], [9, "^042"], [9, "^V08"]]},
    "anticoagulation": {
        "warfarin": "warfarin|coumadin|jantoven", "doac": "apixaban|eliquis|rivaroxaban|xarelto|dabigatran|pradaxa|edoxaban",
        "long_term_anticoagulant": [[10, "^Z7901"], [9, "^V5861"]],
        "old_clot": [[10, "^Z867[1]"], [10, "^I2782"], [10, "^I825"], [9, "^V125[125]"], [9, "^4162"], [9, "^4535"]],
        "thrombophilia": [[10, "^D68[56]"], [9, "^2898[12]"]],
        "heart_valve": [[10, "^Z95[234]"], [10, "^I3[4-7]"], [10, "^I0[5-8]"], [9, "^V422"], [9, "^V433"], [9, "^39[4-7]"], [9, "^424"]],
        "other_rhythm": [[10, "^I4[79]"], [10, "^R00[012]"], [9, "^427[0-24-9]"], [9, "^785[01]"]]}}


# ---- 1. the partial pooling model -------------------------------------------------------------------------
def region_loglik(theta, z, x, region, n_reg):
    """log P(outcomes of region j | z_grid) for every region (rows) and grid value (columns)."""
    a, b, tau = theta[0], theta[1], np.exp(theta[2])
    eta = (a + b * x)[:, None] + tau * GRID[None, :]
    ll = np.where(z[:, None] == 1, log_expit(eta), log_expit(-eta))
    return csr_matrix((np.ones(len(z)), (region, np.arange(len(z)))), shape=(n_reg, len(z))) @ ll   # sum per region


def marginal(theta, z, x, region, n_reg):
    s = region_loglik(theta, z, x, region, n_reg) + LOG_W
    top = s.max(1, keepdims=True)
    return float((top[:, 0] + np.log(np.exp(s - top).sum(1))).sum())


def fit_fixed(z, X, offset=None, n_iter=50, ridge=1e-6):
    """Logistic regression by Newton steps: coefficients, covariance, log-likelihood."""
    beta, off = np.zeros(X.shape[1]), np.zeros(len(z)) if offset is None else offset
    for _ in range(n_iter):
        p = expit(off + X @ beta)
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (z - p) - ridge * beta)
        beta = beta + np.clip(step, -3, 3)
        if np.abs(step).max() < 1e-8:
            break
    eta = off + X @ beta
    return beta, np.linalg.inv(H), float(np.where(z == 1, log_expit(eta), log_expit(-eta)).sum())


def fit_pooling(z, x, region, n_reg, effects=True):
    """(a, b, tau) by marginal maximum likelihood, the likelihood ratio against tau = 0, and u_j."""
    b0, _, ll0 = fit_fixed(z, np.column_stack([np.ones(len(x)), x]))
    best = None
    for t0 in (np.log(0.1), np.log(0.4)):
        m = minimize(lambda th: -marginal(th, z, x, region, n_reg), [b0[0], b0[1], t0], method="L-BFGS-B",
                     bounds=[(None, None), (None, None), (np.log(1e-3), np.log(5))])
        best = m if best is None or m.fun < best.fun else best
    a, b, tau = best.x[0], best.x[1], np.exp(best.x[2])
    fit = {"a": a, "b": b, "tau": tau, "lr": max(0.0, 2 * (-best.fun - ll0)), "fixed": b0}
    return fit | posterior(a, b, z, x, region, n_reg) if effects else fit


def posterior(a, b, z, x, region, n_reg):
    """u_j given the data, averaged over tau (flat prior on 0-2), so the intervals carry the uncertainty of tau."""
    eta = (a + b * x)[:, None] + U[None, :]
    ll = np.where(z[:, None] == 1, log_expit(eta), log_expit(-eta))
    ll = csr_matrix((np.ones(len(z)), (region, np.arange(len(z)))), shape=(n_reg, len(z))) @ ll
    lik = np.exp(ll - ll.max(1, keepdims=True))
    prior = np.exp(-0.5 * (U[None, :] / TAUS[:, None]) ** 2)
    prior /= prior.sum(1, keepdims=True)                          # taus x u
    m = lik @ prior.T                                             # regions x taus: evidence of each region
    lw = np.log(m).sum(0)
    wt = np.exp(lw - lw.max())
    wt /= wt.sum()
    post = lik * ((wt / m) @ prior)                               # regions x u, each row sums to 1
    cdf, ct = np.cumsum(post, 1), np.cumsum(wt)
    q = lambda c: np.array([np.interp(c, cdf[j], U) for j in range(n_reg)])  # noqa: E731
    return {"u": post @ U, "lo": q(0.025), "hi": q(0.975), "p_pos": post[:, U > 0].sum(1),
            "tau_lo": float(np.interp(0.025, ct, TAUS)), "tau_hi": float(np.interp(0.975, ct, TAUS))}


def null_lr(z, x, region, n_reg):
    return fit_pooling(z, x, region, n_reg, effects=False)["lr"]


def lr_pvalue(fit, z, x, region, n_reg, n_sim, rng):
    """P(LR at least as large | no region effect), by simulation of the outcomes from a + b x."""
    from partial_pooling import null_lr as task     # by module name: joblib cannot pickle scipy's expit out of __main__
    p0 = expit(fit["fixed"][0] + fit["fixed"][1] * x)
    draws = [(rng.random(len(x)) < p0).astype(int) for _ in range(n_sim)]
    sims = np.array(Parallel(n_jobs=-2)(delayed(task)(d, x, region, n_reg) for d in draws))
    return float((1 + (sims >= fit["lr"] - 1e-9).sum()) / (n_sim + 1))


def raw_effect(z, eta, region, n_reg):
    """Unpooled region effect: log odds of (observed + 0.5) against the expected count."""
    n, o = np.bincount(region, minlength=n_reg), np.bincount(region, z, n_reg)
    e = np.bincount(region, expit(eta), n_reg)
    return np.log((o + .5) / (n - o + .5)) - np.log((e + .5) / (n - e + .5))


def held_out(fit, tr, ho, n_reg, rng, n_perm=2000):
    """Do the train region effects predict the held-out outcomes beyond the expected risk?"""
    eta = fit["a"] + fit["b"] * ho["x"]
    raw = raw_effect(tr["z"], fit["a"] + fit["b"] * tr["x"], tr["region"], n_reg)
    z, g = ho["z"], ho["region"]
    one = np.ones((len(z), 1))
    res = {}
    if fit["tau"] > 0.01:
        beta, cov, _ = fit_fixed(z, np.column_stack([one, fit["u"][g]]), eta)
        se = np.sqrt(cov[1, 1])
        res = {"slope": beta[1], "slope_lo": beta[1] - 1.96 * se, "slope_hi": beta[1] + 1.96 * se,
               "p_held_out": float(norm.sf(beta[1] / se))}
        # the same question with the region names shuffled: excess of each region x its u
        a0 = fit_fixed(z, one, eta)[0][0]
        excess = np.bincount(g, z - expit(eta + a0), n_reg)
        perm = np.array([(rng.permutation(fit["u"]) * excess).sum() for _ in range(n_perm)])
        res["p_shuffle"] = float((1 + (perm >= (fit["u"] * excess).sum()).sum()) / (n_perm + 1))
    ll = {}
    for name, u in [("none", np.zeros(n_reg)), ("raw", raw), ("pooled", fit["u"])]:
        e = eta + u[g]
        e = e + fit_fixed(z, one, e)[0][0]
        ll[name] = np.where(z == 1, log_expit(e), log_expit(-e))
        res[f"logloss_{name}"] = -float(ll[name].mean())
    ix = rng.integers(0, len(z), (1000, len(z)))
    for other in ["none", "raw"]:
        d = (ll["pooled"] - ll[other])[ix].mean(1)
        res[f"gain_vs_{other}_lo"], res[f"gain_vs_{other}_hi"] = (float(v) for v in np.percentile(d, [2.5, 97.5]))
    return res, raw


# ---- 2. features at the landmark ---------------------------------------------------------------------------
def risk_table(pts, labels, src, diseases):
    """One row per point: age, sex, visits, past diseases, risk-factor codes and labs known at T."""
    from build_labels import CREATININE, code_days, day_of, egfr, lab
    f = pts.select("point_id", "subject_id", pl.col("T_day").cast(pl.Int64).alias("T"), "age_years", "h",
                   female=pl.col("gender").str.to_lowercase().str.starts_with("f").cast(pl.Int8),
                   admission=(pl.col("kind") == "admission").cast(pl.Int8), stay=pl.col("T_day") - pl.col("start_day"))
    for d in diseases:                                # past disease: onset at or before T
        s = labels.filter(pl.col("disease") == d).sort("point_id")["status"]
        f = f.with_columns((s == "prevalent").cast(pl.Int8).alias(f"past_{d}"))
    for name, codes in RISK_CODES.items():
        first = code_days(src["dx"], codes).group_by("subject_id").agg(pl.col("day").min().alias("_d"))
        f = (f.join(first, on="subject_id", how="left", maintain_order="left")
              .with_columns((pl.col("_d") <= pl.col("T")).fill_null(False).cast(pl.Int8).alias(f"code_{name}")).drop("_d"))
    series = {f"lab_{i}": lab(src["labs"], i) for i in src["labs"]["itemid"].unique().sort().to_list()}
    series["egfr"] = egfr(lab(src["labs"], CREATININE), src["patients"]).rename({"egfr": "value"})
    f = f.sort("T")
    for name, df in series.items():                   # last value, lowest, highest, number of results, days since the last
        s = (df.with_columns(day_of(pl.col("time")).cast(pl.Int64).alias("day")).sort("subject_id", "time")
               .with_columns(pl.col("value").cum_min().over("subject_id").alias("_min"),
                             pl.col("value").cum_max().over("subject_id").alias("_max"),
                             pl.int_range(1, pl.len() + 1).over("subject_id").alias("_n"))
               .group_by("subject_id", "day", maintain_order=True).last()
               .select("subject_id", "day", pl.col("value").alias(name), pl.col("_min").alias(f"{name}_min"),
                       pl.col("_max").alias(f"{name}_max"), pl.col("_n").alias(f"{name}_n")).sort("day"))
        f = (f.join_asof(s, left_on="T", right_on="day", by="subject_id", strategy="backward", check_sortedness=False)
              .with_columns((pl.col("T") - pl.col("day")).alias(f"{name}_since"), pl.col(f"{name}_n").fill_null(0)).drop("day"))
    last = src["last_visit"].select("subject_id", pl.col("last_visit").cast(pl.Int64))
    return f.join(last, on="subject_id", how="left").sort("point_id")


def extra_risk_table(pts, src, groups):
    """One 0/1 column per extra risk factor of the groups: a code or a drug on or before T."""
    from build_labels import code_days, day_of
    f = pts.select("point_id", "subject_id", pl.col("T_day").cast(pl.Int64).alias("T"))
    for g in groups:
        for name, rule in EXTRA_RISK[g].items():
            if isinstance(rule, str):
                days = (src["drugs"].filter(pl.col("drug").str.contains(rule))
                                    .select("subject_id", day_of(pl.col("time")).alias("day")))
            else:
                days = code_days(src["dx"], rule)
            first = days.group_by("subject_id").agg(pl.col("day").min().cast(pl.Int64).alias("_d"))
            f = (f.join(first, on="subject_id", how="left", maintain_order="left")
                  .with_columns((pl.col("_d") <= pl.col("T")).fill_null(False).cast(pl.Int8).alias(f"x_{name}")).drop("_d"))
    return f.sort("point_id").drop("subject_id", "T")


def in_notes_before(pts, men, disease):
    """True for the points with the disease affirmed in a discharge list of the patient dated at or before T."""
    first = (men.filter((pl.col("disease") == disease) & (pl.col("tag") == "affirmed"))
                .group_by("subject_id").agg(pl.col("day").min().cast(pl.Int64).alias("_d")))
    return (pts.join(first, on="subject_id", how="left", maintain_order="left")
               .select((pl.col("_d") <= pl.col("T_day")).fill_null(False)).to_series().to_numpy())


def high_risk_features(res_dir, out, src, pts, ids):
    """Features of the points ids at or before T: ICD categories, drugs, and labs whose last result is high / low."""
    import pyarrow.parquet as pq
    from build_labels import day_of
    from verify_resilient import lab_features
    who = pts.filter(pl.col("point_id").is_in(ids)).select("point_id", "subject_id", pl.col("T_day").cast(pl.Int64).alias("T"))
    subj = who["subject_id"].unique()
    dx = src["dx"].select("subject_id", pl.col("day").cast(pl.Int64), (
        pl.lit("ICD") + pl.col("icd_version").cast(pl.String) + " " + pl.col("icd_code").str.slice(0, 3)).alias("feature"))
    drugs = (src["drugs"].select("subject_id", day_of(pl.col("time")).cast(pl.Int64).alias("day"), (
        pl.lit("drug ") + pl.col("drug").str.extract(r"^([a-z][a-z\-]+)", 1)).alias("feature")).drop_nulls("feature"))
    ev = pl.concat([dx, drugs]).filter(pl.col("subject_id").is_in(subj.implode())).unique()
    a = who.join(ev, on="subject_id").filter(pl.col("day") <= pl.col("T")).select("point_id", "feature").unique()
    f, parts = pq.ParquetFile(out / "events_binned.parquet"), []
    for i in range(f.metadata.num_row_groups):
        t = pl.from_arrow(f.read_row_group(i, columns=["subject_id", "days_since_birth", "source", "label", "quantile_bin"]))
        t = t.filter((pl.col("source") == "labevents") & pl.col("quantile_bin").str.starts_with("Q")
                     & pl.col("subject_id").is_in(subj.implode()))
        if t.height:
            parts.append(t.select("subject_id", pl.col("days_since_birth").cast(pl.Int64).alias("day"),
                                  pl.col("label").cast(pl.String), pl.col("quantile_bin").cast(pl.String)))
    labs = lab_features(pl.concat(parts))
    # label and level as Categorical: polars crashes (access violation) on this group_by with 56 million string rows
    b = (who.join(labs, on="subject_id").filter(pl.col("day") <= pl.col("T"))
            .with_columns(pl.col("label", "level").cast(pl.Categorical)).sort("day", maintain_order=True)
            .group_by("point_id", "label").agg(pl.col("level").last())
            .with_columns(pl.col("label", "level").cast(pl.String)).filter(pl.col("level") != "normal")
            .select("point_id", (pl.lit("lab ") + pl.col("label") + " " + pl.col("level")).alias("feature")))
    return pl.concat([a, b])


def expected_xfree(X, y, w, train, patient, seed):
    """P(X-free) of every row: out-of-fold for the train patients, mean of the 5 fold models for the others."""
    p, rest = np.full(len(y), np.nan), ~train
    p[rest] = 0
    tr = np.nonzero(train)[0]
    for fit_ix, out_ix in GroupKFold(5).split(tr, groups=patient[tr]):
        m = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=100,
                                           l2_regularization=1.0, random_state=seed)
        m.fit(X[tr[fit_ix]], y[tr[fit_ix]], sample_weight=w[tr[fit_ix]])
        p[tr[out_ix]] = m.predict_proba(X[tr[out_ix]])[:, 1]
        p[rest] += m.predict_proba(X[rest])[:, 1] / 5
    return np.clip(p, 1e-4, 1 - 1e-4)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-9)


def regions(v, train, k, seed):
    km = KMeans(k, n_init=5, random_state=seed).fit(v[train])
    centres = unit(km.cluster_centers_)
    return (v @ centres.T).argmax(1), centres


# ---- 3. pooled feature effects -----------------------------------------------------------------------------
def feature_effects(F, z, x):
    """Log odds ratio of X-free per binary feature (columns of F), adjusted for a + b x."""
    beta, se = np.full(F.shape[1], np.nan), np.full(F.shape[1], np.nan)
    for j in range(F.shape[1]):
        b, cov, _ = fit_fixed(z, np.column_stack([np.ones(len(z)), x, F[:, j]]))
        beta[j], se[j] = b[2], np.sqrt(cov[2, 2])
    return beta, se


def pool_normal(beta, se):
    """beta_f ~ N(m, s^2), estimate ~ N(beta_f, se_f^2): m, s by maximum likelihood, then posterior mean and sd."""
    nll = lambda t: 0.5 * (np.log(np.exp(2 * t[1]) + se ** 2) + (beta - t[0]) ** 2 / (np.exp(2 * t[1]) + se ** 2)).sum()  # noqa: E731
    t = minimize(nll, [0.0, np.log(0.2)], method="L-BFGS-B", bounds=[(-2, 2), (np.log(1e-3), np.log(3))]).x
    m, s2 = t[0], np.exp(2 * t[1])
    w = s2 / (s2 + se ** 2)
    return m, np.sqrt(s2), w, w * beta + (1 - w) * m, np.sqrt(w) * se


def bh(p):
    o = np.argsort(p)
    q = np.empty(len(p))
    q[o] = np.minimum.accumulate((np.asarray(p)[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return np.minimum(q, 1)


# ---- 4. one disease ------------------------------------------------------------------------------------------
def top_points(r, y, split, patient, q):
    """Evaluated points in the top q of r of their split (patient-weighted cut, as score.py), first one per patient
    (points are sorted by patient and time)."""
    from score import patient_weights
    from verify_map import weighted_cut
    keep = np.zeros(len(r), bool)
    for sp in ["train", "val", "test"]:
        ev = ~np.isnan(y) & (split == sp)
        keep |= ev & (r >= weighted_cut(r[ev], patient_weights(patient[ev]), q))
    rows = np.nonzero(keep)[0]
    return rows[np.unique(patient[rows], return_index=True)[1]]


def summarise(st):
    """Per disease: tau and the two p-values over the 5 k-means starts (2 x median), Holm over the diseases."""
    rows = []
    for d in st["disease"].unique(maintain_order=True):
        row = {"disease": d}
        for tag, name in [("", "main"), ("_fu", "same follow-up asked of both groups")]:
            x = st.filter((pl.col("disease") == d) & ((pl.col("setting") == name) | pl.col("setting").str.starts_with(name + ", k-means")))
            twice = lambda c: float(min(1.0, 2 * x[c].cast(pl.Float64).fill_null(1.0).median()))  # noqa: E731
            row |= {f"starts{tag}": x.height, f"patients{tag}": x["patients_train"][0], f"tau{tag}": x["tau"].median(),
                    f"p_tau{tag}": twice("p_tau_chi2"), f"p_held_out{tag}": twice("p_held_out"),
                    f"slope{tag}": x["slope"].cast(pl.Float64).median()}
            row[f"p_both{tag}"] = max(row[f"p_tau{tag}"], row[f"p_held_out{tag}"])
        rows.append(row)
    for tag in ["", "_fu"]:
        p = np.array([r_[f"p_both{tag}"] for r_ in rows])
        o, h = np.argsort(p), np.empty(len(p))
        h[o] = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
        for r_, v in zip(rows, h):
            r_[f"p_holm{tag}"] = float(v)
    return pl.DataFrame(rows).with_columns(differs=(pl.col("p_holm") < 0.05) & (pl.col("p_holm_fu") < 0.05))


def small(n):
    return int(n) if n >= 10 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", default="JEPA_D2_hist_z_tg_label")
    ap.add_argument("--map", default="c")
    ap.add_argument("--diseases", nargs="*", default=None)
    ap.add_argument("--horizon", type=int, default=365)
    ap.add_argument("--outcome-horizon", type=int, default=365,
                    help="X-free / converter over (T, T + this]; other than --horizon: read from labels_long.parquet, with "
                         "a risk model fitted on that outcome. The high-risk patients stay those of r at --horizon.")
    ap.add_argument("--same-follow-up", action="store_true",
                    help="keep only the high-risk patients seen again after T + outcome horizon, converters included, in every "
                         "table (regions and features too); outputs get the suffix _fu")
    ap.add_argument("--extra-risk", nargs="*", default=[], choices=list(EXTRA_RISK),
                    help="extra risk factors for the risk model (suffix _x and the groups)")
    ap.add_argument("--extra-cols", nargs="*", default=[], metavar="PREFIX",
                    help="also the columns of cache/extra_alcohol.parquet with these prefixes (sev_, blab_), written by "
                         "alcohol_region.py --build")
    ap.add_argument("--drop-notes", action="store_true",
                    help="drop the points whose notes already list the disease at or before T (cache/mentions.parquet, "
                         "written by af_before_landmark.py --extract); suffix _notes")
    ap.add_argument("--q", type=float, default=0.05)
    ap.add_argument("--k", type=int, default=50, help="number of regions of the main analysis")
    ap.add_argument("--n-sim", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    from bert_data import load_yaml
    from build_labels import load_sources, read_raw
    from score import patient_weights
    from verify_map import prevalence_of
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    od = res_dir / "pooling"
    (od / "cache").mkdir(parents=True, exist_ok=True)
    diseases = args.diseases or list(rcfg["diseases"])
    t0 = time.time()

    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    assert (pts["point_id"].to_numpy() == np.arange(pts.height)).all(), "point_id must be the row index"
    split, patient, T = pts["split"].to_numpy(), pts["subject_id"].to_numpy(), pts["T_day"].to_numpy()
    labels = pl.read_parquet(res_dir / "labels.parquet").filter((pl.col("horizon") == args.horizon) & (pl.col("gap") == 0))
    scores = (pl.read_parquet(res_dir / "scores" / args.embedding / f"{args.map}_ctr" / "scores.parquet")
                .filter(pl.col("horizon") == args.horizon))
    own = args.outcome_horizon == args.horizon
    out_lab = labels if own else pl.read_parquet(res_dir / "labels_long.parquet").filter(pl.col("horizon") == args.outcome_horizon)

    # outcome, score and high-risk points of every disease of the config (the cache then serves all of them)
    Y, R, S, TOP = {}, {}, {}, {}
    for d in rcfg["diseases"]:
        lab_ = labels.filter(pl.col("disease") == d).sort("point_id")
        S[d] = lab_["status"].to_numpy()
        Y[d] = np.where(S[d] == "positive", 0.0, np.where(np.isin(S[d], XFREE), 1.0, np.nan))      # 1 = X-free
        sc = scores.filter(pl.col("disease") == d)
        r = np.full(pts.height, np.nan)
        r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
        R[d] = np.where(np.isnan(r), prevalence_of(lab_, pts), r)
        TOP[d] = {q: top_points(R[d], Y[d], split, patient, q) for q in (args.q, 0.10)}      # chosen at --horizon
        if not own:
            S[d] = out_lab.filter(pl.col("disease") == d).sort("point_id")["status"].to_numpy()
            Y[d] = np.where(S[d] == "positive", 0.0, np.where(np.isin(S[d], XFREE), 1.0, np.nan))

    fr, ff, ft = od / "cache" / "risk.parquet", od / "cache" / "features.parquet", od / "cache" / "titles.parquet"
    if not (fr.exists() and ff.exists() and ft.exists()):
        src = load_sources(out, rcfg, list(rcfg["diseases"]))
        risk_table(pts, labels, src, list(rcfg["diseases"])).write_parquet(fr)
        print(f"risk table ({time.time() - t0:.0f}s)", flush=True)
        ids = pl.Series(np.unique(np.concatenate([TOP[d][args.q] for d in TOP]))).implode()
        high_risk_features(res_dir, out, src, pts, ids).write_parquet(ff)
        read_raw(Path(rcfg["raw"]["hosp"]) / "d_icd_diagnoses.csv.gz", ["icd_code", "icd_version", "long_title"]).collect().write_parquet(ft)
        print(f"features ({time.time() - t0:.0f}s)", flush=True)
    risk, feats = pl.read_parquet(fr).sort("point_id"), pl.read_parquet(ff)
    titles = {}
    for c, v, t in (pl.read_parquet(ft).with_columns(n=pl.col("icd_code").str.len_chars()).sort("n")
                      .select("icd_code", "icd_version", "long_title").iter_rows()):
        titles.setdefault(f"ICD{v} {c.strip()[:3]}", t)
    last_visit = risk["last_visit"].to_numpy()
    X_all = risk.drop("point_id", "subject_id", "T", "last_visit").cast(pl.Float32)
    if args.extra_risk:
        fx = od / "cache" / "extra_risk.parquet"      # every group at once; a run takes only the columns it asks for
        if not fx.exists():
            src = load_sources(out, rcfg, ["t2d"])     # t2d: the only disease whose sources hold every drug name
            extra_risk_table(pts, src, list(EXTRA_RISK)).write_parquet(fx)
        cols = [f"x_{c}" for g in args.extra_risk for c in EXTRA_RISK[g]]
        extra = pl.read_parquet(fx).sort("point_id").select(cols)
        print("extra risk factors, share of points: " + ", ".join(f"{c} {extra[c].mean():.1%}" for c in cols), flush=True)
        X_all = pl.concat([X_all, extra.cast(pl.Float32)], how="horizontal")
    if args.extra_cols:
        extra = pl.read_parquet(od / "cache" / "extra_alcohol.parquet").sort("point_id")
        extra = extra.select([c for c in extra.columns if c.startswith(tuple(args.extra_cols))])
        print(f"extra columns: {extra.width}", flush=True)
        X_all = pl.concat([X_all, extra.cast(pl.Float32)], how="horizontal")
    if args.drop_notes:
        men = pl.read_parquet(od / "cache" / "mentions.parquet", columns=["subject_id", "day", "disease", "tag"])
        for d in diseases:                            # the high-risk list stays the same, only smaller
            assert (men["disease"] == d).any(), f"{d}: no mention in cache/mentions.parquet"
            hit = in_notes_before(pts, men, d) & ~np.isnan(Y[d])
            print(f"{d}: {hit.sum():,} of {(~np.isnan(Y[d])).sum():,} evaluated points dropped (disease in the notes at or before T)", flush=True)
            Y[d][hit] = np.nan
    demo_cols = ["age_years", "female"]
    vec = np.load(res_dir / "embeddings" / args.embedding / f"{args.map}.npy", mmap_mode="r")
    ref = np.nonzero(split == "train")[0]
    mu = np.zeros(vec.shape[1])
    for i in range(0, len(ref), 20000):                # centring on the train points, as score.py --center
        mu += vec[ref[i:i + 20000]].astype(np.float64).sum(0)
    mu /= len(ref)
    if args.same_follow_up:
        seen = last_visit >= T + args.outcome_horizon
        TOP = {d: {q: v[seen[v]] for q, v in TOP[d].items()} for d in TOP}
    print(f"ready ({time.time() - t0:.0f}s)", flush=True)

    variant = (("" if own else f"_h{args.outcome_horizon}") + ("_fu" if args.same_follow_up else "")
               + ("_x-" + "-".join(args.extra_risk) if args.extra_risk else "")
               + ("_c-" + "-".join(c.strip("_") for c in args.extra_cols) if args.extra_cols else "") + ("_notes" if args.drop_notes else ""))
    set_rows, reg_rows, rf_rows, feat_rows, cal_rows = [], [], [], [], []
    for d in diseases:
        rng = np.random.default_rng(args.seed)
        ev = np.nonzero(~np.isnan(Y[d]))[0]
        w = np.zeros(pts.height)
        for sp in ["train", "val", "test"]:
            m = ev[split[ev] == sp]
            w[m] = patient_weights(patient[m])
        P = {}
        for name, cols in [("full", X_all.columns), ("demo", demo_cols)]:
            p = np.full(pts.height, np.nan)
            p[ev] = expected_xfree(X_all.select(cols).to_numpy()[ev], Y[d][ev].astype(int), w[ev], split[ev] == "train",
                                   patient[ev], args.seed)
            P[name] = p
        for sp in ["train", "val", "test"]:
            m = ev[split[ev] == sp]
            au = {n: roc_auc_score(Y[d][m], P[n][m], sample_weight=w[m]) for n in P}
            top = TOP[d][args.q]
            top = top[(split[top] == sp) & ~np.isnan(Y[d][top])]
            cal_rows.append({"disease": d, "split": sp, "patients_all": len(np.unique(patient[m])), "auroc_full": au["full"],
                             "auroc_demo": au["demo"], "auroc_r": roc_auc_score(Y[d][m], -R[d][m], sample_weight=w[m]),
                             "high_risk": len(top), "high_risk_xfree": float(Y[d][top].mean()),
                             "high_risk_expected": float(P["full"][top].mean()),
                             "auroc_full_in_high_risk": roc_auc_score(Y[d][top], P["full"][top]),
                             "auroc_r_in_high_risk": roc_auc_score(Y[d][top], -R[d][top])})
        V = {q: unit(vec[TOP[d][q]].astype(np.float32) - mu.astype(np.float32)) for q in TOP[d]}

        def run(name, q=args.q, k=args.k, seed=args.seed, risk_model="full", keep=None, shuffle=False, n_sim=0):
            """One setting: regions, partial pooling on train, held-out check. keep: rows of the high-risk list used."""
            rows, v = TOP[d][q], V[q]
            z = Y[d][rows]
            ok = ~np.isnan(z) if keep is None else ~np.isnan(z) & keep[rows]
            rows, v, z = rows[ok], v[ok], z[ok].astype(int)
            tr = split[rows] == "train"
            g, centres = regions(v, tr, k, seed)
            if shuffle:                                 # null control: same region sizes, patients at random
                g[tr], g[~tr] = rng.permutation(g[tr]), rng.permutation(g[~tr])
            if risk_model == "none":
                x = np.zeros(len(rows))
            elif risk_model == "full+r":                # does the region say more than the risk model and r together?
                XX = np.column_stack([np.ones(len(rows)), logit(P["full"][rows]), logit(np.clip(R[d][rows], .005, .995))])
                x = XX @ fit_fixed(z[tr], XX[tr])[0]
            else:
                x = logit(P[risk_model][rows])
            fit = fit_pooling(z[tr], x[tr], g[tr], k)
            T_ = {"z": z[tr], "x": x[tr], "region": g[tr]}
            H_ = {"z": z[~tr], "x": x[~tr], "region": g[~tr]}
            res, raw = held_out(fit, T_, H_, k, rng)
            row = {"disease": d, "setting": name, "q": q, "regions": k, "risk_model": risk_model, "patients_train": int(tr.sum()),
                   "patients_held_out": int((~tr).sum()), "xfree_train": float(z[tr].mean()), "xfree_held_out": float(z[~tr].mean()),
                   "a": fit["a"], "b": fit["b"], "tau": fit["tau"], "tau_lo": fit["tau_lo"], "tau_hi": fit["tau_hi"], "lr": fit["lr"],
                   "p_tau_chi2": float(0.5 * 2 * norm.sf(np.sqrt(fit["lr"]))) if fit["lr"] > 0 else 1.0,
                   "p_tau_sim": lr_pvalue(fit, z[tr], x[tr], g[tr], k, n_sim, rng) if n_sim else None,
                   "regions_above": int((fit["lo"] > 0).sum()), "regions_below": int((fit["hi"] < 0).sum()), **res}
            set_rows.append(row)
            print(f"  {d} | {name}: n {row['patients_train']}/{row['patients_held_out']} tau {fit['tau']:.3f} p {row['p_tau_chi2']:.2g} "
                  f"slope {row.get('slope', np.nan):.2f} p_ho {row.get('p_held_out', np.nan):.2g} "
                  f"loss {row['logloss_none']:.4f}/{row['logloss_raw']:.4f}/{row['logloss_pooled']:.4f} ({time.time() - t0:.0f}s)", flush=True)
            return rows, z, x, tr, g, fit, raw, centres

        rows, z, x, tr, g, fit, raw, centres = run("main", n_sim=args.n_sim)
        for s in range(1, 5):
            run(f"main, k-means seed {s}", seed=s)
        for k in (20, 100, 200):
            run(f"{k} regions", k=k)
        run("top 10 % of r", q=0.10)
        run("expected = overall rate only", risk_model="none")
        run("expected = age and sex", risk_model="demo")
        run("expected = risk model and r", risk_model="full+r")
        run("tested patients only", keep=np.isin(S[d], ["positive", "tested_abnormal", "tested_negative"]))
        for s in range(5):                              # converters also seen again after the end of the window
            run("same follow-up asked of both groups" + (f", k-means seed {s}" if s else ""), seed=s,
                keep=last_visit >= T + args.outcome_horizon)
        run("random regions (null control)", shuffle=True)

        # regions of the main setting; members (patient-level) stay in cache/, for af_before_landmark.py
        pl.DataFrame({"point_id": rows, "region": g, "split": split[rows], "z": z, "expected": expit(fit["a"] + fit["b"] * x)}
                     ).write_parquet(od / "cache" / f"members_{d}{variant}.parquet")
        eta = fit["a"] + fit["b"] * x
        shift = fit_fixed(z[~tr], np.ones((int((~tr).sum()), 1)), eta[~tr])[0][0]    # held-out level, as in held_out()
        xy = centres - centres.mean(0)
        xy = xy @ np.linalg.svd(xy, full_matrices=False)[2][:2].T        # centres on their first two components
        F = (feats.filter(pl.col("point_id").is_in(pl.Series(rows).implode())))
        pos_of = {p: i for i, p in enumerate(rows.tolist())}
        names = F["feature"].unique().sort().to_list()
        col_of = {n: j for j, n in enumerate(names)}
        M = np.zeros((len(rows), len(names)), np.int8)
        M[[pos_of[p] for p in F["point_id"].to_list()], [col_of[n] for n in F["feature"].to_list()]] = 1
        status = S[d][rows]
        for j in range(args.k):
            a_, b_ = (g == j) & tr, (g == j) & ~tr
            row = {"disease": d, "region": j, "x": float(xy[j, 0]), "y": float(xy[j, 1]), "u": fit["u"][j], "lo": fit["lo"][j],
                   "hi": fit["hi"][j], "raw": raw[j], "p_resilient": fit["p_pos"][j]}
            for nm, m_ in [("train", a_), ("held_out", b_)]:          # a rate is shown only with >= 10 in both outcomes
                big = min(z[m_].sum(), (1 - z[m_]).sum()) >= 10
                row |= {f"n_{nm}": small(m_.sum()), f"xfree_{nm}": float(z[m_].mean()) if big else None,
                        f"expected_{nm}": float(expit(eta[m_]).mean()) if big else None}
            e_ = expit(eta[b_] + shift)                                # held-out: excess of X-free in the region, z-score
            row["z_held_out"] = float((z[b_] - e_).sum() / np.sqrt((e_ * (1 - e_)).sum())) if b_.sum() >= 10 else None
            m_ = g == j
            row |= {"age": float(risk["age_years"].to_numpy()[rows][m_].mean()), "female": float(risk["female"].to_numpy()[rows][m_].mean()),
                    "untested": float((status[m_] == "untested").mean())
                    if min((status[m_] == "untested").sum(), (status[m_] != "untested").sum()) >= 10 else None} if m_.sum() >= 10 else {}
            reg_rows.append(row)
            sh, rest = M[a_].mean(0), M[tr & ~a_].mean(0)
            cnt = M[a_].sum(0)
            for f_ in np.argsort(-(sh - rest))[:12]:
                if cnt[f_] >= 10:
                    rf_rows.append({"disease": d, "region": j, "feature": names[f_], "title": titles.get(names[f_], ""),
                                    "share_region": float(sh[f_]), "share_rest": float(rest[f_])})

        # features: resilient against converters among the high-risk patients
        n_f = M[tr].sum(0)
        use = np.nonzero((n_f >= 40) & (n_f <= tr.sum() - 40) & (M[~tr].sum(0) >= 20))[0]
        beta, se = feature_effects(M[tr][:, use], z[tr], x[tr])
        m0, s0, wt, post, psd = pool_normal(beta, se)
        beta2, se2 = feature_effects(M[~tr][:, use], z[~tr], x[~tr])
        sign = np.where(post > 0, 1, -1)
        picked = np.abs(post) > 1.96 * psd
        p2 = norm.sf(sign * beta2 / se2)
        q2 = np.full(len(use), np.nan)
        if picked.any():
            q2[picked] = bh(p2[picked])
        for i, f_ in enumerate(use):
            a_, b_ = tr & (z == 1), tr & (z == 0)
            ok_ = min(M[a_, f_].sum(), M[b_, f_].sum(), (1 - M[a_, f_]).sum(), (1 - M[b_, f_]).sum()) >= 10
            feat_rows.append({"disease": d, "feature": names[f_], "title": titles.get(names[f_], ""), "patients_train": int(n_f[f_]),
                              "share_xfree": float(M[a_, f_].mean()) if ok_ else None, "share_converters": float(M[b_, f_].mean()) if ok_ else None,
                              "or_raw": float(np.exp(beta[i])), "weight": float(wt[i]), "or_pooled": float(np.exp(post[i])),
                              "lo": float(np.exp(post[i] - 1.96 * psd[i])), "hi": float(np.exp(post[i] + 1.96 * psd[i])),
                              "picked": bool(picked[i]), "or_held_out": float(np.exp(beta2[i])),
                              "ho_lo": float(np.exp(beta2[i] - 1.96 * se2[i])), "ho_hi": float(np.exp(beta2[i] + 1.96 * se2[i])),
                              "p_held_out": float(p2[i]), "q_held_out": None if np.isnan(q2[i]) else float(q2[i]),
                              "prior_mean": float(np.exp(m0)), "prior_sd": float(s0)})
        print(f"  {d} | features: {len(use)} tested, spread s {s0:.3f}, {picked.sum()} picked, "
              f"{int(np.nansum(q2 < 0.05))} confirmed held-out (q < 0.05), same direction {np.mean((beta2 * sign > 0)[picked]) if picked.any() else np.nan:.0%}", flush=True)
        tag = ("" if len(diseases) > 1 else f"_{d}") + variant
        for nm, rows_ in [("settings", set_rows), ("regions", reg_rows), ("region_features", rf_rows), ("features", feat_rows), ("calibration", cal_rows)]:
            pl.DataFrame(rows_, infer_schema_length=None).write_csv(od / f"{nm}{tag}.csv")
    summary = summarise(pl.DataFrame(set_rows, infer_schema_length=None))
    summary.write_csv(od / f"summary{tag}.csv")
    with pl.Config(tbl_rows=30, tbl_cols=20, tbl_width_chars=220):
        print(summary)
    print(f"written {od} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
