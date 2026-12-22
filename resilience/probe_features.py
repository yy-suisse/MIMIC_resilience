"""What do JEPA's context c and its window predictions yhat(delta, L) keep? Linear probes on the embeddings.

Targets, per point (no label of the resilience study is used):
  slow      age, sex, history items (log), chronic diseases already present at T (CKD, HF, liver, T2D, AF; count)
  current   landmark is an admission (vs ED only), length of the landmark episode (days, log), recent-window tokens
            (log), an acute code (sepsis, AKI, MI, pancreatitis, VTE, delirium) in the landmark episode itself
  future    admissions of the patient in (T, T + 365] (count, log)
Maps: JEPA c, BERT c, and JEPA yhat for every window of grid_eval (embeddings/JEPA_D2_hist_z_tg_label_grid).
Probes: ridge (continuous; R^2) or logistic (binary; AUROC), fitted on a train sample, scored on val and test samples,
95 % patient-bootstrap intervals of the score. Output: <out>/resilience/grid/probe/probe_features.csv

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python probe_features.py
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402

CHRONIC = ["ckd", "hf", "liver", "t2d", "af"]
ACUTE = ["sepsis", "aki", "mi", "pancreatitis", "vte", "delirium"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-train", type=int, default=30000)
    ap.add_argument("--n-eval", type=int, default=15000)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    res_dir = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    od = res_dir / "grid" / "probe"
    od.mkdir(parents=True, exist_ok=True)
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    ctx = pl.read_parquet(res_dir / "embeddings" / "JEPA_D2_hist_z_tg_label" / "context.parquet").sort("point_id")
    lab = pl.read_parquet(res_dir / "labels.parquet").filter((pl.col("horizon") == 365) & (pl.col("gap") == 0))
    T = pts["T_day"].to_numpy()

    # acute code in the landmark episode itself (hosp admission or ED stay)
    raw_h, raw_e = Path(rcfg["raw"]["hosp"]), Path(rcfg["raw"]["ed"])
    hdx = (pl.read_csv(raw_h / "diagnoses_icd.csv.gz", columns=["hadm_id", "icd_code", "icd_version"], schema_overrides={"icd_code": pl.String})
             .select((pl.lit("H") + pl.col("hadm_id").cast(pl.String)).alias("episode_id"), "icd_code", "icd_version"))
    edx = (pl.read_csv(raw_e / "diagnosis.csv.gz", columns=["stay_id", "icd_code", "icd_version"], schema_overrides={"icd_code": pl.String})
             .select((pl.lit("E") + pl.col("stay_id").cast(pl.String)).alias("episode_id"), "icd_code", "icd_version"))
    dx = pl.concat([hdx, edx])
    hit = pl.lit(False)
    for d in ACUTE:
        for v, rx in rcfg["diseases"][d]["codes"]:
            hit = hit | ((pl.col("icd_version") == v) & pl.col("icd_code").str.contains(rx))
    acute_eps = set(dx.filter(hit)["episode_id"].unique().to_list())
    acute_now = np.array([e in acute_eps for e in pts["episode_id"].to_list()], float)

    chronic = np.zeros(pts.height)
    for d in CHRONIC:
        chronic += (lab.filter(pl.col("disease") == d).sort("point_id")["status"].to_numpy() == "prevalent")
    # admissions in (T, T + 365]
    adm = pts.filter(pl.col("kind") == "admission").select("subject_id", "start_day")
    uniq = np.unique(pts["subject_id"].to_numpy())
    keys = np.sort(np.searchsorted(uniq, adm["subject_id"].to_numpy()).astype(np.int64) * 1_000_000 + adm["start_day"].to_numpy())
    base = np.searchsorted(uniq, pts["subject_id"].to_numpy()).astype(np.int64) * 1_000_000
    future_adm = np.searchsorted(keys, base + T + 365, "right") - np.searchsorted(keys, base + T, "right")

    targets = {
        ("slow", "age"): pts["age_years"].to_numpy(),
        ("slow", "sex (female)"): (pts["gender"].to_numpy() == "female").astype(float),
        ("slow", "history items (log)"): np.log1p(ctx["history_items"].to_numpy().astype(float)),
        ("slow", "chronic diseases present at T"): chronic,
        ("current", "landmark is an admission"): (pts["kind"].to_numpy() == "admission").astype(float),
        ("current", "landmark episode length (log days)"): np.log1p(np.maximum(T - pts["start_day"].to_numpy(), 0).astype(float)),
        ("current", "recent-window tokens (log)"): np.log1p(ctx["recent_tokens"].to_numpy().astype(float)),
        ("current", "acute code in the landmark episode"): acute_now,
        ("future", "admissions in (T, T+1y] (log)"): np.log1p(future_adm.astype(float)),
    }
    for (_, n), y in targets.items():
        print(f"{n}: mean {np.nanmean(y):.3f}", flush=True)

    rng = np.random.default_rng(args.seed)
    sp, pat = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    tr = np.sort(rng.choice(np.where(sp == "train")[0], args.n_train, replace=False))
    ev = {s: np.sort(rng.choice(np.where(sp == s)[0], args.n_eval, replace=False)) for s in ["val", "test"]}
    boot = {}
    for s, idx in ev.items():
        u, inv = np.unique(pat[idx], return_inverse=True)
        boot[s] = [np.repeat(np.arange(len(idx)), np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[inv]) for _ in range(args.n_boot)]
    emb = res_dir / "embeddings"
    maps = {"JEPA c": emb / "JEPA_D2_hist_z_tg_label" / "c.npy", "BERT c": emb / "BERT_D2" / "c.npy"}
    for f in sorted((emb / "JEPA_D2_hist_z_tg_label_grid").glob("yhat_g*_h*.npy"),
                    key=lambda p: tuple(int(v) for v in re.findall(r"\d+", p.stem))):
        g, h = (int(v) for v in re.findall(r"\d+", f.stem))
        maps[f"JEPA yhat gap {g} H {h}"] = f
    rows = []
    for mn, f in maps.items():
        X = np.load(f, mmap_mode="r")
        Xtr = X[tr].astype(np.float32)
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        Xtr = (Xtr - mu) / sd
        Xev = {s: (X[idx].astype(np.float32) - mu) / sd for s, idx in ev.items()}
        for (kind, tn), y in targets.items():
            binary = set(np.unique(y)) <= {0.0, 1.0}
            m = LogisticRegression(max_iter=400, C=0.1).fit(Xtr, y[tr]) if binary else RidgeCV(alphas=[1, 10, 100, 1000]).fit(Xtr, y[tr])
            for s, idx in ev.items():
                p = m.predict_proba(Xev[s])[:, 1] if binary else m.predict(Xev[s])
                yy = y[idx]
                f_ = roc_auc_score if binary else r2_score
                bs = [f_(yy[b], p[b]) for b in boot[s]]
                rows.append(dict(map=mn, kind=kind, target=tn, metric="AUROC" if binary else "R2", split=s, score=f_(yy, p),
                                 lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5))))
        print(f"{mn} done", flush=True)
    pl.DataFrame(rows).write_csv(od / "probe_features.csv")
    print(f"written {od / 'probe_features.csv'}")


if __name__ == "__main__":
    main()
