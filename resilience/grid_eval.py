"""Gap x window experiment: does JEPA's predictor keep its edge when the prediction window moves away from T?

For each window (T + gap, T + gap + H] and disease:
  labels      build_labels' rules (label_points with gap and H); X up to T + gap = not at risk -> grid/labels.parquet
  maps        static maps (JEPA c, BERT c, bag, demographics, random: cached neighbours of score.py) and the
              window's own JEPA prediction yhat(delta = gap, L = H) from embed_points.py --predictions (centred,
              neighbours searched here once and cached in scores/<emb>/yhat_g<g>_h<H>_ctr/neighbours.npy)
  r           neighbours' statuses in the same window (as score.py)
  metrics     AUROC and PPV top 5 % (patient-weighted, unscored points get pi), 95 % patient-bootstrap intervals
  paired      yhat minus each map, same resamples (patients drawn once per split, shared by all windows and
              diseases, so differences of slopes are paired too)
  slopes      per H, AUROC against gap (years), least squares, for each disease and for the chronic and acute pools
              (mean AUROC over the pool's diseases); paired difference of slopes yhat - BERT c and yhat - JEPA c
  resilient   X-free points in the top 5 % of r: patients, and conversion in the next year after the window
              (T + gap + H, T + gap + H + 365] against the other X-free points (rate ratio)
Outputs in <out>/resilience/grid/: labels.parquet, late.parquet, metrics.csv, paired.csv, slopes.csv, resilient.csv.
The main labels, scores and metrics are not touched.

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python grid_eval.py --windows 0:365 90:365 180:365 365:365
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import disease_events, label_points, load_sources  # noqa: E402
from score import COUNTABLE, Ranked, center, neighbour_score, neighbours, patient_weights  # noqa: E402

CHRONIC = ["ckd", "hf", "liver", "t2d", "af"]
ACUTE = ["mi", "sepsis", "aki", "delirium", "vte", "pancreatitis"]
STATIC = {"JEPA c": "JEPA_D2_hist_z_tg_label/c_ctr", "BERT c": "BERT_D2/c_ctr", "bag": "bag/bag_ctr",
          "demographics": "demo/demo_ctr", "random": "random/random_ctr"}
YHAT_EMB = "JEPA_D2_hist_z_tg_label_grid"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--windows", nargs="+", required=True, help="gap:H in days")
    ap.add_argument("--diseases", nargs="*", default=None)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--labels-only", action="store_true", help="build and cache the labels, then stop")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    od = res_dir / "grid"
    od.mkdir(exist_ok=True)
    windows = [tuple(int(v) for v in w.split(":")) for w in args.windows]
    diseases = args.diseases or list(rcfg["diseases"])
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    split, patient = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    t0 = time.time()

    # 1. labels of every window, and of the year after it (late conversion); one cached file per window
    lf = lambda g, h, kind: od / f"{kind}_g{g}_h{h}.parquet"  # noqa: E731
    need = [w for w in windows if not (lf(*w, "labels").exists() and lf(*w, "late").exists())]
    if need:
        src = load_sources(out, rcfg, diseases)
        evs = {key: disease_events(src, key, rcfg["diseases"][key], rcfg["thresholds"]) for key in diseases}
        for g, h in need:
            new, late = [], []
            for key in diseases:
                new.append(label_points(pts, evs[key], src["death_day"], src["last_visit"], h, g).select("point_id", "status", "y")
                           .with_columns(pl.col("status").cast(pl.Categorical), disease=pl.lit(key)))
                late.append(label_points(pts, evs[key], src["death_day"], src["last_visit"], 365, g + h).select("point_id", "status")
                            .with_columns(pl.col("status").cast(pl.Categorical), disease=pl.lit(key)))
            pl.concat(new).write_parquet(lf(g, h, "labels"))
            pl.concat(late).write_parquet(lf(g, h, "late"))
            print(f"labels g{g} h{h} ({time.time() - t0:.0f}s)", flush=True)
    if args.labels_only:
        for g, h in windows:
            x = pl.read_parquet(lf(g, h, "labels")).join(pts.select("point_id", "subject_id", "split"), on="point_id").filter(pl.col("split") == "val")
            print(g, h, x.group_by("disease").agg(pl.col("subject_id").filter(pl.col("status") == "positive").n_unique().alias("pos"),
                                                  pl.col("subject_id").filter(pl.col("y").is_not_null()).n_unique().alias("eligible"))
                         .sort("disease").rows(), flush=True)
        return

    # 2. neighbours: static maps from score.py, yhat maps searched once per window
    nbs = {name: np.load(res_dir / "scores" / d / "neighbours.npy") for name, d in STATIC.items()}
    for g, h in windows:
        d = res_dir / "scores" / YHAT_EMB / f"yhat_g{g}_h{h}_ctr"
        if not (d / "neighbours.npy").exists():
            x = np.load(res_dir / "embeddings" / YHAT_EMB / f"yhat_g{g}_h{h}.npy")
            x = center(x, pts)
            nb = neighbours(x, pts, "cosine", rcfg["k"], rcfg["search"], torch.device(args.device))
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "neighbours.npy", nb)
            print(f"neighbours yhat g{g} h{h} ({time.time() - t0:.0f}s)", flush=True)

    # 3-5. metrics with shared patient resamples per split
    code = {s: 1 for s in COUNTABLE} | {"positive": 2}
    rng = np.random.default_rng(args.seed)
    mult = {}
    for sp in ["val", "test"]:
        allp = np.unique(patient[split == sp])
        mult[sp] = (allp, np.stack([np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp))
                                    for _ in range(args.n_boot)]).astype(np.float32))
    met, pair, res, boots = [], [], [], {}
    for g, h in windows:
        nb_y = np.load(res_dir / "scores" / YHAT_EMB / f"yhat_g{g}_h{h}_ctr" / "neighbours.npy")
        maps = {"JEPA yhat": nb_y, **nbs}
        labels, late = pl.read_parquet(lf(g, h, "labels")), pl.read_parquet(lf(g, h, "late"))
        for dis in diseases:
            lab = labels.filter(pl.col("disease") == dis).sort("point_id")
            lt = late.filter(pl.col("disease") == dis).sort("point_id")["status"].cast(pl.String).to_numpy()
            status = lab["status"].cast(pl.String).to_numpy()
            y = lab["y"].to_numpy(allow_copy=True).astype(float)
            codes = np.array([code.get(s, 0) for s in status], np.int8)
            ref = ~np.isnan(y) & (split == "train")
            wr = patient_weights(patient[ref])
            pi = float((wr * (y[ref] == 1)).sum() / wr.sum())
            r = {m: neighbour_score(nb, codes, rcfg["n_min"])[0] for m, nb in maps.items()}
            for sp in ["val", "test"]:
                ev = ~np.isnan(y) & (split == sp)
                yy = y[ev].astype(np.int8)
                w = patient_weights(patient[ev])
                allp, M = mult[sp]
                mm = M[:, np.searchsorted(allp, patient[ev])]
                npos = int(len(np.unique(patient[ev][yy == 1])))
                xf = np.isin(status[ev], ["tested_abnormal", "tested_negative", "untested"])
                late_ev = lt[ev]
                late_known = np.isin(late_ev, ["positive", "tested_abnormal", "tested_negative", "untested"])
                late_pos = late_ev == "positive"
                vals = {}
                for m in maps:
                    s = np.where(np.isnan(r[m][ev]), pi, r[m][ev])
                    rk = Ranked(yy, s, args.seed)
                    bs = np.array([(rk.auroc(w * b), rk.ppv(w * b, 0.05)) for b in mm])
                    pt = (rk.auroc(w), rk.ppv(w, 0.05))
                    vals[m] = (pt, bs)
                    boots[(g, h, dis, sp, m)] = (pt[0], bs[:, 0])
                    met.append(dict(gap=g, horizon=h, disease=dis, split=sp, map=m, points=int(ev.sum()), positive_patients=npos, pi=pi,
                                    auroc=pt[0], auroc_lo=float(np.nanpercentile(bs[:, 0], 2.5)), auroc_hi=float(np.nanpercentile(bs[:, 0], 97.5)),
                                    ppv_5=pt[1], ppv_5_lo=float(np.nanpercentile(bs[:, 1], 2.5)), ppv_5_hi=float(np.nanpercentile(bs[:, 1], 97.5))))
                    # resilient: X-free in the top 5 % of r, conversion in the year after the window
                    top = np.zeros(len(yy), bool)
                    top[rk.top(w, 0.05)] = True
                    cand, rest = xf & top & late_known, xf & ~top & late_known
                    rate = lambda k: float((w[k] * late_pos[k]).sum() / w[k].sum()) if w[k].sum() > 0 else np.nan  # noqa: E731
                    rc, rr = rate(cand), rate(rest)
                    res.append(dict(gap=g, horizon=h, disease=dis, split=sp, map=m,
                                    resilient_patients=int(len(np.unique(patient[ev][xf & top]))),
                                    followed_patients=int(len(np.unique(patient[ev][cand]))),
                                    late_rate_resilient=rc, late_rate_rest=rr, rate_ratio=rc / rr if rr and rr > 0 else np.nan))
                for m in maps:
                    if m == "JEPA yhat":
                        continue
                    for j, metric in enumerate(["auroc", "ppv_5"]):
                        d = vals["JEPA yhat"][1][:, j] - vals[m][1][:, j]
                        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
                        pair.append(dict(gap=g, horizon=h, disease=dis, split=sp, metric=metric, other=m,
                                         value_yhat=vals["JEPA yhat"][0][j], value_other=vals[m][0][j],
                                         delta=vals["JEPA yhat"][0][j] - vals[m][0][j], delta_lo=float(np.nanpercentile(d, 2.5)),
                                         delta_hi=float(np.nanpercentile(d, 97.5)), p=max(p, 1 / args.n_boot)))
            print(f"g{g} h{h} {dis} ({time.time() - t0:.0f}s)", flush=True)

    # slopes of AUROC against gap (years), per H, disease and pool; paired differences
    slopes = []
    pools = {d: [d] for d in diseases} | {"chronic": [d for d in CHRONIC if d in diseases], "acute": [d for d in ACUTE if d in diseases]}
    for h in sorted({w[1] for w in windows}):
        gaps = sorted({w[0] for w in windows if w[1] == h})
        if len(gaps) < 2:
            continue
        xg = np.array(gaps) / 365.0
        xc = xg - xg.mean()
        for sp in ["val", "test"]:
            for pool, dl in pools.items():
                if not dl:
                    continue
                sl = {}
                for m in ["JEPA yhat", *STATIC]:
                    pt = np.array([[boots[(g, h, d, sp, m)][0] for d in dl] for g in gaps]).mean(1)
                    bs = np.stack([np.stack([boots[(g, h, d, sp, m)][1] for d in dl]).mean(0) for g in gaps])   # gaps x B
                    sl[m] = ((xc * pt).sum() / (xc ** 2).sum(), (xc[:, None] * bs).sum(0) / (xc ** 2).sum(), pt)
                for m in ["JEPA yhat", *STATIC]:
                    row = dict(horizon=h, split=sp, pool=pool, map=m, gaps=" ".join(map(str, gaps)),
                               auroc_by_gap=" ".join(f"{v:.3f}" for v in sl[m][2]), slope_per_year=sl[m][0],
                               slope_lo=float(np.nanpercentile(sl[m][1], 2.5)), slope_hi=float(np.nanpercentile(sl[m][1], 97.5)))
                    if m != "JEPA yhat":
                        d = sl["JEPA yhat"][1] - sl[m][1]
                        row.update(slope_diff_yhat_minus=sl["JEPA yhat"][0] - sl[m][0], diff_lo=float(np.nanpercentile(d, 2.5)),
                                   diff_hi=float(np.nanpercentile(d, 97.5)), p=max(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())), 1 / args.n_boot))
                    slopes.append(row)
    tag = args.tag
    pl.DataFrame(met).write_csv(od / f"metrics{tag}.csv")
    pl.DataFrame(pair).write_csv(od / f"paired{tag}.csv")
    pl.DataFrame(res).write_csv(od / f"resilient{tag}.csv")
    if slopes:
        pl.DataFrame(slopes).write_csv(od / f"slopes{tag}.csv")
    print(f"written {od} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
