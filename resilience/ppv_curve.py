"""Step R8: PPV and recall in the top n % of r, for n = 1..20 and any horizon H (HERO plan, check I2c)

Why: the list size n and the horizon H should be chosen per disease, not fixed at 5 % and 365 days.

What depends on H: only the labels. A map that describes the past (c, bag, demo, random, BERT) and its saved
neighbours.npy never see H, so nothing is embedded or searched again. For each H:
  1. status      from times.parquet (build_labels.py): positive if the onset is in (T + g, T + g + H], known negative
                 if the patient is X-free and seen at or after T + g + H, else dead or lost
  2. r           share of positives among the countable neighbours, with the labels of this H only (score.py rule)
  3. curves      top n % of r (patient-weighted, ties shared between both sides of the cut)
A y_hat or query map is made for one window (Z reads H): it is evaluated at its own H only. Another H needs new
y_hat vectors (embed_points.py, setting predictions) and a new neighbour search.

Two PPVs, because patients lost or dead before T + g + H are not known negatives:
  ppv_known    positives / known outcomes, points ranked among known outcomes. The PPV_5 of score.py at n = 5.
               Too high when H is long: a positive counts even if the patient leaves after the onset, a negative
               counts only if the patient is still seen at the end of the window.
  ppv_all      positives / everybody at risk at T, ranked among everybody at risk. This is the list a hospital would
               really make (at T nobody knows who will come back). Too low as a risk: lost patients count as "X never
               seen".
  The gap between the two shows how much the missing follow-up matters; it grows with H (column known_share).
  recall_known, recall_all: share of all positives that are in the top n %, same two populations.

Example: 1,000 people in the top 5 %: 120 get X, 280 are seen X-free at the end, 600 are lost.
ppv_known = 120 / 400 = 0.30, ppv_all = 120 / 1000 = 0.12.   (same people in both here, for simplicity)

Outputs in <out>/resilience/ppv_curve/<embedding>/<map>/ (aggregates only):
  curve_<split>.csv         disease, horizon, n: both PPVs with 95 % intervals (patient bootstrap), lift, recalls
  horizons_<split>.csv      disease, horizon: patients, positive patients, known_share, coverage
  <disease>_<split>.png     PPV against n, one panel per horizon of plot_horizons, recall below
  <disease>_<split>_map.png PPV over n and all horizons
A horizon with fewer than min_positive positive patients is left out.

Usage (PowerShell), after build_labels.py (once, for times.parquet) and score.py:
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  python ppv_curve.py --embedding JEPA_D3_hist_z --map c_ctr
  python ppv_curve.py --embedding JEPA_D3_hist_z --map c_ctr --horizons 90 365 1000     # these only
  python ppv_curve.py --embedding JEPA_D3_hist_z --map c_ctr --split test               # once, at the end
"""
import argparse
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from score import neighbour_score, patient_weights, reference_mask  # noqa: E402

NOT_AT_RISK, NEGATIVE, POSITIVE, UNKNOWN = 0, 1, 2, 3      # UNKNOWN: dead or lost before the end of the window


# ---- 1. labels and r for one horizon ---------------------------------------------------------------------
def outcome(t, horizon):
    """Status code of every point for one horizon. t: dict of day arrays (nan = never) and the gap.
    Same order of rules as build_labels.label_points."""
    start = t["T"] + t["gap"]
    end = start + horizon
    with np.errstate(invalid="ignore"):                          # a comparison with nan is False
        return np.select(
            [(t["onset"] <= start) | (t["excl"] <= end), t["onset"] <= end,
             (t["death_day"] <= end) | ~(t["last_visit"] >= end)],
            [NOT_AT_RISK, POSITIVE, UNKNOWN], NEGATIVE).astype(np.int8)


# ---- 2. curves ---------------------------------------------------------------------------------------
class TopN:
    """Points grouped by equal score, sorted once; PPV and recall in the top n % for any weights."""

    def __init__(self, positive, s, n_grid):
        values, self.group = np.unique(-s, return_inverse=True)  # group 0 = highest score
        self.n_groups, self.share = len(values), np.asarray(n_grid) / 100
        self.pos = positive.astype(float)

    def curve(self, w):
        cw = np.concatenate([[0.0], np.cumsum(np.bincount(self.group, w, self.n_groups))])
        cp = np.concatenate([[0.0], np.cumsum(np.bincount(self.group, w * self.pos, self.n_groups))])
        found = np.interp(self.share * cw[-1], cw, cp)
        return found / (self.share * cw[-1]), found / cp[-1] if cp[-1] > 0 else np.full(len(found), np.nan)


def curves(code, r, pi, patient, n_grid, n_boot, seed):
    """Both PPVs and recalls, with patient-bootstrap 95 % intervals. Only points at risk are used."""
    s = np.where(np.isnan(r), pi, r)                              # no score: pi, as in score.gate
    out = {}
    for name, keep in (("known", (code == NEGATIVE) | (code == POSITIVE)), ("all", code != NOT_AT_RISK)):
        top = TopN(code[keep] == POSITIVE, s[keep], n_grid)
        w = patient_weights(patient[keep])
        uniq, inv = np.unique(patient[keep], return_inverse=True)
        ppv, recall = top.curve(w)
        rng = np.random.default_rng(seed)
        boots = [top.curve(w * np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv])
                 for _ in range(n_boot)]
        out[f"ppv_{name}"], out[f"recall_{name}"] = ppv, recall
        for j, metric in enumerate(("ppv", "recall")):
            lo, hi = np.nanpercentile([b[j] for b in boots], [2.5, 97.5], axis=0)
            out[f"{metric}_{name}_lo"], out[f"{metric}_{name}_hi"] = lo, hi
    return out


def check_disease(t, nb, pts, rows, ref, horizons, cfg, seed):
    """Curves of one disease for every horizon. rows: the evaluated points; ref: mask of the reference points."""
    patient = pts["subject_id"].to_numpy()
    n_grid = np.arange(1, cfg["top_n"] + 1)
    nb_rows = np.asarray(nb[rows])
    curve_rows, info = [], []
    for h in horizons:
        code = outcome(t, h)
        ev = code[rows]
        n_pos = len(np.unique(patient[rows][ev == POSITIVE]))
        if n_pos < cfg["min_positive"]:
            continue
        countable = np.where(code == UNKNOWN, 0, code)           # neighbours: known outcomes only
        r, _ = neighbour_score(nb_rows, countable, cfg["n_min"])
        known_ref = ref & (countable > 0)
        w_ref = patient_weights(patient[known_ref])
        pi = float(w_ref[code[known_ref] == POSITIVE].sum() / w_ref.sum())
        c = curves(ev, r, pi, patient[rows], n_grid, cfg["n_boot"], seed)
        at_risk = ev != NOT_AT_RISK
        w = patient_weights(patient[rows][at_risk])
        info.append({"horizon": h, "patients_at_risk": len(np.unique(patient[rows][at_risk])),
                     "positive_patients": n_pos, "prevalence": pi,
                     "known_share": float(w[ev[at_risk] != UNKNOWN].sum() / w.sum()),
                     "coverage": float(w[~np.isnan(r[at_risk])].sum() / w.sum())})
        curve_rows.append(pl.DataFrame({"horizon": np.full(len(n_grid), h), "n": n_grid, **c,
                                        "lift_known": c["ppv_known"] / pi}))
    return (pl.concat(curve_rows), pl.DataFrame(info)) if info else (None, None)


# ---- 3. plots ----------------------------------------------------------------------------------------
def plot(curve, info, show, title, path):
    """PPV and recall against n for the horizons in show, and PPV over n and all horizons."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap
    except ImportError:
        return False
    ink, muted, grid = "#1f1f1e", "#6b6a66", "#e6e5e0"
    look = {"known": ("#2a78d6", "-", "known outcomes only"), "all": ("#eb6834", "--", "everybody at risk (lost = not seen)")}
    show = [h for h in show if h in info["horizon"].to_list()]
    if show:
        fig, axes = plt.subplots(2, len(show), figsize=(2.7 * len(show) + 0.8, 5.6), sharex=True, sharey="row",
                                 squeeze=False, facecolor="white")
        for j, h in enumerate(show):
            d, i = curve.filter(pl.col("horizon") == h), info.row(by_predicate=pl.col("horizon") == h, named=True)
            for row, metric in enumerate(("ppv", "recall")):
                ax = axes[row, j]
                for k, (color, ls, label) in look.items():
                    ax.fill_between(d["n"], d[f"{metric}_{k}_lo"], d[f"{metric}_{k}_hi"], color=color, alpha=0.15, lw=0)
                    ax.plot(d["n"], d[f"{metric}_{k}"], color=color, ls=ls, lw=2, label=label)
                ax.grid(axis="y", color=grid, lw=0.8)
                ax.set_axisbelow(True)
                ax.spines[["top", "right"]].set_visible(False)
                ax.spines[["left", "bottom"]].set_color(muted)
                ax.tick_params(colors=muted)
                ax.set_xlim(1, d["n"].max())
            axes[0, j].axhline(i["prevalence"], color=muted, lw=1, ls=":", label="prevalence (random list)")
            axes[0, j].set_title(f"H = {h} days\n{i['positive_patients']:,} positive patients\n"
                                 f"outcome known: {i['known_share']:.0%}", fontsize=9, color=ink)
            axes[1, j].set_xlabel("top n % of r", color=ink)
        for row in axes:                                           # the row shares its y axis: set it once, at the end
            row[0].set_ylim(0, 1.05 * max(ln.get_ydata().max() for ax in row for ln in ax.get_lines()
                                          if len(ln.get_ydata()) > 2))
        axes[0, 0].set_ylabel("PPV: share with X", color=ink)
        axes[1, 0].set_ylabel("recall: share of all X found", color=ink)
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=ink)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower left", ncol=3, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        fig.savefig(path, dpi=160)
        plt.close(fig)
    hs = info["horizon"].to_numpy()
    if len(hs) > 1:
        ns = curve["n"].unique().sort().to_numpy()
        z = [curve[f"ppv_{k}"].to_numpy().reshape(len(hs), len(ns)) for k in look]
        cmap = LinearSegmentedColormap.from_list("blue", ["#eef5fd", "#2a78d6", "#0b2a50"])
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True, facecolor="white", layout="constrained")
        for ax, v, (_, _, label) in zip(axes, z, look.values()):
            m = ax.pcolormesh(ns, hs, v, cmap=cmap, vmin=0, vmax=max(a.max() for a in z), shading="nearest")
            ax.set_title(label, fontsize=9, color=ink)
            ax.set_xlabel("top n % of r", color=ink)
            ax.tick_params(colors=muted)
        axes[0].set_ylabel("horizon H (days)", color=ink)
        fig.colorbar(m, ax=axes, label="PPV")
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=ink)
        fig.savefig(path.with_name(path.stem + "_map.png"), dpi=160)
        plt.close(fig)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", nargs="+", required=True, help="folder names in <out>/resilience/scores")
    ap.add_argument("--map", nargs="*", default=None, help="only these score folders, e.g. c_ctr (default: all)")
    ap.add_argument("--diseases", nargs="*", default=None, help="default: every disease of times.parquet")
    ap.add_argument("--horizons", nargs="*", type=int, default=None, help="days; default: the grid of the config")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    cfg = {**rcfg["ppv_curve"], "n_min": rcfg["n_min"]}
    res_dir = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    if not (res_dir / "times.parquet").exists():
        raise SystemExit(f"{res_dir / 'times.parquet'} not found: run build_labels.py again (it now writes it)")
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    times = pl.read_parquet(res_dir / "times.parquet")
    diseases = args.diseases or times["disease"].unique(maintain_order=True).to_list()
    grid = args.horizons or sorted(set(range(cfg["step"], cfg["max"] + 1, cfg["step"])) | set(cfg["plot_horizons"]))
    show = args.horizons or cfg["plot_horizons"]
    rows = np.nonzero((pts["split"] == args.split).to_numpy())[0]

    for emb in args.embedding:
        folders = [f.parent for f in sorted((res_dir / "scores" / emb).glob("*/neighbours.npy"))
                   if not args.map or f.parent.name in args.map]
        if not folders:
            raise SystemExit(f"no neighbours for {emb} {args.map or ''} in {res_dir / 'scores'}: run score.py first")
        for folder in folders:
            own = re.search(r"(?:yhat|query)_g\d+_h(\d+)", folder.name)
            horizons = [int(own.group(1))] if own else grid       # y_hat / query: made for one window
            fold = int(pl.read_csv(folder / "metrics.csv")["reference_fold"][0])
            ref = reference_mask(pts, None if fold < 0 else fold)
            nb = np.load(folder / "neighbours.npy", mmap_mode="r")
            if len(nb) != pts.height:
                raise SystemExit(f"{folder}: {len(nb)} rows but {pts.height} points: run score.py again")
            out = res_dir / "ppv_curve" / emb / folder.name
            out.mkdir(parents=True, exist_ok=True)
            print(f"{emb} / {folder.name}, {args.split}, {len(horizons)} horizons", flush=True)
            all_curves, all_info, plotted = [], [], True
            for disease in diseases:
                t0 = time.time()
                d = times.filter(pl.col("disease") == disease).sort("point_id")
                t = {c: d[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
                     for c in ("T", "gap", "onset", "excl", "death_day", "last_visit")}
                curve, info = check_disease(t, nb, pts, rows, ref, horizons, cfg, args.seed)
                if curve is None:
                    print(f"  {disease}: fewer than {cfg['min_positive']} positive patients at every horizon")
                    continue
                plotted &= plot(curve, info, [int(own.group(1))] if own else show,
                                f"{emb} / {folder.name}: {disease}, {args.split}", out / f"{disease}_{args.split}.png")
                first = pl.lit(disease).alias("disease")
                all_curves.append(curve.select(first, pl.all()))
                all_info.append(info.select(first, pl.all()))
                print(f"  {disease}: {info.height} horizons, outcome known {info['known_share'][0]:.0%} at "
                      f"H = {info['horizon'][0]}, {info['known_share'][-1]:.0%} at H = {info['horizon'][-1]}"
                      f"  ({time.time() - t0:.0f}s)", flush=True)
            if all_curves:
                pl.concat(all_curves).write_csv(out / f"curve_{args.split}.csv")
                pl.concat(all_info).write_csv(out / f"horizons_{args.split}.csv")
                print(f"written {out}")
            if not plotted:
                print("  no plots: matplotlib is not installed (pip install matplotlib)")


if __name__ == "__main__":
    main()
