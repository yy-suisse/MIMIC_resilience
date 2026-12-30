"""Step R7: does a higher r mean a higher PPV, and is the top of r the densest interval? (HERO plan, check I2b)

Why: PPV_5 and its lift say that the top 5 % of r holds more positives than average. They do not say that no other
interval of r holds more. This script reads the saved scores (no neighbour search) and checks it.

For each map, disease and horizon, on the evaluated points of a split (same points, weights and rule for points
without a score as score.py):
  1. intervals   the points ranked by r and cut in K = bins intervals of equal patient weight (20 = 5 % each; the
                 last one is the top 5 % of PPV_5). r is a share of neighbours, so many points have the same r: a tie
                 that crosses a cut is shared between the two intervals, each part with the positive rate of the
                 whole tie. This is the average over all random orders of the tie, so no order is invented.
  2. PPV_k       weighted share of positives in interval k (k = 1 lowest r, k = K highest r)
  3. rho         Spearman correlation between the intervals' mean r and their PPV (equal values share their average
                 rank): 1 = PPV always rises with r, 0 = no monotonic link, < 0 = PPV falls
  4. delta_top   PPV_K - max PPV_k over the other intervals: > 0 = the top is the densest interval
Intervals: n_boot resamples of patients; the cuts are made again in each one.
  delta_top_lo   the smallest, over the other intervals k, of the 2.5 % bound of PPV_K - PPV_k. All K - 1 differences
                 must be above 0, so no correction for multiple tests is needed. (The bootstrap of the maximum itself
                 would be biased: the maximum of noisy values is too high.)
  verdict        top_is_densest   delta_top_lo > 0
                 other_is_denser  some interval has a higher PPV than the top, with 97.5 % bounds that hold for all
                                  K - 1 intervals together
                 not_separated    neither: the data cannot say (often few positives)
Read delta_top first. rho alone misses the case where only the top two intervals are swapped (rho = 0.998 for K = 20).
The verdict is per disease and horizon, without correction over diseases.

Outputs in <out>/resilience/ppv_order/<embedding>/<map>/ (aggregates only):
  summary_<split>.csv     one row per disease and horizon: rho, delta_top, densest interval, verdict
  intervals_<split>.csv   one row per interval: range and mean of r, PPV and its 95 % interval, share of all positives
  <disease>_h<H>_<split>.png   PPV per interval (needs matplotlib; skipped without it)
and <out>/resilience/ppv_order/ppv_order_all.csv, all maps together (--collect, also run at the end of every call).

Usage (PowerShell), after score.py:
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  python ppv_order.py --embedding JEPA_D3_hist_z --map c_ctr
  python ppv_order.py --embedding JEPA_D3_hist_z bag demo random      # every scored map
  python ppv_order.py --embedding JEPA_D3_hist_z --map c_ctr --split test     # once, at the end
  python ppv_order.py --collect                                       # only rebuild ppv_order_all.csv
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
from score import patient_weights  # noqa: E402

DECIMALS = 9       # differences below this are rounding errors of the sums, not differences in r or PPV


# ---- 1. intervals of r ---------------------------------------------------------------------------------
class Intervals:
    """The evaluated points grouped by equal r, sorted once; PPV per interval for any weights (bootstrap)."""

    def __init__(self, y, s, bins):
        self.bins = bins
        self.values, self.group = np.unique(s, return_inverse=True)      # ascending r, one group per value
        self.pos = (y == 1).astype(float)

    def _per_interval(self, w, x):
        """Weighted mean of x in every interval; a tie group cut by an edge gives each side its own mean."""
        n = len(self.values)
        cw = np.concatenate([[0.0], np.cumsum(np.bincount(self.group, w, n))])
        cx = np.concatenate([[0.0], np.cumsum(np.bincount(self.group, w * x, n))])
        at = np.interp(np.linspace(0, 1, self.bins + 1) * cw[-1], cw, cx)
        return np.round(np.diff(at) / (cw[-1] / self.bins), DECIMALS)

    def ppv(self, w):
        return self._per_interval(w, self.pos)

    def mean_r(self, w):
        return self._per_interval(w, self.values[self.group])

    def limits(self, w):
        """Lowest and highest r in every interval."""
        cw = np.cumsum(np.bincount(self.group, w, len(self.values)))
        edges = np.linspace(0, 1, self.bins + 1) * cw[-1]
        eps = 1e-9 * cw[-1]
        last = len(self.values) - 1
        lo = np.minimum(np.searchsorted(cw, edges[:-1] + eps, side="right"), last)
        hi = np.minimum(np.searchsorted(cw, edges[1:] - eps, side="left"), last)
        return self.values[lo], self.values[hi]


# ---- 2. coefficients ---------------------------------------------------------------------------------
def average_rank(x):
    """Ranks 1..n, equal values get their average rank."""
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    end = np.cumsum(counts)
    return (end - (counts - 1) / 2)[inv]


def spearman(a, b):
    """Pearson correlation of the average ranks (the 1 - 6 sum d^2 formula is wrong with ties)."""
    ra, rb = average_rank(a), average_rank(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else np.nan


def top_test(ppv, boots):
    """delta_top, its lower bound and the verdict. ppv: (K,), boots: (n_boot, K)."""
    d = np.round(ppv[-1] - ppv[:-1], DECIMALS)                     # top minus every other interval
    db = np.round(boots[:, -1:] - boots[:, :-1], DECIMALS)
    lo = float(np.percentile(db, 2.5, axis=0).min())
    # upper bounds valid for all intervals together: largest standardised error of each resample
    se = db.std(axis=0)
    ok = se > 0
    denser = False
    if ok.any():
        c = np.percentile(((d - db)[:, ok] / se[ok]).max(axis=1), 97.5)
        denser = bool((d[ok] + c * se[ok] < 0).any())
    verdict = "top_is_densest" if lo > 0 else "other_is_denser" if denser else "not_separated"
    return float(d.min()), lo, verdict


def ppv_order(y, s, w, patient, bins, n_boot, seed):
    """Summary (dict) and interval table (dict of arrays) of one disease and horizon."""
    iv = Intervals(y, s, bins)
    ppv, mean_r = iv.ppv(w), iv.mean_r(w)
    r_min, r_max = iv.limits(w)
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(patient, return_inverse=True)
    boots, rhos = [], []
    for _ in range(n_boot):                                        # a patient drawn m times: weights x m
        wb = w * np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
        if (wb * iv.pos).sum() == 0:
            continue
        boots.append(iv.ppv(wb))
        rhos.append(spearman(iv.mean_r(wb), boots[-1]))
    boots = np.array(boots)
    delta, delta_lo, verdict = top_test(ppv, boots)
    rho_lo, rho_hi = np.nanpercentile(rhos, [2.5, 97.5])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    best = bins - int(np.argmax(ppv[::-1]))                        # equal PPV: the interval with the higher r
    summary = {"rho": spearman(mean_r, ppv), "rho_lo": float(rho_lo), "rho_hi": float(rho_hi),
               "ppv_top": float(ppv[-1]), "ppv_best_other": float(ppv[:-1].max()),
               "delta_top": delta, "delta_top_lo": delta_lo, "densest_interval": best, "verdict": verdict}
    table = {"interval": np.arange(1, bins + 1), "r_min": r_min, "r_max": r_max, "r_mean": mean_r, "ppv": ppv,
             "ppv_lo": lo, "ppv_hi": hi, "share_of_positives": ppv / ppv.sum()}
    return summary, table


# ---- 3. plot -----------------------------------------------------------------------------------------
def plot(table, summary, prevalence, title, path):
    """PPV per interval of r, 95 % intervals, top interval highlighted. False without matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    k, ppv = table["interval"], table["ppv"]
    n = len(k)
    ink, muted, grid, top, other = "#1f1f1e", "#6b6a66", "#e6e5e0", "#2a78d6", "#a9a8a2"
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor="white")
    err = np.clip([ppv - table["ppv_lo"], table["ppv_hi"] - ppv], 0, None)
    ax.bar(k, ppv, width=0.8, color=[other] * (n - 1) + [top], zorder=2)
    ax.errorbar(k, ppv, yerr=err, fmt="none", ecolor=ink, elinewidth=1, capsize=2, zorder=3)
    ax.axhline(prevalence, color=muted, lw=1, ls="--", zorder=1)
    ax.annotate(f"prevalence {prevalence:.3f}", (0.4, prevalence), xytext=(0, 4), textcoords="offset points",
                color=muted, fontsize=9)
    ax.set_xlabel(f"interval of r (1 = lowest r, {n} = top {100 / n:g} %)", color=ink)
    ax.set_ylabel("PPV (95 % interval)", color=ink)
    ax.set_xticks([1] + list(range(5, n + 1, 5)) if n >= 10 else k)
    ax.set_xlim(0.3, n + 0.7)
    ax.set_ylim(0, None)
    ax.grid(axis="y", color=grid, lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(muted)
    ax.tick_params(colors=muted)
    ax.set_title(f"{title}\nrho = {summary['rho']:.2f}   delta_top = {summary['delta_top']:+.3f} "
                 f"(lower bound {summary['delta_top_lo']:+.3f})   {summary['verdict'].replace('_', ' ')}",
                 loc="left", fontsize=10, color=ink)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return True


# ---- 4. one map, every disease ----------------------------------------------------------------------------
def check_map(folder, pts, labels, split, bins, n_boot, seed, out, name):
    """Every (disease, horizon) of the scores saved in folder. pi comes from the map's own metrics.csv."""
    scores = pl.read_parquet(folder / "scores.parquet")
    metrics = pl.read_csv(folder / "metrics.csv").filter(pl.col("split") == split)
    data = (scores.join(labels.select("point_id", "disease", "horizon", "y"),
                        on=["point_id", "disease", "horizon"], how="inner")
            .join(pts.filter(pl.col("split") == split).select("point_id", "subject_id"), on="point_id", how="inner")
            .with_columns(pl.col("y").cast(pl.Float64).fill_nan(None)).filter(pl.col("y").is_not_null())
            .sort("point_id"))
    rows, tables, plotted = [], [], True
    ppv_col = f"ppv_{int(100 / bins)}" if 100 % bins == 0 else None
    for m in metrics.iter_rows(named=True):                        # no row in metrics.csv = no positive to evaluate
        d = data.filter((pl.col("disease") == m["disease"]) & (pl.col("horizon") == m["horizon"]))
        if d.height != m["points"]:
            raise SystemExit(f"{folder}: {m['disease']} H={m['horizon']} has {d.height} evaluated points but "
                             f"metrics.csv has {m['points']}: labels or points changed, run score.py again")
        t0 = time.time()
        y, patient, prev = d["y"].to_numpy(), d["subject_id"].to_numpy(), m["prevalence"]
        s = d["r"].cast(pl.Float64).fill_nan(None).fill_null(prev).to_numpy()   # no score: pi, as in score.gate
        w = patient_weights(patient)
        summary, table = ppv_order(y, s, w, patient, bins, n_boot, seed)
        key = {"disease": m["disease"], "horizon": m["horizon"], "gap": m["gap"], "split": split}
        rows.append({**key, "points": d.height, "patients": int(len(np.unique(patient))),
                     "positive_patients": int(len(np.unique(patient[y == 1]))), "prevalence": prev, "bins": bins,
                     **summary, "lift_top": summary["ppv_top"] / prev if prev > 0 else np.nan,
                     "score_ppv_top": m.get(ppv_col) if ppv_col else None})   # score.py: same up to random ties
        tables.append(pl.DataFrame({**{a: [b] * bins for a, b in key.items()}, **table}))
        plotted &= plot(table, summary, prev, f"{name}: {m['disease']}, H = {m['horizon']} days, {split}",
                        out / f"{m['disease']}_h{m['horizon']}_{split}.png")
        print(f"  {m['disease']} H={m['horizon']}: rho {summary['rho']:.2f}, delta_top {summary['delta_top']:+.3f} "
              f"(lower bound {summary['delta_top_lo']:+.3f}), densest interval {summary['densest_interval']} of "
              f"{bins}: {summary['verdict']}  ({time.time() - t0:.0f}s)", flush=True)
    if not plotted:
        print("  no plots: matplotlib is not installed (pip install matplotlib)")
    return (pl.DataFrame(rows), pl.concat(tables)) if rows else (None, None)


def collect(out_dir):
    files = sorted(out_dir.glob("*/*/summary_*.csv"))
    if not files:
        return None
    allm = pl.concat([pl.read_csv(f).with_columns(embedding=pl.lit(f.parent.parent.name), map=pl.lit(f.parent.name))
                      for f in files], how="diagonal_relaxed")
    first = ["embedding", "map", "disease", "horizon", "split"]
    allm = allm.select(first + [c for c in allm.columns if c not in first]).sort(first)
    allm.write_csv(out_dir / "ppv_order_all.csv")
    return allm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", nargs="*", default=[], help="folder names in <out>/resilience/scores")
    ap.add_argument("--map", nargs="*", default=None,
                    help="only these score folders, e.g. c or c_ctr (default: every scored map of the embedding)")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--collect", action="store_true", help="only rebuild ppv_order_all.csv")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    pcfg = rcfg["ppv_order"]
    res_dir = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    out_dir = res_dir / "ppv_order"

    if not args.collect:
        pts = pl.read_parquet(res_dir / "points.parquet")
        labels = pl.read_parquet(res_dir / "labels.parquet")
        for emb in args.embedding:
            folders = [f.parent for f in sorted((res_dir / "scores" / emb).glob("*/scores.parquet"))
                       if not args.map or f.parent.name in args.map]
            if not folders:
                raise SystemExit(f"no scores for {emb} {args.map or ''} in {res_dir / 'scores'}: run score.py first")
            for folder in folders:
                print(f"{emb} / {folder.name}, {args.split}", flush=True)
                out = out_dir / emb / folder.name
                out.mkdir(parents=True, exist_ok=True)
                summary, table = check_map(folder, pts, labels, args.split, pcfg["bins"], pcfg["n_boot"], args.seed,
                                           out, f"{emb} / {folder.name}")
                if summary is None:
                    continue
                summary.write_csv(out / f"summary_{args.split}.csv")
                table.write_csv(out / f"intervals_{args.split}.csv")
    allm = collect(out_dir)
    if allm is not None:
        print(f"written {out_dir / 'ppv_order_all.csv'} ({allm.height} rows)")


if __name__ == "__main__":
    main()
