"""How large must resilience be for partial_pooling.py to see it?  Simulated outcomes, no patient data.

Real region sizes (patients_train of a regions table), simulated patients: logit of the expected X-free chance ~ N(m, sd).
In k random regions of >= 40 patients the risk of the disease is cut by --cut (0.5 = half the cases); the other regions
follow the risk model exactly. Then the same fit and held-out check as partial_pooling.py, one k-means start.
Found = the 95 % interval of a planted region is above 0. Passes = tau p < 0.05 and held-out p < 0.05.

Usage:  python pooling_power.py --regions regions.csv --cut 0.75 --planted 1             # X-free about 94 %, as liver at 3 years
        python pooling_power.py --regions regions.csv --cut 0.5 --planted 5 --mean 0 --sd 0.6    # half of the patients get sick
"""
import argparse

import numpy as np
import polars as pl
from scipy.special import expit
from scipy.stats import norm

from partial_pooling import fit_pooling, held_out


def one(rng, n, h, mean, sd, cut, planted):
    k = len(n)
    g, gh = np.repeat(np.arange(k), n), np.repeat(np.arange(k), h)
    x, xh = rng.normal(mean, sd, len(g)), rng.normal(mean, sd, len(gh))
    good = rng.choice(np.nonzero(n >= 40)[0], planted, replace=False)
    draw = lambda x, g: (rng.random(len(x)) < 1 - np.where(np.isin(g, good), 1 - cut, 1) * expit(-x)).astype(int)  # noqa: E731
    z, zh = draw(x, g), draw(xh, gh)
    fit = fit_pooling(z, x, g, k)
    res, _ = held_out(fit, {"z": z, "x": x, "region": g}, {"z": zh, "x": xh, "region": gh}, k, rng, n_perm=1)
    p = norm.sf(np.sqrt(fit["lr"])) if fit["lr"] > 0 else 1.0
    return z.mean(), (fit["lo"][good] > 0).mean() if planted else np.nan, p < 0.05 and res.get("p_held_out", 1) < 0.05


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions", required=True, help="csv with disease and patients_train (or n_train)")
    ap.add_argument("--disease", default="liver")
    ap.add_argument("--cut", type=float, default=0.75)
    ap.add_argument("--planted", type=int, default=1)
    ap.add_argument("--mean", type=float, default=3.35)
    ap.add_argument("--sd", type=float, default=1.2)
    ap.add_argument("--n-sim", type=int, default=60)
    a = ap.parse_args()
    t = pl.read_csv(a.regions).filter(pl.col("disease") == a.disease)
    n = t["patients_train" if "patients_train" in t.columns else "n_train"].fill_null(10).cast(pl.Int64).to_numpy()
    r = np.array([one(np.random.default_rng(s), n, np.round(0.705 * n).astype(int), a.mean, a.sd, a.cut, a.planted) for s in range(a.n_sim)], float)
    print(f"X-free {r[:, 0].mean():.0%}, {a.cut:.0%} fewer cases in {a.planted} regions: planted region found {r[:, 1].mean():.0%}, both tests pass {r[:, 2].mean():.0%} ({a.n_sim} simulations)")
