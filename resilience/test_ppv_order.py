"""Tests of ppv_order.py on synthetic data (no MIMIC data needed): python test_ppv_order.py"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score  # noqa: E402
from ppv_order import Intervals, ppv_order, spearman  # noqa: E402


def test_ties():
    """A tie across a cut gives both sides the positive rate of the tie = the mean over random orders."""
    rng = np.random.default_rng(0)
    s = rng.integers(0, 6, 400) / 10                      # few values: large ties, as for a rare disease
    y, w = (rng.random(400) < 0.1 + s).astype(float), rng.random(400)
    iv = Intervals(y, s, 20)
    ppv, r = iv.ppv(w), iv.mean_r(w)
    assert np.isclose(ppv.mean(), (w * y).sum() / w.sum()) and np.isclose(r.mean(), (w * s).sum() / w.sum())
    # direct count: every point cut into its overlap with each interval, ties in many random orders
    edges = np.linspace(0, w.sum(), 21)
    mean = np.zeros(20)
    for _ in range(3000):
        o = np.lexsort((rng.random(400), s))
        hi = np.cumsum(w[o])
        lo = hi - w[o]
        overlap = np.clip(np.minimum(hi[:, None], edges[1:]) - np.maximum(lo[:, None], edges[:-1]), 0, None)
        mean += (overlap * y[o][:, None]).sum(0) / (w.sum() / 20) / 3000
    assert np.abs(mean - ppv).max() < 0.02
    lo, hi = iv.limits(w)
    assert (lo <= r + 1e-9).all() and (r <= hi + 1e-9).all() and lo[0] == s.min() and hi[-1] == s.max()


def test_spearman():
    from scipy.stats import spearmanr
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b = rng.integers(0, 8, 20), rng.integers(0, 8, 20)
        assert np.isclose(spearman(a, b), spearmanr(a, b)[0])


def simulate(top, second, n=20_000, seed=0):
    """r uniform; true PPV rises up to `second` in interval 19 and is `top` in interval 20."""
    rng = np.random.default_rng(seed)
    s = np.round(rng.random(n), 2)
    p = np.where(s > 0.95, top, np.where(s > 0.90, second, s * second))
    return (rng.random(n) < p).astype(float), s, np.ones(n), np.arange(n)


def test_verdicts():
    good, _ = ppv_order(*simulate(0.45, 0.25), 20, 300, 0)
    worry, _ = ppv_order(*simulate(0.25, 0.45), 20, 300, 0)
    flat, _ = ppv_order(*simulate(0.30, 0.30), 20, 300, 0)
    assert good["verdict"] == "top_is_densest" and good["densest_interval"] == 20 and good["delta_top"] > 0
    assert worry["verdict"] == "other_is_denser" and worry["densest_interval"] == 19 and worry["delta_top"] < 0
    assert worry["rho"] > 0.9                             # rho alone misses it
    assert flat["verdict"] == "not_separated"
    y, s, w, p = simulate(0.45, 0.25)
    tied, _ = ppv_order(y, np.where(s > 0.8, 0.8, s), w, p, 20, 300, 0)    # top 20 % all share one r
    assert tied["delta_top"] == 0 and tied["verdict"] == "not_separated"


def test_after_score():
    """score.py's own functions -> files -> ppv_order.py; the top interval agrees with PPV_5."""
    import torch
    rng = np.random.default_rng(3)
    n_pat = 1500
    patient = np.repeat(np.arange(n_pat), rng.integers(1, 5, n_pat))
    n = len(patient)
    risk = rng.random(n_pat)[patient]
    x = np.column_stack([np.cos(risk * 3), np.sin(risk * 3), rng.normal(0, 0.05, n)]).astype(np.float32)
    split = np.array(["train", "val", "test"])[np.searchsorted([0.6, 0.8], rng.random(n_pat), side="right")][patient]
    status = np.where(rng.random(n) < 0.6 * risk ** 3, "positive", "untested")
    status[rng.random(n) < 0.1] = "death"
    y = np.where(status == "death", None, (status == "positive").astype(int))
    pts = pl.DataFrame({"point_id": np.arange(n), "subject_id": patient, "split": split})
    labels = pl.DataFrame({"point_id": np.arange(n), "disease": "x", "horizon": 365, "gap": 0, "status": status,
                           "y": pl.Series(y.tolist(), dtype=pl.Int8)})
    cfg = {"out_dir": "resilience", "n_min": 20, "top_q": [0.05], "n_boot": 20, "ppv_order": {"bins": 20, "n_boot": 200}}
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "resilience"
        folder = res / "scores" / "synth" / "c"
        folder.mkdir(parents=True)
        nb = score.neighbours(x, pts, "cosine", 100, 400, torch.device("cpu"))
        sc, met = score.score_map(nb, pts, labels, {"metric": "cosine"}, cfg, 0)
        pts.write_parquet(res / "points.parquet")
        labels.write_parquet(res / "labels.parquet")
        sc.write_parquet(folder / "scores.parquet")
        met.write_csv(folder / "metrics.csv")
        (Path(tmp) / "t.yaml").write_text(yaml.safe_dump({"paths": {"out": tmp}}))
        (Path(tmp) / "r.yaml").write_text(yaml.safe_dump(cfg))
        for sp in ("val", "test"):
            subprocess.run([sys.executable, str(HERE / "ppv_order.py"), "--embedding", "synth", "--split", sp,
                            "--trajectory-config", str(Path(tmp) / "t.yaml"), "--config", str(Path(tmp) / "r.yaml")],
                           check=True)
        out = pl.read_csv(res / "ppv_order" / "ppv_order_all.csv")
        table = pl.read_csv(res / "ppv_order" / "synth" / "c" / "intervals_val.csv")
    assert out.height == 2 and table.height == 20
    assert (out["ppv_top"] - out["score_ppv_top"]).abs().max() < 0.05     # score.py cuts ties at random
    assert np.isclose(table["share_of_positives"].sum(), 1) and out["rho"].min() > 0.7


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"ok  {name}")
