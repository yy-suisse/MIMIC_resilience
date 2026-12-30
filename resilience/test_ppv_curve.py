"""Tests of ppv_curve.py on synthetic data (no MIMIC data needed): python test_ppv_curve.py"""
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
from build_labels import event_times, label_points  # noqa: E402
from ppv_curve import NEGATIVE, NOT_AT_RISK, POSITIVE, UNKNOWN, TopN, curves, outcome  # noqa: E402

CODE = {"prevalent": NOT_AT_RISK, "excluded": NOT_AT_RISK, "confirmed_in_gap": NOT_AT_RISK, "positive": POSITIVE,
        "death": UNKNOWN, "no_followup": UNKNOWN, "tested_abnormal": NEGATIVE, "tested_negative": NEGATIVE,
        "untested": NEGATIVE}


def cohort(n_pat, seed):
    """Small day values, so that the boundaries (<= and <) are hit often; some events never happen (null)."""
    rng = np.random.default_rng(seed)
    pid = np.repeat(np.arange(n_pat), rng.integers(1, 4, n_pat))
    pts = pl.DataFrame({"point_id": np.arange(len(pid)), "subject_id": pid, "T_day": rng.integers(0, 40, len(pid))})

    def days(share, name):
        who = np.nonzero(rng.random(n_pat) < share)[0]
        return pl.DataFrame({"subject_id": who, name: rng.integers(0, 120, len(who)).astype(np.int32)})
    ev = {"onsets": days(0.5, "day"), "exclude": days(0.1, "day"), "min_tests": 1,
          "tests": days(0.5, "day").with_columns(abnormal=pl.col("day") % 2 == 0)}
    return pts, ev, days(0.2, "death_day"), days(0.95, "last_visit")


def arrays(times, gap):
    t = {c: times[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
         for c in ("T", "onset", "excl", "death_day", "last_visit")}
    return t | {"gap": np.full(times.height, float(gap))}


def test_outcome():
    """The label derived from the times = the label of build_labels.py, for every horizon and gap."""
    pts, ev, death, last = cohort(3000, 0)
    times = event_times(pts, ev, death, last)
    for gap in (0, 7):
        for h in (1, 10, 30, 60, 100):
            want = label_points(times, ev, h, gap)["status"].replace_strict(CODE, return_dtype=pl.Int8).to_numpy()
            assert set(want) == {0, 1, 2, 3} and (outcome(arrays(times, gap), h) == want).all()


def test_topn():
    """PPV and recall = a direct count of the first points when there is no tie; everything at n = 100."""
    rng = np.random.default_rng(1)
    s, y = rng.random(1000), rng.random(1000) < 0.2
    ppv, recall = TopN(y, s, [1, 5, 20, 100]).curve(np.ones(1000))
    first = y[np.argsort(-s)]
    for j, k in enumerate((10, 50, 200, 1000)):
        assert np.isclose(ppv[j], first[:k].mean()) and np.isclose(recall[j], first[:k].sum() / y.sum())


def test_true_risk_between():
    """Patients leave at random: the true PPV lies between ppv_all and ppv_known, the gap widens with H."""
    rng = np.random.default_rng(2)
    n = 60_000
    risk = rng.random(n)
    onset = rng.exponential(1 / (0.0002 + 0.001 * risk ** 3))
    leave = rng.exponential(900, n)
    t = {"T": np.zeros(n), "gap": np.zeros(n), "excl": np.full(n, np.nan), "death_day": np.full(n, np.nan),
         "onset": np.where(onset <= leave, onset, np.nan), "last_visit": leave}      # onset after leaving: never seen
    gaps = []
    for h in (90, 365, 1095):
        c = curves(outcome(t, h), risk, 0.1, np.arange(n), [5, 20], 20, 0)
        true = TopN(onset <= h, risk, [5, 20]).curve(np.ones(n))[0]
        assert (c["ppv_all"] < true).all() and (true < c["ppv_known"]).all()
        gaps.append((c["ppv_known"] - c["ppv_all"])[0])
    assert gaps[0] < gaps[1] < gaps[2]


def test_after_score():
    """build_labels -> score.py's functions -> ppv_curve.py: n = 5 agrees with PPV_5; y_hat keeps its own horizon."""
    import torch
    rng = np.random.default_rng(3)
    n_pat = 4000
    pid = np.repeat(np.arange(n_pat), rng.integers(1, 4, n_pat))
    n, risk = len(pid), rng.random(n_pat)
    x = np.column_stack([np.cos(risk[pid] * 3), np.sin(risk[pid] * 3), rng.normal(0, 0.05, n)]).astype(np.float32)
    split = np.array(["train", "val", "test"])[np.searchsorted([0.5, 0.8], rng.random(n_pat), side="right")][pid]
    pts = pl.DataFrame({"point_id": np.arange(n), "subject_id": pid, "p": pid, "split": split,
                        "T_day": rng.integers(0, 200, n)})
    onset = (200 + rng.exponential(1 / (0.0001 + 0.004 * risk ** 3))).astype(np.int32)
    last = rng.integers(200, 2500, n_pat).astype(np.int32)
    who = np.arange(n_pat)
    none = pl.DataFrame(schema={"subject_id": pl.Int64, "day": pl.Int32})
    ev = {"onsets": pl.DataFrame({"subject_id": who, "day": onset}).filter(pl.Series(onset <= last)), "exclude": none,
          "tests": none.with_columns(abnormal=pl.lit(True)), "min_tests": 1}
    times = event_times(pts, ev, none.rename({"day": "death_day"}), pl.DataFrame({"subject_id": who, "last_visit": last}))
    labels = label_points(times, ev, 365, 0).with_columns(disease=pl.lit("x"), horizon=365, gap=0)
    cfg = {"out_dir": "resilience", "n_min": 20, "top_q": [0.05], "n_boot": 20,
           "ppv_curve": {"top_n": 20, "step": 180, "max": 1095, "plot_horizons": [90, 365, 1095], "n_boot": 50,
                         "min_positive": 30}}
    with tempfile.TemporaryDirectory() as tmp:
        res = Path(tmp) / "resilience"
        nb = score.neighbours(x, pts, "cosine", 100, 400, torch.device("cpu"))
        _, met = score.score_map(nb, pts, labels, {"metric": "cosine"}, cfg, 0)
        for m in ("c", "yhat_g0_h365"):
            folder = res / "scores" / "SYNTHETIC_DATA" / m
            folder.mkdir(parents=True)
            np.save(folder / "neighbours.npy", nb)
            met.write_csv(folder / "metrics.csv")
        pts.write_parquet(res / "points.parquet")
        times.with_columns(disease=pl.lit("x"), gap=0).write_parquet(res / "times.parquet")
        (Path(tmp) / "t.yaml").write_text(yaml.safe_dump({"paths": {"out": tmp}}))
        (Path(tmp) / "r.yaml").write_text(yaml.safe_dump(cfg))
        subprocess.run([sys.executable, str(HERE / "ppv_curve.py"), "--embedding", "SYNTHETIC_DATA", "--trajectory-config",
                        str(Path(tmp) / "t.yaml"), "--config", str(Path(tmp) / "r.yaml")], check=True)
        out = res / "ppv_curve" / "SYNTHETIC_DATA"
        c, y = pl.read_csv(out / "c" / "curve_val.csv"), pl.read_csv(out / "yhat_g0_h365" / "curve_val.csv")
        if len(sys.argv) > 1:                              # python test_ppv_curve.py <folder>: keep the plots
            for f in (out / "c").glob("*.png"):
                (Path(sys.argv[1]) / f.name).write_bytes(f.read_bytes())
    assert c["horizon"].n_unique() == 9 and y["horizon"].unique().to_list() == [365]
    at5 = c.filter((pl.col("horizon") == 365) & (pl.col("n") == 5))["ppv_known"][0]
    assert abs(at5 - met.filter(pl.col("split") == "val")["ppv_5"][0]) < 0.03      # score.py cuts ties at random
    assert (c["ppv_all"] <= c["ppv_known"] + 0.02).all()


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print(f"ok  {name}")
