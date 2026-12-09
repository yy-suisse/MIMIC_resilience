"""Risk curves aligned on the diagnosis (artifact tab "Verification of the mapping", V10).

Cases: validation / test patients with a first X after their first landmark. Each of their landmarks BEFORE the
first X is placed on a time axis counted backwards from it (days before diagnosis), with its own r (H = 365).
Non-cases: patients never with X (and never excluded), matched to the cases on sex and age band at the first
landmark (5-year bands), 2 per case; each gets a pseudo-diagnosis date = its first landmark + the case's
(first X - first landmark), kept only if the control is still followed then (last visit at or after it).
Per time bin: patients, patient-weighted mean (with standard error), median and quartiles of r / pi, share of landmarks in the top 5 % of r.

Output: <out>/resilience/verify/<embedding>_<map>_rcurve.csv (aggregates; bins with fewer than 20 patients left out).
Usage (PowerShell, MIMIC_OUT set):  python verify_rcurve.py --embedding JEPA_D3_hist_z_code --map c_ctr
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from build_labels import disease_events, load_sources  # noqa: E402
from score import patient_weights  # noqa: E402
from verify_map import XFREE, prevalence_of, weighted_cut  # noqa: E402

BINS = [(-1825, -1096, "-5 to -3 y"), (-1095, -731, "-3 to -2 y"), (-730, -366, "-2 to -1 y"), (-365, -181, "-12 to -6 mo"),
        (-180, -91, "-6 to -3 mo"), (-90, -31, "-3 to -1 mo"), (-30, -1, "last month")]
MIN_PATIENTS = 20


def wquant(v, w, q):
    o = np.argsort(v)
    cw = np.cumsum(w[o])
    return float(v[o][min(len(v) - 1, np.searchsorted(cw, q * cw[-1]))])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", required=True)
    ap.add_argument("--map", default="c_ctr")
    ap.add_argument("--controls", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    out = Path(tcfg["paths"]["out"])
    res_dir = out / rcfg["out_dir"]
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    labels = pl.read_parquet(res_dir / "labels.parquet").filter((pl.col("horizon") == 365) & (pl.col("gap") == 0))
    scores = pl.read_parquet(res_dir / "scores" / args.embedding / args.map / "scores.parquet").filter(pl.col("horizon") == 365)
    src = load_sources(out, rcfg, list(rcfg["diseases"]))
    split, patient = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    vt = pts.filter(pl.col("split").is_in(["val", "test"]))
    first = vt.group_by("subject_id").agg(pl.col("T_day").min().alias("T1"), pl.col("gender").first(),
                                          (pl.col("age_years").min() // 5).cast(pl.Int32).alias("ageband"))
    first = first.join(src["last_visit"], on="subject_id", how="left")
    rng = np.random.default_rng(args.seed)

    rows = []
    for dis, lab in labels.group_by("disease", maintain_order=True):
        dis = dis[0]
        lab = lab.sort("point_id")
        pi = prevalence_of(lab, pts)
        sc = scores.filter(pl.col("disease") == dis)
        r = np.full(pts.height, np.nan)
        r[sc["point_id"].to_numpy()] = sc["r"].to_numpy()
        r = np.where(np.isnan(r), pi, r)
        st = lab["status"].to_numpy()
        cut = {}
        for sp in ["val", "test"]:
            m = (split == sp) & np.isin(st, ["positive"] + XFREE)
            cut[sp] = weighted_cut(r[m], patient_weights(patient[m]), 0.05)
        ev = disease_events(src, dis, rcfg["diseases"][dis], rcfg["thresholds"])
        onset = ev["onsets"].group_by("subject_id").agg(pl.col("day").min().alias("onset"))
        excl = ev["exclude"].select("subject_id").unique()
        f = first.join(onset, on="subject_id", how="left")
        cases = f.filter(pl.col("onset") > pl.col("T1")).select("subject_id", "gender", "ageband",
                                                                 (pl.col("onset") - pl.col("T1")).alias("offset"), "onset")
        pool = f.filter(pl.col("onset").is_null() & ~pl.col("subject_id").is_in(excl["subject_id"].implode()))
        # matched controls: same sex and age band, pseudo-date = own first landmark + the case's offset
        ctrl = []
        pool_g = {k: g for k, g in pool.group_by("gender", "ageband")}
        for (g, a), cg in cases.group_by("gender", "ageband"):
            pg = pool_g.get((g, a))
            if pg is None or pg.height == 0:
                continue
            idx = rng.integers(0, pg.height, cg.height * args.controls)
            off = np.repeat(cg["offset"].to_numpy(), args.controls)
            c = pg[idx].with_columns(pseudo=pl.col("T1") + pl.Series(off))
            ctrl.append(c.filter(pl.col("last_visit") >= pl.col("pseudo"))
                         .select("subject_id", pl.col("pseudo").alias("onset")).unique("subject_id"))
        groups = {"cases": cases.select("subject_id", "onset"), "non-cases": pl.concat(ctrl) if ctrl else None}
        for gname, g in groups.items():
            if g is None:
                continue
            x = (g.join(vt.select("point_id", "subject_id", "T_day", "split"), on="subject_id")
                  .with_columns(dt=pl.col("T_day") - pl.col("onset")).filter((pl.col("dt") < 0) & (pl.col("dt") >= -1825)))
            pid = x["point_id"].to_numpy()
            x = x.with_columns(rr=pl.Series(r[pid] / pi),
                               top=pl.Series(r[pid] >= np.array([cut[s] for s in x["split"].to_list()])))
            for lo, hi, name in BINS:
                b = x.filter((pl.col("dt") >= lo) & (pl.col("dt") <= hi))
                if b["subject_id"].n_unique() < MIN_PATIENTS:
                    continue
                w = patient_weights(b["subject_id"].to_numpy())
                v = b["rr"].to_numpy()
                rows.append({"embedding": args.embedding, "map": args.map, "disease": dis, "group": gname, "bin": name,
                             "bin_mid": (lo + hi) / 2, "patients": b["subject_id"].n_unique(), "points": b.height,
                             "group_patients": g.height, "q25": wquant(v, w, 0.25), "median": wquant(v, w, 0.5),
                             "q75": wquant(v, w, 0.75), "mean": float((w * v).sum() / w.sum()),
                             "se": float(np.sqrt((w * (v - (w * v).sum() / w.sum()) ** 2).sum() / w.sum() / b["subject_id"].n_unique())),
                             "share_top5": float((w * b["top"].to_numpy()).sum() / w.sum())})
        print(f"{dis}: cases {cases.height}, matched non-cases {groups['non-cases'].height if groups['non-cases'] is not None else 0}", flush=True)
    df = pl.DataFrame(rows)
    path = res_dir / "verify" / f"{args.embedding}_{args.map}_rcurve.csv"
    df.write_csv(path)
    with pl.Config(tbl_rows=200, tbl_width_chars=200):
        print(df.select("disease", "group", "bin", "patients", "median", "q25", "q75", "share_top5")
                .with_columns(pl.selectors.float().round(2)))
    print(f"written {path}")


if __name__ == "__main__":
    main()
