"""Note audit at the long horizons of long_horizon.py (2, 3, 5 years), from the cached note mentions: no new
extraction, no retraining. Reads labels_long.parquet and <map>/scores_long_<disease>_<H>.parquet; writes to
<out>/resilience/notes_lists/long/ only (the 6-month and 1-year results are untouched).

Per map, disease, horizon and split (val, test):
  eval.csv     AUROC and PPV top 5 % for original, drop_prevalent, new_as_positive (as note_audit.py)
  groups.csv   notes-only patients, hidden-X ratio top 5 % vs all X-free, notes-only share in the top 5 %
  paired.csv   --ref minus each map, per disease and pooled (CKD + HF + liver, the 4 under-coded, all 7), on the
               hidden-X ratio and the notes-only top-5 % share (same patient resamples for every map)

Usage (PowerShell):
  $env:MIMIC_OUT = "D:\\MIMIC\\out_label"
  python note_audit_long.py --ref JEPA_D2_hist_z_tg_label:c_ctr --embedding BERT_D2:c_ctr bag:bag_ctr demo:demo_ctr random:random_ctr
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import polars as pl

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402
from note_audit import note_groups  # noqa: E402
from score import Ranked, patient_weights  # noqa: E402
from verify_map import XFREE, weighted_cut  # noqa: E402

POOLS = {"pooled3": ["ckd", "hf", "liver"], "pooled4": ["vte", "mi", "pancreatitis", "delirium"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--embedding", nargs="*", default=[])
    ap.add_argument("--diseases", nargs="+", default=["ckd", "hf", "liver", "vte", "mi", "pancreatitis", "delirium"])
    ap.add_argument("--horizons", nargs="+", type=int, default=[730, 1095, 1825])
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    res_dir = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    od = res_dir / "notes_lists" / "long"
    od.mkdir(parents=True, exist_ok=True)
    pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
    men = pl.read_parquet(res_dir / "notes_lists" / "mentions.parquet")
    nts = pl.read_parquet(res_dir / "notes_lists" / "notes.parquet")
    groups = note_groups(pts, men, nts, args.diseases, args.horizons)
    groups.write_parquet(od / "groups_long.parquet")
    labels = pl.read_parquet(res_dir / "labels_long.parquet").filter(pl.col("disease").is_in(args.diseases) & pl.col("horizon").is_in(args.horizons))
    split, pat = pts["split"].to_numpy(), pts["subject_id"].to_numpy()
    maps = [args.ref] + args.embedding
    pools = dict(POOLS, pooled7=args.diseases)
    ev_rows, gr_rows, pa_rows = [], [], []
    for h in args.horizons:
        per = {}
        for dis in args.diseases:
            lab = labels.filter((pl.col("disease") == dis) & (pl.col("horizon") == h)).sort("point_id")
            g = groups.filter((pl.col("disease") == dis) & (pl.col("horizon") == h)).sort("point_id")
            st = lab["status"].to_numpy()
            y0 = lab["y"].to_numpy(allow_copy=True).astype(float)
            ref = ~np.isnan(y0) & (split == "train")
            wr = patient_weights(pat[ref])
            pi = float((wr * (y0[ref] == 1)).sum() / wr.sum())
            pos, xfree = st == "positive", np.isin(st, XFREE)
            grp = g["note_group"].to_numpy()
            notes_x = (g["pre_aff"].to_numpy() + g["hor_hist"].to_numpy() + g["hor_cur"].to_numpy()) > 0
            s = {}
            for m in maps:
                e, mp = m.split(":")
                sc = pl.read_parquet(res_dir / "scores" / e / mp / f"scores_long_{dis}_{h}.parquet").sort("point_id")
                r = sc["r"].to_numpy()
                s[m] = np.where(np.isnan(r), pi, r)
            per[dis] = dict(pos=pos, xfree=xfree, grp=grp, notes_x=notes_x, s=s, pi=pi)
            ev = pos | xfree
            variants = {"original": (ev, pos), "drop_prevalent": (ev & ~(xfree & (grp == "prevalent_note")), pos),
                        "new_as_positive": (ev & ~(xfree & (grp == "prevalent_note")), pos | (xfree & (grp == "new_note")))}
            for sp in ["val", "test"]:
                for m in maps:
                    for vn, (keep, yp) in variants.items():
                        k = keep & (split == sp)
                        yk = yp[k].astype(np.int8)
                        wk = patient_weights(pat[k])
                        rk = Ranked(yk, s[m][k], args.seed)
                        ev_rows.append(dict(map=m.split(":")[0], disease=dis, horizon=h, split=sp, variant=vn, points=int(k.sum()),
                                            positive_patients=int(len(np.unique(pat[k][yk == 1]))), auroc=rk.auroc(wk), ppv_5=rk.ppv(wk, 0.05)))
        # hidden-X ratio and notes-only share per disease and pooled, with paired resamples
        for sp in ["val", "test"]:
            allp = np.unique(pat[split == sp])
            rng = np.random.default_rng(args.seed)
            M = [np.bincount(rng.integers(0, len(allp), len(allp)), minlength=len(allp)) for _ in range(args.n_boot)]
            prep = {}
            for dis in args.diseases:
                p = per[dis]
                idx = np.where((p["pos"] | p["xfree"]) & (split == sp))[0]
                w = patient_weights(pat[idx])
                xi = p["xfree"][idx]
                wx = np.zeros(len(idx))
                wx[xi] = patient_weights(pat[idx][xi])
                tops = {m: p["s"][m][idx] >= weighted_cut(p["s"][m][idx], w, 0.05) for m in maps}
                hid = np.isin(p["grp"][idx], ["prevalent_note", "new_note"])
                no = (~p["pos"] & p["notes_x"])[idx]
                prep[dis] = dict(pidx=np.searchsorted(allp, pat[idx]), w=w, wx=wx, hid=hid, no=no, tops=tops)

            def stat(m, mult, dl):
                a_h = a_t = b_h = b_a = n_t = n_a = 0.0
                for dis in dl:
                    q = prep[dis]
                    mm = mult[q["pidx"]] if mult is not None else 1.0
                    wx, w, top = q["wx"] * mm, q["w"] * mm, q["tops"][m]
                    a_h += (wx * q["hid"] * top).sum(); a_t += (wx * top).sum()
                    b_h += (wx * q["hid"]).sum(); b_a += wx.sum()
                    n_t += (w * (q["no"] & top)).sum(); n_a += (w * q["no"]).sum()
                ratio = (a_h / a_t) / (b_h / b_a) if a_t > 0 and b_h > 0 else np.nan
                return ratio, (n_t / n_a if n_a > 0 else np.nan), n_a

            sets = {d: [d] for d in args.diseases} | pools
            for name, dl in sets.items():
                res = {m: (stat(m, None, dl), np.array([stat(m, b, dl)[:2] for b in M])) for m in maps}
                for m in maps:
                    (ratio, share, n_no), bs = res[m]
                    gr_rows.append(dict(map=m.split(":")[0], disease=name, horizon=h, split=sp, notes_only_patients=round(n_no),
                                        hidden_ratio=ratio, hidden_lo=float(np.nanpercentile(bs[:, 0], 2.5)), hidden_hi=float(np.nanpercentile(bs[:, 0], 97.5)),
                                        notes_only_top5=share, share_lo=float(np.nanpercentile(bs[:, 1], 2.5)), share_hi=float(np.nanpercentile(bs[:, 1], 97.5))))
                for m in maps[1:]:
                    for j, meas in enumerate(["hidden_ratio", "notes_only_top5"]):
                        d = res[args.ref][1][:, j] - res[m][1][:, j]
                        d = d[np.isfinite(d)]
                        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if len(d) else np.nan
                        pa_rows.append(dict(disease=name, horizon=h, split=sp, measure=meas, ref=args.ref.split(":")[0], other=m.split(":")[0],
                                            value_ref=res[args.ref][0][j], value_other=res[m][0][j], diff=res[args.ref][0][j] - res[m][0][j],
                                            diff_lo=float(np.percentile(d, 2.5)) if len(d) else np.nan,
                                            diff_hi=float(np.percentile(d, 97.5)) if len(d) else np.nan, p=max(p, 1 / args.n_boot)))
        print(f"H={h} done", flush=True)
    pl.DataFrame(ev_rows).write_csv(od / "eval.csv")
    pl.DataFrame(gr_rows).write_csv(od / "groups.csv")
    pl.DataFrame(pa_rows).write_csv(od / "paired.csv")
    print(f"written {od}")


if __name__ == "__main__":
    main()
