"""Step R6: risk order around the anchors (HERO plan, section 6, check 2a), on centred maps.

Question: walking away from a patient who gets X (an anchor), do we meet first the patients who get X (P), then
the patients tested for X with normal results (T), then the patients never tested for X (U)?
A test means the clinician suspected X, so T should carry more risk than U.

For each map, disease and horizon (a y_hat map only with the labels of its own window):
  1. centre      cosine maps: every point minus mu, the mean of the train points (always, no option), then unit
                 length. The euclidean demo map is left as it is: a shift changes no euclidean distance
  2. anchors     points of the evaluated split (--split, default val) with status positive
  3. pool        train points with status positive (P), tested negative (T) or untested (U)
                 (tested abnormal, death, no follow-up, prevalent, gap: not in the pool). Each patient weighs 1 in
                 the pool, shared among its pool points (weight 1 / m, m = its number of pool points)
  4. per anchor  rank the pool by similarity to the anchor; rank share 0 = closest, 1 = farthest
                   m_g    = weighted median rank share of group g
                   C      = share of the pairs (P, T), (P, U), (T, U) in the expected order (m_P < m_T, ...);
                            a pair is left out when one of its groups has fewer than min_group pool patients
                   E_g(k) = (weight of g / weight of all) in rank bin k, divided by the same ratio in the whole
                            pool; bins hold equal numbers of pool points; E > 1 = g over-represented in that bin
  5. summary     anchors weighted 1 / (number of anchors of their patient):
                   mean C (no order: 0.5), 95 % interval from resampling anchor patients, p-value from n_perm
                   shuffles of the pool's group labels (same anchors, same ranking);
                   share of anchors with every pair in order, and with no pair in order (flat or reversed, e.g. an
                   anchor whose X came without warning); share of anchors with each pair in order;
                   mean m_g; mean E_g(k)

Example: an anchor with m_P = 0.09, m_T = 0.30, m_U = 0.80 has the three pairs in order: C = 1.
A "surprise" anchor with m_P = 0.60, m_T = 0.59, m_U = 0.61 has C = 1/3 or 2/3 by chance.

Trap: rich records are tested more and lie closer to each other (mean pooling), so read a map against the demo
and bag maps, which get the same check.

Outputs in <out>/resilience/order_check/<embedding>/<map>/:
  order.csv          one row per disease and horizon (aggregates)
  enrichment.csv     disease, horizon, group, bin, E (aggregates)
  anchors.parquet    point_id, disease, horizon, C, m_P, m_T, m_U (patient level: stays on the PC)
and <out>/resilience/order_check/order_all.csv, all maps together (--collect, also run at the end of every call).

Usage (PowerShell):
  cd C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\resilience
  python order_check.py --embedding JEPA_D3_hist_z bag demo random
  python order_check.py --embedding JEPA_D3_hist_z --map c
  python order_check.py --embedding JEPA_D3_hist_z --split test     # once, at the end
  python order_check.py --collect                                   # only rebuild order_all.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
from bert_data import load_yaml  # noqa: E402

GROUPS = {"positive": 0, "tested_negative": 1, "untested": 2}    # P, T, U
NAMES = ["P", "T", "U"]
PAIRS = [(0, 1), (0, 2), (1, 2)]                                  # expected: the first group closer


# ---- 1. centring ---------------------------------------------------------------------------------------
def centre(x, train, metric):
    """Cosine map: every point minus the mean of the train points, then unit length. Euclidean: unchanged."""
    if metric != "cosine":
        return torch.from_numpy(x.astype(np.float32))
    mu = x[train].astype(np.float64).mean(0)
    return F.normalize(torch.from_numpy((x - mu).astype(np.float32)), dim=1)


def patient_weights(patient):
    """1 / (number of points of the patient in this set)."""
    _, inv, counts = np.unique(patient, return_inverse=True, return_counts=True)
    return 1.0 / counts[inv]


# ---- 2. ranking --------------------------------------------------------------------------------------
def group_medians(gs, ws):
    """Weighted median rank share of each group. gs, ws: groups and weights of the pool, closest first, one row
    per anchor. Returns (anchors, 3); NaN for an empty group."""
    n = gs.shape[1]
    out = torch.full((gs.shape[0], 3), float("nan"), dtype=torch.float64, device=gs.device)
    for g in range(3):
        cw = torch.cumsum(ws * (gs == g), dim=1)
        total = cw[:, -1:]
        pos = torch.searchsorted(cw, total / 2).squeeze(1)              # first position reaching half the weight
        out[:, g] = torch.where(total.squeeze(1) > 0, pos.double() / max(n - 1, 1), out[:, g])
    return out


def group_enrichment(gs, ws, edges):
    """E_g(k) per anchor: (anchors, 3, bins)."""
    zero = torch.zeros(gs.shape[0], 1, dtype=ws.dtype, device=ws.device)
    w_all = torch.cat([zero, torch.cumsum(ws, 1)], 1)
    in_bin_all = w_all[:, edges[1:]] - w_all[:, edges[:-1]]
    out = []
    for g in range(3):
        w_g = torch.cat([zero, torch.cumsum(ws * (gs == g), 1)], 1)
        in_bin = w_g[:, edges[1:]] - w_g[:, edges[:-1]]
        share_pool = w_g[:, -1:] / w_all[:, -1:]
        out.append((in_bin / in_bin_all.clamp_min(1e-12)) / share_pool.clamp_min(1e-12))
    return torch.stack(out, 1)


@torch.no_grad()
def rank_anchors(xa, xp, group, w, metric, bins, block, perms, device):
    """For every anchor (rows of xa): medians (anchors, 3), enrichment (anchors, 3, bins), and the medians with
    each shuffled group array of perms (n_perm, anchors, 3). xp, group, w: the pool (already in random order, so
    equal similarities are ranked at random by the stable sort)."""
    xp = xp.to(device)
    pool_sq = (xp ** 2).sum(1) if metric == "euclidean" else None
    group = torch.from_numpy(group).to(device)
    w = torch.from_numpy(w).to(device, torch.float64)
    perms = [torch.from_numpy(p).to(device) for p in perms]
    n = len(xp)
    edges = torch.linspace(0, n, bins + 1, device=device).round().long()
    med = np.zeros((len(xa), 3))
    enr = np.zeros((len(xa), 3, bins))
    med_perm = np.zeros((len(perms), len(xa), 3))
    for i in range(0, len(xa), block):
        a = xa[i:i + block].to(device)
        s = a @ xp.T
        if metric == "euclidean":                            # minus the squared distance, up to a per-anchor constant
            s = 2 * s - pool_sq[None, :]
        order = torch.argsort(s, dim=1, descending=True, stable=True)   # closest first
        ws = w[order]
        gs = group[order]
        med[i:i + len(a)] = group_medians(gs, ws).cpu().numpy()
        enr[i:i + len(a)] = group_enrichment(gs, ws, edges).cpu().numpy()
        for j, gp in enumerate(perms):
            med_perm[j, i:i + len(a)] = group_medians(gp[order], ws).cpu().numpy()
    return med, enr, med_perm


def concordance(med, pairs):
    """C per anchor (share of the pairs in order) and the 0/1 table of each pair."""
    ok = np.stack([med[:, a] < med[:, b] for a, b in pairs], 1).astype(float)
    return ok.mean(1), ok


# ---- 3. one map, every disease ----------------------------------------------------------------------------
def check_map(xc, pts, labels, map_info, ocfg, n_boot, split, seed, device):
    """Order check of one centred map (xc: tensor, rows = point_id) for every (disease, horizon) it may use."""
    sp = pts["split"].to_numpy()
    patient = pts["subject_id"].to_numpy()
    rows, enr_rows, anchor_rows = [], [], []
    for (disease, horizon, gap), lab in labels.group_by(["disease", "horizon", "gap"], maintain_order=True):
        if "horizon" in map_info and (horizon != map_info["horizon"] or gap != map_info["gap"]):
            continue                                       # y_hat predicts one window: its own labels only
        pid = lab["point_id"].to_numpy()
        grp = np.array([GROUPS.get(s, -1) for s in lab["status"].to_numpy()], np.int64)
        anchors = pid[(grp == 0) & (sp[pid] == split)]
        in_pool = (grp >= 0) & (sp[pid] == "train")
        pool, pool_grp = pid[in_pool], grp[in_pool]
        if len(anchors) == 0 or len(pool) == 0:
            continue
        rng = np.random.default_rng(seed)
        shuffle = rng.permutation(len(pool))                 # random order: ties are ranked at random
        pool, pool_grp = pool[shuffle], pool_grp[shuffle]
        w_pool = patient_weights(patient[pool])
        # groups with enough patients enter the pairs
        n_pat = [len(np.unique(patient[pool][pool_grp == g])) for g in range(3)]
        pairs = [(a, b) for a, b in PAIRS if min(n_pat[a], n_pat[b]) >= ocfg["min_group"]]
        perms = [rng.permutation(pool_grp) for _ in range(ocfg["n_perm"])] if pairs else []
        t0 = time.time()
        med, enr, med_perm = rank_anchors(xc[anchors], xc[pool], pool_grp, w_pool, map_info["metric"],
                                          ocfg["bins"], ocfg["anchor_block"], perms, device)
        w_a = patient_weights(patient[anchors])
        w_tot = {g: float(w_pool[pool_grp == g].sum()) for g in range(3)}
        row = {"disease": disease, "horizon": horizon, "gap": gap, "split": split,
               "anchors": len(anchors), "anchor_patients": len(np.unique(patient[anchors])),
               **{f"pool_{NAMES[g]}_points": int((pool_grp == g).sum()) for g in range(3)},
               **{f"pool_{NAMES[g]}_patients": n_pat[g] for g in range(3)},
               "tested_share": w_tot[1] / (w_tot[1] + w_tot[2]) if w_tot[1] + w_tot[2] > 0 else np.nan,
               "pairs": " ".join(f"{NAMES[a]}<{NAMES[b]}" for a, b in pairs),
               **{f"m_{NAMES[g]}": float(np.nansum(w_a * med[:, g]) / w_a.sum()) for g in range(3)}}
        if pairs:
            C, ok = concordance(med, pairs)
            mean_c = float((w_a * C).sum() / w_a.sum())
            # interval: resample anchor patients; p-value: shuffled pool groups
            uniq, inv = np.unique(patient[anchors], return_inverse=True)
            boot_rng = np.random.default_rng(seed)
            boots = []
            for _ in range(n_boot):
                wb = w_a * np.bincount(boot_rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv]
                boots.append((wb * C).sum() / wb.sum())
            null = [float((w_a * concordance(mp, pairs)[0]).sum() / w_a.sum()) for mp in med_perm]
            row |= {"mean_C": mean_c,
                    "C_lo": float(np.percentile(boots, 2.5)) if boots else np.nan,
                    "C_hi": float(np.percentile(boots, 97.5)) if boots else np.nan,
                    "p_perm": (1 + sum(v >= mean_c for v in null)) / (1 + len(null)) if null else np.nan,
                    "null_C_mean": float(np.mean(null)) if null else np.nan,
                    "share_all_in_order": float((w_a * (C == 1)).sum() / w_a.sum()),
                    "share_none_in_order": float((w_a * (C == 0)).sum() / w_a.sum()),
                    **{f"in_order_{NAMES[a]}_{NAMES[b]}": float((w_a * ok[:, j]).sum() / w_a.sum())
                       for j, (a, b) in enumerate(pairs)}}
        else:
            C = np.full(len(anchors), np.nan)
        rows.append(row)
        mean_e = np.einsum("a,agk->gk", w_a, np.nan_to_num(enr, nan=0.0)) / w_a.sum()
        for g in range(3):
            if n_pat[g] > 0:
                enr_rows += [{"disease": disease, "horizon": horizon, "gap": gap, "split": split,
                              "group": NAMES[g], "bin": k + 1, "E": float(mean_e[g, k])} for k in range(ocfg["bins"])]
        anchor_rows.append(pl.DataFrame({"point_id": anchors, "disease": disease, "horizon": horizon, "C": C,
                                         "m_P": med[:, 0], "m_T": med[:, 1], "m_U": med[:, 2]}))
        print(f"  {disease} H={horizon}: {len(anchors):,} anchors, pool P/T/U {n_pat[0]:,}/{n_pat[1]:,}/"
              f"{n_pat[2]:,} patients, mean C {row.get('mean_C', float('nan')):.3f}  ({time.time() - t0:.0f}s)",
              flush=True)
    if not rows:
        return None, None, None
    return pl.DataFrame(rows), pl.DataFrame(enr_rows), pl.concat(anchor_rows)


def collect(out_dir):
    files = sorted(out_dir.glob("*/*/order.csv"))
    if not files:
        return None
    allm = pl.concat([pl.read_csv(f).with_columns(embedding=pl.lit(f.parent.parent.name), map=pl.lit(f.parent.name))
                      for f in files], how="diagonal_relaxed")
    first = ["embedding", "map", "disease", "horizon", "split"]
    allm = allm.select(first + [c for c in allm.columns if c not in first]).sort(first)
    allm.write_csv(out_dir / "order_all.csv")
    return allm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--embedding", nargs="*", default=[], help="folder names in <out>/resilience/embeddings")
    ap.add_argument("--map", nargs="*", default=None, help="only these maps (default: every map of the embedding)")
    ap.add_argument("--split", choices=["val", "test"], default="val", help="split of the anchors")
    ap.add_argument("--collect", action="store_true", help="only rebuild order_all.csv")
    ap.add_argument("--trajectory-config", default=str(HERE.parent / "bert" / "trajectory_columns.yaml"))
    ap.add_argument("--config", default=str(HERE.parent / "config" / "resilience_config.yaml"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    tcfg, rcfg = load_yaml(args.trajectory_config), load_yaml(args.config)
    ocfg = rcfg["order_check"]
    res_dir = Path(tcfg["paths"]["out"]) / rcfg["out_dir"]
    out_dir = res_dir / "order_check"
    device = torch.device(args.device)

    if not args.collect:
        pts = pl.read_parquet(res_dir / "points.parquet").sort("point_id")
        labels = pl.read_parquet(res_dir / "labels.parquet")
        train = (pts["split"] == "train").to_numpy()
        for emb in args.embedding:
            info = json.loads((res_dir / "embeddings" / emb / "info.json").read_text())
            for name, map_info in info["maps"].items():
                if args.map and name not in args.map:
                    continue
                t0 = time.time()
                print(f"{emb} / {name} ({map_info['metric']}"
                      + (", centred" if map_info["metric"] == "cosine" else "") + f"), anchors from {args.split}",
                      flush=True)
                x = np.load(res_dir / "embeddings" / emb / f"{name}.npy")
                xc = centre(x, train, map_info["metric"])
                res, enr, anchors = check_map(xc, pts, labels, map_info, ocfg, rcfg["n_boot"], args.split,
                                              args.seed, device)
                if res is None:
                    continue
                out = out_dir / emb / name
                out.mkdir(parents=True, exist_ok=True)
                res.write_csv(out / "order.csv")
                enr.write_csv(out / "enrichment.csv")
                anchors.write_parquet(out / "anchors.parquet")
                with pl.Config(tbl_rows=50, tbl_cols=12):
                    print(res.select("disease", "horizon", "anchors", "tested_share", *[c for c in
                          ["mean_C", "C_lo", "C_hi", "p_perm", "share_all_in_order"] if c in res.columns]))
                print(f"  done in {time.time() - t0:.0f}s", flush=True)
    allm = collect(out_dir)
    if allm is not None:
        print(f"written {out_dir / 'order_all.csv'} ({allm.height} rows)")


if __name__ == "__main__":
    main()
