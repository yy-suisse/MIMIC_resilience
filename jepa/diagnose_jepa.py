"""Diagnostics of a trained JEPA run (no training): is it forecasting, or only carrying the present forward?

1. Persistence check, on the fixed validation batches of training (same seed, same (delta, L) pairs):
     retrieval: per pair, share of the other contexts' targets less similar to a than its own target (0.5 = chance)
     every loss is (1/d) ||a - y||^2 between layer-normalised vectors = 2 (1 - cos(a, y)), y = teacher target
       pred          a = y_hat, JEPA's prediction (Z on recent window + history + age, delta, L)
       persist       a = LN(teacher on the context's recent window, mean per day then over days): "the future looks
                     like the last 30 days", no Z, no delta, no L
       persist_tgt   the same, but only with the token sources allowed in the target (bedside readings removed),
                     so context and target are built alike
       mean_target   a = the batch's mean target (the blind guess of pred_ratio)
     per gap bin and overall; share of pairs where JEPA beats persist_tgt.
     The same persistence check in the starting BERT's space (BERT embeds both context and target) tells how
     predictable the future already is from the present before any JEPA training.
2. Drift from BERT:
     weights   ||theta_JEPA - theta_BERT|| / ||theta_BERT||, for the transformer blocks and for the embeddings,
               student and teacher
     c         per-day pooled recent window, by the JEPA student and by the starting BERT, on the same validation
               contexts: mean cosine after centring, and linear CKA (1 = same geometry up to rotation and scale)
     neighbours (optional, --nb-a / --nb-b): share of the K neighbours shared by two maps for the validation points

Usage (PowerShell), from C:\\Users\\yy\\Desktop\\codes_PhD\\jepa_mimic\\jepa:
  $env:MIMIC_OUT = "D:\\MIMIC\\out_code"
  python diagnose_jepa.py --run D:\\MIMIC\\jepa_model\\JEPA_D3_hist_z_code --out D:\\MIMIC\\jepa_model\\JEPA_D3_hist_z_code\\diagnostics.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "bert"))
sys.path.insert(0, str(HERE))
from jepa_data import SEGMENT, JepaArrays, fixed_batches  # noqa: E402
from jepa_model import (JepaEncoder, context_inputs, group_mean, load_bert, make_predictor,  # noqa: E402
                        pool_days, pool_target, run_predictor, token_keys)


def to_device(batch, device):
    return {k: ({kk: vv.to(device) for kk, vv in v.items()} if isinstance(v, dict)
                else v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}


def pool_recent(h, b, wanted, keep_src=None):
    """Recent-window tokens, mean per day then over days, layer-normalised (as y). keep_src: bool per source id."""
    m = (b["seg"] > 0) & (b["segment"] == SEGMENT["recent"]) & (b["age"] >= 0)
    if keep_src is not None:
        m = m & keep_src[b["src"]]
    day_keys, day_means = group_mean(h[m].float(), token_keys(b)[m] * 100_000 + b["age"][m])
    uniq, means = group_mean(day_means, day_keys // 100_000)
    at = torch.searchsorted(uniq, wanted).clamp(max=len(uniq) - 1)
    out = means[at]
    out[uniq[at] != wanted] = 0.0                       # a context with no kept token: zero vector
    return F.layer_norm(out, out.shape[-1:])


def mse(a, y):
    return ((a - y) ** 2).mean(-1)


def retrieval(a, y, pc):
    """Per pair: share of the batch's targets of OTHER contexts that are less similar to a than its own target
    (0.5 = no patient-specific information, 1 = always its own future)."""
    S = F.normalize(a, dim=-1) @ F.normalize(y, dim=-1).T
    own = S.diagonal()
    other = pc[:, None] != pc[None, :]
    return ((S < own[:, None]) & other).sum(1).float() / other.sum(1).clamp(min=1)


def age_retrieval(b, pc):
    """Retrieval by age alone: each pair scores every target by -|expected age - target's mean age|, expected age =
    age at T + delta + L / 2. Tells how much of the retrieval a model could get from the age channel only."""
    m = b["tgt"]["seg"] > 0
    uniq, mean_age = group_mean(b["tgt"]["age"][m].float()[:, None], token_keys(b["tgt"])[m])
    tgt_age = mean_age[torch.searchsorted(uniq, b["tgt_key"]), 0]
    exp_age = b["ctx"]["age_T"].float()[pc] + b["delta"] + b["length"] / 2
    S = -(exp_age[:, None] - tgt_age[None, :]).abs()
    own = S.diagonal()
    other = pc[:, None] != pc[None, :]
    return ((S < own[:, None]) & other).sum(1).float() / other.sum(1).clamp(min=1)


def linear_cka(x, y):
    x = x - x.mean(0); y = y - y.mean(0)
    hsic = (x.T @ y).pow(2).sum()
    return float(hsic / ((x.T @ x).pow(2).sum().sqrt() * (y.T @ y).pow(2).sum().sqrt()))


def rel_change(a, b, keep):
    num = sum(float((a[k].float().cpu() - b[k].float().cpu()).pow(2).sum()) for k in a if keep(k) and k in b)
    den = sum(float(b[k].float().cpu().pow(2).sum()) for k in a if keep(k) and k in b)
    return (num / den) ** 0.5 if den else float("nan")


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--batches", type=int, default=50)
    ap.add_argument("--out", default=None, help="json file for the results (aggregates only)")
    ap.add_argument("--nb-a", default=None, help="neighbours.npy of map A (e.g. BERT_D3/c_ctr)")
    ap.add_argument("--nb-b", default=None, help="neighbours.npy of map B (e.g. JEPA_D3_hist_z_code/c_ctr)")
    ap.add_argument("--points", default=None, help="points.parquet, to keep the validation points for --nb-a/--nb-b")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    run = Path(args.run)
    cfg = json.loads((run / "config.json").read_text())
    jcfg, variant, model = cfg["jepa"], cfg["variant"], cfg["model"]
    arrays_dir = Path(cfg["arrays"])
    meta = json.loads((arrays_dir / "meta.json").read_text())

    bert0, _ = load_bert(cfg["bert_run"], cfg["args"]["init_checkpoint"], "cpu")
    bert_ref = {k: v.clone() for k, v in bert0.state_dict().items()}
    ck = torch.load(run / args.checkpoint, map_location="cpu", weights_only=False)
    student = JepaEncoder(load_bert(cfg["bert_run"], cfg["args"]["init_checkpoint"], "cpu")[0])
    teacher = JepaEncoder(load_bert(cfg["bert_run"], cfg["args"]["init_checkpoint"], "cpu")[0])
    student.load_state_dict(ck["student"]); teacher.load_state_dict(ck["teacher"])
    predictor = make_predictor(cfg["dim"], jcfg, variant)
    predictor.load_state_dict(ck["predictor"])
    bert_enc = JepaEncoder(bert0)                         # zero segment embedding: exactly the starting BERT
    for m in (student, teacher, predictor, bert_enc):
        m.to(device).eval()
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 \
        else (lambda: torch.autocast(device.type, enabled=False))

    # 2a) weight drift
    strip = lambda sd: {k[len("bert."):]: v for k, v in sd.items() if k.startswith("bert.")}  # noqa: E731
    s_sd, t_sd = strip(student.state_dict()), strip(teacher.state_dict())
    is_block = lambda k: k.startswith("blocks") or k.startswith("final_norm")  # noqa: E731
    is_emb = lambda k: not is_block(k) and not any(k.startswith(h) for h in ("head", "concept_out", "quantile_out", "unit_out", "value_out"))  # noqa: E731
    drift = {"student_blocks": rel_change(s_sd, bert_ref, is_block), "student_embeddings": rel_change(s_sd, bert_ref, is_emb),
             "teacher_blocks": rel_change(t_sd, bert_ref, is_block), "teacher_embeddings": rel_change(t_sd, bert_ref, is_emb),
             "segment_embedding_norm": float(student.segment.weight.norm())}
    print("weight drift (relative L2 change from BERT):", {k: round(v, 4) for k, v in drift.items()}, flush=True)

    # 1) persistence check on the fixed validation batches of training
    split_history = variant == "hist_z"
    val = fixed_batches(arrays_dir / "val", meta, jcfg, model, cfg["args"]["batch_size"], args.batches,
                        split_history=split_history)
    keep_src = torch.from_numpy(JepaArrays(arrays_dir / "val", meta, jcfg).in_target).to(device)
    rows, c_j, c_b, ys, ages, yhs = [], [], [], [], [], []
    for b in val:
        b = to_device(b, device)
        with autocast():
            hs = student(b["ctx"]); ht = teacher(b["ctx"]); hT = teacher(b["tgt"])
            hb = bert_enc(b["ctx"]); hbT = bert_enc(b["tgt"])
        c, inputs = context_inputs(variant, hs, b["ctx"], b["ctx_key"])
        y_hat = run_predictor(variant, predictor, c, inputs, b["pair_ctx"], b["delta"], b["length"]).float()
        y = pool_target(hT, b["tgt"], b["tgt_key"])
        pc = b["pair_ctx"]
        p_all = pool_recent(ht, b["ctx"], b["ctx_key"])[pc]
        p_tgt = pool_recent(ht, b["ctx"], b["ctx_key"], keep_src)[pc]
        yb = pool_target(hbT, b["tgt"], b["tgt_key"])
        pb = pool_recent(hb, b["ctx"], b["ctx_key"], keep_src)[pc]
        rows.append(pl.DataFrame({
            "delta": b["delta"].cpu().numpy(), "length": b["length"].cpu().numpy(),
            "pred": mse(y_hat, y).cpu().numpy(), "persist": mse(p_all, y).cpu().numpy(),
            "persist_tgt": mse(p_tgt, y).cpu().numpy(), "mean_target": mse(y.mean(0, keepdim=True), y).cpu().numpy(),
            "bert_persist_tgt": mse(pb, yb).cpu().numpy(), "bert_mean_target": mse(yb.mean(0, keepdim=True), yb).cpu().numpy(),
            "norm_mean_target": mse(F.layer_norm(y.mean(0, keepdim=True), y.shape[-1:]), y).cpu().numpy(),
            "ret_pred": retrieval(y_hat, y, pc).cpu().numpy(), "ret_persist_tgt": retrieval(p_tgt, y, pc).cpu().numpy(),
            "ret_bert_persist_tgt": retrieval(pb, yb, pc).cpu().numpy(),
            "ret_age_only": age_retrieval(b, pc).cpu().numpy()}))
        ys.append(y.float().cpu()); yhs.append(y_hat.float().cpu())
        ages.append((b["ctx"]["age_T"].float()[pc] + b["delta"] + b["length"] / 2).cpu())
        c_j.append(pool_days(hs, b["ctx"], b["ctx_key"]).float().cpu())
        c_b.append(pool_days(hb, b["ctx"], b["ctx_key"]).float().cpu())
    df = pl.concat(rows)
    bins = [0, 7, 30, 180, 10_000]
    names = ["<7d", "7-30d", "30-180d", ">=180d"]
    df = df.with_columns(gap=pl.col("delta").cut(bins[1:-1], labels=names, left_closed=True))
    agg = [pl.len().alias("pairs")] + [pl.col(c).mean().round(4) for c in
                                       ["pred", "persist", "persist_tgt", "mean_target", "norm_mean_target", "bert_persist_tgt", "bert_mean_target",
                                        "ret_pred", "ret_persist_tgt", "ret_bert_persist_tgt", "ret_age_only"]] \
        + [(pl.col("pred") < pl.col("persist_tgt")).mean().round(3).alias("share_pred_beats_persist_tgt")]
    by_gap = df.group_by("gap").agg(agg).sort("gap")
    overall = df.select(agg).with_columns(gap=pl.lit("all"))
    table = pl.concat([by_gap.with_columns(pl.col("gap").cast(pl.String)), overall.select(by_gap.columns)])
    with pl.Config(tbl_rows=10, tbl_width_chars=250):
        print(table)

    # 1b) how much of y is age: ridge regression of y on Fourier features of the expected target age (the same kind
    # of features as the encoder's age channel), fitted on half the pairs, scored on the other half
    Y, A, YH = torch.cat(ys).double(), torch.cat(ages).double(), torch.cat(yhs).double()
    periods = torch.logspace(0, np.log10(36500), 16, dtype=torch.float64)
    Xa = torch.cat([torch.sin(2 * np.pi * A[:, None] / periods), torch.cos(2 * np.pi * A[:, None] / periods),
                    torch.ones(len(A), 1, dtype=torch.float64)], 1)
    g = torch.Generator().manual_seed(0)
    perm = torch.randperm(len(Y), generator=g)
    tr, te = perm[: len(Y) // 2], perm[len(Y) // 2:]
    W = torch.linalg.solve(Xa[tr].T @ Xa[tr] + 1e-3 * torch.eye(Xa.shape[1], dtype=torch.float64), Xa[tr].T @ Y[tr])
    age_fit = Xa[te] @ W
    y_te = Y[te]
    var_tot = ((y_te - Y[tr].mean(0)) ** 2).mean()
    age_share = {"pairs_test": len(te),
                 "r2_of_y_from_age": float(1 - ((age_fit - y_te) ** 2).mean() / var_tot),
                 "r2_of_y_from_y_hat_linear": None}
    # linear read-out of y from y_hat on the same split, for comparison
    Xh = torch.cat([YH, torch.ones(len(YH), 1, dtype=torch.float64)], 1)
    Wh = torch.linalg.solve(Xh[tr].T @ Xh[tr] + 1e-3 * torch.eye(Xh.shape[1], dtype=torch.float64), Xh[tr].T @ Y[tr])
    age_share["r2_of_y_from_y_hat_linear"] = float(1 - ((Xh[te] @ Wh - y_te) ** 2).mean() / var_tot)
    Xb = torch.cat([YH, Xa[:, :-1]], 1)
    Xb = torch.cat([Xb, torch.ones(len(Xb), 1, dtype=torch.float64)], 1)
    Wb = torch.linalg.solve(Xb[tr].T @ Xb[tr] + 1e-3 * torch.eye(Xb.shape[1], dtype=torch.float64), Xb[tr].T @ Y[tr])
    age_share["r2_of_y_from_y_hat_plus_age"] = float(1 - ((Xb[te] @ Wb - y_te) ** 2).mean() / var_tot)
    print("share of the target explained (R2):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in age_share.items()}, flush=True)

    # 2b) drift of c on the same contexts
    cj, cb = torch.cat(c_j), torch.cat(c_b)
    cjc, cbc = cj - cj.mean(0), cb - cb.mean(0)
    c_drift = {"contexts": len(cj), "mean_cos_centred": float(F.cosine_similarity(cjc, cbc).mean()),
               "linear_cka": linear_cka(cj.double(), cb.double())}
    print("c, JEPA student vs starting BERT on the same contexts:", c_drift, flush=True)

    res = {"run": str(run), "checkpoint": args.checkpoint, "step": ck["step"], "weight_drift": drift,
           "persistence": table.to_dicts(), "c_drift": c_drift,
           "age_share": age_share}
    if args.nb_a and args.nb_b and args.points:
        pts = pl.read_parquet(args.points, columns=["point_id", "split"]).sort("point_id")
        val_rows = np.nonzero((pts["split"] == "val").to_numpy())[0]
        na, nb = np.load(args.nb_a, mmap_mode="r"), np.load(args.nb_b, mmap_mode="r")
        sh = []
        for i in range(0, len(val_rows), 20_000):
            r = val_rows[i:i + 20_000]
            a, bb = np.asarray(na[r]), np.asarray(nb[r])
            sh.extend(len(set(x[x >= 0]) & set(z[z >= 0])) / max((x >= 0).sum(), 1) for x, z in zip(a, bb))
        res["neighbour_overlap_val"] = float(np.mean(sh))
        print(f"neighbours shared by the two maps (validation points): {res['neighbour_overlap_val']:.3f}", flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, default=float))
        print(f"written {args.out}")


if __name__ == "__main__":
    main()
