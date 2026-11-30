"""Diagnosis predictor Z2 on a frozen hist_z JEPA run: predict the embedding of the NEW diagnoses of a window.

The JEPA run stays as it is ("general trajectory model"): its student encoder reads the context, its teacher
embeds the target, both frozen. Only Z2 is trained, from scratch, with the architecture of the hist_z predictor.

  context   gender + recent window and history, as in hist_z training -> R, H (frozen student)
  target    incident diagnosis codes of (T + delta, T + delta + L] (see dx_data.py)
              y_dx = LN(mean over days of the per-day mean of the frozen teacher's outputs on those codes)
              no new code in an observed window -> y_none, a fixed random vector (layer-normalised, seed none_seed)
  Z2        y_hat = Z2(R, H, f(delta), f(L_obs), f(age at T), no-history flag)
  loss      ||y_hat - sg(y)||^2 / d      (no anti-collapse terms: the encoder is frozen, c cannot collapse)

y_none is fixed, not learned: a learned target vector would move with the loss towards the mean prediction.
Under uncertainty Z2 predicts about p * E[y_dx] + (1 - p) * y_none (p = chance of a new diagnosis), so the
direction of y_hat holds both which diagnoses and how likely any is.

Folds (--fold): Z2 is trained on half of the train patients (index p in the split, p % 2 == fold); the other
half is never seen and serves as the reference of the resilience score (score.py reads reference_fold from
info.json), so no reference point is embedded by a Z2 that saw its future. --fold all: every train patient.

Usage (PowerShell), from the jepa folder:
  python train_dx_predictor.py --jepa-run D:\\MIMIC\\jepa_model\\JEPA_D3_hist_z                # -> JEPA_D3_hist_z_dx_f0
  python train_dx_predictor.py --jepa-run D:\\MIMIC\\jepa_model\\JEPA_D3_hist_z --resume       # continue from last.pt
  tensorboard --logdir D:\\MIMIC\\jepa_model
"""
import argparse
import copy
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter

from dx_data import DxBatches, fixed_dx_batches
from jepa_data import load_yaml
from jepa_model import (JepaEncoder, context_inputs, effective_rank, load_bert, make_predictor, pool_target,
                        run_predictor)
from train_jepa import to_device

HERE = Path(__file__).resolve().parent


def parse_args():
    ap = argparse.ArgumentParser(description="Diagnosis predictor Z2 on a frozen hist_z JEPA run")
    ap.add_argument("--jepa-run", required=True, help=r"hist_z JEPA run folder, e.g. D:\MIMIC\jepa_model\JEPA_D3_hist_z")
    ap.add_argument("--jepa-checkpoint", default="best.pt", help="checkpoint of the JEPA run (student and teacher)")
    ap.add_argument("--config", default=str(HERE.parent / "config" / "jepa_config.yaml"), help="its dx block")
    ap.add_argument("--fold", default="0", choices=["0", "1", "all"],
                    help="train patients used: p % 2 == fold (the other half = reference of the score), or all")
    ap.add_argument("--out-dir", default=None, help="default: the folder of the JEPA run")
    ap.add_argument("--run-name", default=None, help="default: <JEPA run>_dx_f<fold>")
    ap.add_argument("--resume", action="store_true", help="continue the run from last.pt")
    ap.add_argument("--batch-size", type=int, default=32, help="contexts per batch (each with n_pairs windows)")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-scale", type=float, default=0.1, help="end of the cosine decay, as a share of lr")
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-steps", type=int, default=30000)
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--eval-batches", type=int, default=50)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=0 if os.name == "nt" else 2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def load_frozen_jepa(run_dir, checkpoint, device):
    """Student and teacher of a hist_z JEPA run, frozen (no gradient, eval mode), and the run's config."""
    cfg = json.loads((Path(run_dir) / "config.json").read_text())
    if cfg.get("variant", "base") != "hist_z":
        raise ValueError(f"{run_dir} is variant {cfg.get('variant', 'base')}: Z2 needs a hist_z run "
                         "(its encoder reads [gender + recent] and [history] separately)")
    bert, _ = load_bert(cfg["bert_run"], cfg["args"]["init_checkpoint"], "cpu")   # architecture; weights below
    ck = torch.load(Path(run_dir) / checkpoint, map_location="cpu", weights_only=False)
    student = JepaEncoder(bert)
    teacher = copy.deepcopy(student)
    student.load_state_dict(ck["student"])
    teacher.load_state_dict(ck["teacher"])
    for m in (student, teacher):
        m.requires_grad_(False)
        m.to(device).eval()
    return student, teacher, cfg, ck["step"]


def none_vector(dim, seed):
    """The fixed target of "no new diagnosis": a random vector, layer-normalised like every y."""
    g = torch.Generator().manual_seed(seed)
    return F.layer_norm(torch.randn(dim, generator=g), (dim,))


def lr_factor(step, args):
    """Linear warm-up, then cosine decay to min_lr_scale at max_steps."""
    if step < args.warmup:
        return (step + 1) / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, args.max_steps - args.warmup))
    return args.min_lr_scale + 0.5 * (1 - args.min_lr_scale) * (1 + math.cos(math.pi * t))


def forward_dx(student, teacher, z2, batch, y_none):
    """y (targets) and y_hat of one batch; only Z2 gets gradients."""
    with torch.no_grad():
        h = student(batch["ctx"])
        c, inputs = context_inputs("hist_z", h, batch["ctx"], batch["ctx_key"])
        y = y_none.to(h.device).expand(len(batch["has_dx"]), -1).clone()
        if batch["tgt"] is not None:
            y[batch["has_dx"]] = pool_target(teacher(batch["tgt"]), batch["tgt"], batch["tgt_key"])
    y_hat = run_predictor("hist_z", z2, c, inputs, batch["pair_ctx"], batch["delta"], batch["length"])
    return y, y_hat.float()


@torch.no_grad()
def evaluate(student, teacher, z2, val, val_no_history, y_none, device, autocast):
    """Prediction loss against 'always the mean target', split by windows with / without a new diagnosis."""
    z2.eval()
    pred, base, has, ys, yhats = [], [], [], [], []
    for b in val:
        b = to_device(b, device)
        with autocast():
            y, y_hat = forward_dx(student, teacher, z2, b, y_none)
        pred.append(((y_hat - y) ** 2).mean(-1))
        base.append(((y - y.mean(0)) ** 2).mean(-1))
        has.append(b["has_dx"]); ys.append(y); yhats.append(y_hat)
    pred, base, has = torch.cat(pred), torch.cat(base), torch.cat(has)
    y, y_hat = torch.cat(ys), torch.cat(yhats)
    res = {"pred_loss": pred.mean().item(), "mean_target_loss": base.mean().item()}
    res["pred_ratio"] = res["pred_loss"] / max(res["mean_target_loss"], 1e-8)
    res["share_new_dx"] = has.float().mean().item()
    if has.any():
        res["pred_loss_new_dx"] = pred[has].mean().item()
    if (~has).any():
        res["pred_loss_no_new_dx"] = pred[~has].mean().item()
    res["std_y"], res["std_y_hat"] = y.std(0).mean().item(), y_hat.std(0).mean().item()
    res["rank_y_hat"] = effective_rank(y_hat)
    no_hist = []
    for b in val_no_history:
        b = to_device(b, device)
        with autocast():
            y, y_hat = forward_dx(student, teacher, z2, b, y_none)
        no_hist.append(((y_hat - y) ** 2).mean(-1))
    res["pred_loss_no_history"] = torch.cat(no_hist).mean().item()
    z2.train()
    return res


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    fold = None if args.fold == "all" else int(args.fold)
    dcfg = load_yaml(args.config)["dx"]

    # 1) the frozen JEPA run decides the model, the arrays and the context rules
    jepa_dir = Path(args.jepa_run)
    student, teacher, jepa_cfg, jepa_step = load_frozen_jepa(jepa_dir, args.jepa_checkpoint, device)
    jcfg, model, arrays_dir, dim = jepa_cfg["jepa"], jepa_cfg["model"], Path(jepa_cfg["arrays"]), jepa_cfg["dim"]
    meta = json.loads((arrays_dir / "meta.json").read_text())
    print(f"frozen JEPA {jepa_dir.name} ({model}, step {jepa_step}); Z2 trained on train fold {args.fold}",
          flush=True)

    # 2) Z2 from scratch (architecture of the hist_z predictor), fixed "no new diagnosis" target
    torch.manual_seed(args.seed)
    z2 = make_predictor(dim, jcfg, "hist_z").to(device)
    y_none = none_vector(dim, dcfg["none_seed"]).to(device)
    opt = torch.optim.AdamW(z2.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.98))
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 \
        else (lambda: torch.autocast(device.type, enabled=False))

    run_name = args.run_name or f"{jepa_dir.name}_dx_f{args.fold}"
    run_dir = Path(args.out_dir or jepa_dir.parent) / run_name
    if (run_dir / "last.pt").exists() and not args.resume:     # never overwrite a trained run by accident
        raise FileExistsError(f"{run_dir} already has a checkpoint: add --resume, or choose another --run-name")
    run_dir.mkdir(parents=True, exist_ok=True)
    step, best = 0, float("inf")
    if args.resume and (run_dir / "last.pt").exists():
        ck = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        if ck["config"]["fold"] != args.fold or ck["config"]["jepa_run"] != str(jepa_dir):
            raise ValueError(f"{run_dir} was trained on fold {ck['config']['fold']} of {ck['config']['jepa_run']}")
        z2.load_state_dict(ck["predictor"])
        opt.load_state_dict(ck["optimizer"])
        step, best = ck["step"], ck["best"]
        print(f"resumed {run_dir} at step {step}", flush=True)

    config = {"args": vars(args), "kind": "dx_predictor", "jepa_run": str(jepa_dir),
              "jepa_checkpoint": args.jepa_checkpoint, "jepa_step": jepa_step, "fold": args.fold, "dx": dcfg,
              "model": model, "arrays": str(arrays_dir), "dim": dim, "variant": "hist_z"}
    with open(run_dir / "config.json", "w") as f:
        json.dump(config, f, indent=1, default=str)
    writer = SummaryWriter(log_dir=str(run_dir / "tensorboard"), purge_step=step if step > 0 else None)

    def save(name):
        torch.save({"predictor": z2.state_dict(), "optimizer": opt.state_dict(), "y_none": y_none.cpu(),
                    "step": step, "best": best, "config": config}, run_dir / name)

    # 3) validation batches (every val patient, with and without history), then training on the fold
    common = (meta, jcfg, dcfg["sources"], dcfg["max_pair_tries"], model)
    val = fixed_dx_batches(arrays_dir / "val", *common, args.batch_size, args.eval_batches)
    val_no_history = fixed_dx_batches(arrays_dir / "val", *common, args.batch_size, args.eval_batches,
                                      use_history=False)
    train = DxBatches(arrays_dir / "train", *common, args.batch_size, seed=args.seed + step, fold=fold)
    loader = torch.utils.data.DataLoader(train, batch_size=None, num_workers=args.num_workers,
                                         persistent_workers=args.num_workers > 0)
    z2.train()
    t0, logged = time.time(), {}
    for batch in loader:
        if step >= args.max_steps:
            break
        for g in opt.param_groups:
            g["lr"] = args.lr * lr_factor(step, args)
        batch = to_device(batch, device)
        with autocast():
            y, y_hat = forward_dx(student, teacher, z2, batch, y_none)
        loss = ((y_hat - y) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            print(f"step {step}: loss is {loss.item()}, batch skipped", flush=True)
            continue
        loss.backward()
        torch.nn.utils.clip_grad_norm_(z2.parameters(), 1.0)
        opt.step()
        step += 1

        for k, v in {"pred_loss": loss.item(), "mean_target_loss": ((y - y.mean(0)) ** 2).mean().item(),
                     "share_new_dx": batch["has_dx"].float().mean().item(),
                     "pairs_per_context": len(batch["pair_ctx"]) / len(batch["ctx_key"])}.items():
            s, n = logged.get(k, (0.0, 0))
            logged[k] = (s + v, n + 1)
        if step % args.log_every == 0:
            for k, (s, n) in logged.items():
                writer.add_scalar(f"train/{k}", s / n, step)
            writer.add_scalar("train/lr", opt.param_groups[0]["lr"], step)
            print(f"step {step:>7}  pred {logged['pred_loss'][0] / logged['pred_loss'][1]:.4f}  "
                  f"mean-target {logged['mean_target_loss'][0] / logged['mean_target_loss'][1]:.4f}  "
                  f"new dx {logged['share_new_dx'][0] / logged['share_new_dx'][1]:.2f}  "
                  f"{args.log_every / (time.time() - t0):.1f} steps/s", flush=True)
            logged, t0 = {}, time.time()

        if step % args.eval_every == 0 or step == args.max_steps:
            res = evaluate(student, teacher, z2, val, val_no_history, y_none, device, autocast)
            for k, v in res.items():
                writer.add_scalar(f"val/{k}", v, step)
            print("  eval step {}: ".format(step) + "  ".join(f"{k} {v:.4f}" for k, v in sorted(res.items())),
                  flush=True)
            if res["pred_ratio"] < best:
                best = res["pred_ratio"]
                save("best.pt")
            save("last.pt")
    save("last.pt")
    writer.close()
    print(f"done: best validation pred_ratio {best:.4f}, run saved in {run_dir}", flush=True)


if __name__ == "__main__":
    main()
