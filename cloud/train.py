"""Train SiT-B/2 or Loom-B on pre-encoded ImageNet-256 latents, identical settings for both.

    python cloud/train.py --arch sit  --data /data/latents --out runs/sit_b2
    python cloud/train.py --arch loom --data /data/latents --out runs/loom_b2

Shared protocol (SiT / REPA papers): batch 256, AdamW lr 1e-4, betas (0.9, 0.999), no weight
decay, no warmup, no LR decay, EMA 0.9999, class dropout 10%, 400K steps, SD-VAE latents
sampled from the encoder posterior each step and scaled by 0.18215.
Objective differs by design:
  sit : t ~ U(0, 1), loss ||v_pred - (eps - x)||^2                       (SiT, velocity)
  loom: t ~ logit-normal(0, 1), x-prediction, loss ||x_hat - x||^2 / t^2   (Loom: JiT / SD3)
The whole latent set lives in GPU memory (about 42 GB); no data loader.
Resumable: re-running the same command continues from <out>/ckpt.pt.

Ablation ladder (cloud/ladder.sh): --tsample and --pred override the objective of either arch
(the loss is always in velocity space); --t_scale --norm --qk_norm --mlp --pos_enc --cond swap
single SiT components for Loom's. The options are stored in the checkpoint for sampling.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from models import ARCHS, NUM_CLASSES, SIZES, build

SCALE = 0.18215


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(ARCHS), required=True)
    ap.add_argument("--size", choices=list(SIZES), default="B")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400_000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--ckpt_every", type=int, default=10_000)
    ap.add_argument("--keep_every", type=int, default=100_000, help="also keep a copy every N steps")
    ap.add_argument("--log_every", type=int, default=200)
    ap.add_argument("--max_minutes", type=float, default=0, help="stop cleanly after this long (0 = no limit)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--pred", choices=("v", "x"), help="default: v for sit, x for loom")
    ap.add_argument("--tsample", choices=("uniform", "logitnormal"), help="default: uniform for sit, logitnormal for loom")
    ap.add_argument("--t_scale", type=float, default=1.0, help="sit only: 1000 = Loom's time embedding")
    ap.add_argument("--norm", choices=("ln", "rms"), default="ln", help="sit only")
    ap.add_argument("--qk_norm", action="store_true", help="sit only")
    ap.add_argument("--mlp", choices=("gelu", "swiglu"), default="gelu", help="sit only")
    ap.add_argument("--pos_enc", choices=("abs", "rope"), default="abs", help="sit only")
    ap.add_argument("--cond", choices=("adaln_zero", "adaln_single"), default="adaln_zero", help="sit only")
    args = ap.parse_args()
    args.pred = args.pred or ("v" if args.arch == "sit" else "x")
    args.tsample = args.tsample or ("uniform" if args.arch == "sit" else "logitnormal")
    if args.arch == "sit":
        opts = dict(pred=args.pred, t_scale=args.t_scale, norm=args.norm, qk_norm=args.qk_norm,
                    mlp=args.mlp, pos_enc=args.pos_enc, cond=args.cond)
    else:
        opts = dict(pred=args.pred)

    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # ---- data: posterior mean and std of both flips, all on the GPU
    meta = json.load(open(os.path.join(args.data, "meta.json")))
    N = meta["n"]
    mean = torch.from_numpy(np.load(os.path.join(args.data, "mean.npy"), mmap_mode="r")[:N]).to(dev)
    std = torch.from_numpy(np.load(os.path.join(args.data, "std.npy"), mmap_mode="r")[:N]).to(dev)
    labels = torch.from_numpy(np.load(os.path.join(args.data, "labels.npy"))[:N]).long().to(dev)
    print(f"latents: {N} images, {mean.shape}, {mean.dtype}, on {dev}", flush=True)

    model = build(args.arch, args.size, **opts).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=0.0, fused=True)
    step = 0
    ck_path = os.path.join(args.out, "ckpt.pt")
    if os.path.exists(ck_path):
        ck = torch.load(ck_path, map_location="cpu")
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
        torch.cuda.set_rng_state(ck["cuda_rng"])
        print(f"resumed from step {step}", flush=True)
    else:
        torch.manual_seed(args.seed)
        with open(os.path.join(args.out, "config.json"), "w") as f:
            json.dump({**vars(args), "params": n_params}, f, indent=2)
    print(f"{args.arch}: {n_params / 1e6:.1f}M params", flush=True)
    fwd = model if args.no_compile else torch.compile(model)
    ema_params, model_params = list(ema.parameters()), list(model.parameters())

    def save(path):
        torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                    "arch": args.arch, "size": args.size, "opts": opts, "cuda_rng": torch.cuda.get_rng_state()}, path + ".tmp")
        os.replace(path + ".tmp", path)  # atomic: a crash never leaves a half-written checkpoint

    log = open(os.path.join(args.out, "log.jsonl"), "a")
    B, t0, last = args.batch, time.time(), time.time()
    while step < args.steps:
        idx = torch.randint(0, N, (B,), device=dev)
        flip = torch.randint(0, 2, (B,), device=dev)
        mu, sd = mean[idx, flip].float(), std[idx, flip].float()
        x = (mu + sd * torch.randn_like(mu)) * SCALE
        y = torch.where(torch.rand(B, device=dev) < args.p_uncond, torch.full_like(labels[idx], NUM_CLASSES), labels[idx])
        eps = torch.randn_like(x)
        if args.tsample == "uniform":
            t = torch.rand(B, device=dev)
        else:
            t = torch.sigmoid(torch.randn(B, device=dev))
        tb = t.view(-1, 1, 1, 1)
        x_t = (1 - tb) * x + tb * eps
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = fwd(x_t, t, y)
        if args.pred == "v":
            loss = F.mse_loss(out.float(), eps - x)
        else:
            loss = (((out.float() - x) ** 2).mean((1, 2, 3)) / t.clamp(min=0.05) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, model_params, 1 - args.ema)
        step += 1
        if step % args.log_every == 0:
            now = time.time()
            rec = {"step": step, "loss": loss.item(), "img_per_s": args.log_every * B / (now - last),
                   "hours": (now - t0) / 3600}
            last = now
            print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
        if step % args.ckpt_every == 0 or step == args.steps:
            save(ck_path)
            if step % args.keep_every == 0:
                save(os.path.join(args.out, f"ckpt_{step // 1000}k.pt"))
        if args.max_minutes and (time.time() - t0) / 60 > args.max_minutes:
            save(ck_path)
            print(f"stopping after {args.max_minutes} min at step {step}", flush=True)
            break
    print(f"done: step {step}, {(time.time() - t0) / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
