"""Generate samples for FID (ADM evaluator format: npz with arr_0 = uint8 N x 256 x 256 x 3).

    python cloud/sample.py --ckpt runs/sit_b2/ckpt.pt --out samples/sit_sde250.npz --sampler sde --steps 250
    python cloud/sample.py --ckpt runs/loom_b2/ckpt.pt --out samples/loom_ode50.npz --sampler ode --steps 50

Samplers (t = 1 noise -> t = 0 data), both run on the EMA weights:
  ode: Euler on dx/dt = v.
  sde: Euler-Maruyama on the reverse SDE with diffusion g^2(t) = 2t, times from 1 to 0.04 in
       `steps` points, then a final noise-free mean step to 0 (the REPA-style 250-step sampler
       used for the SiT / REPA ImageNet tables).
       score(x, t) = -(x + (1 - t) v) / t,  drift = v - g^2 / 2 * score.
Labels are drawn uniformly from the 1000 classes, as in SiT's sampling script.
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch

from models import NUM_CLASSES, build, velocity

SCALE = 0.18215


@torch.no_grad()
def guided_v(model, x, t, y, cfg):
    if cfg == 1.0:
        return velocity(model, x, t, y)
    v = velocity(model, torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, torch.full_like(y, NUM_CLASSES)]))
    vc, vu = v.chunk(2)
    return vu + cfg * (vc - vu)


@torch.no_grad()
def generate(model, y, sampler, steps, cfg, gen):
    B = y.shape[0]
    dev = y.device
    x = torch.randn(B, 4, 32, 32, device=dev, generator=gen)
    if sampler == "ode":
        ts = torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float64).tolist()
        for t_cur, t_next in zip(ts[:-1], ts[1:]):
            t = torch.full((B,), t_cur, device=dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                v = guided_v(model, x, t, y, cfg)
            x = x + (t_next - t_cur) * v
        return x
    ts = torch.linspace(1.0, 0.04, steps, dtype=torch.float64).tolist() + [0.0]
    for i, (t_cur, t_next) in enumerate(zip(ts[:-1], ts[1:])):
        t = torch.full((B,), t_cur, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            v = guided_v(model, x, t, y, cfg)
        g2 = 2.0 * t_cur
        score = -(x + (1.0 - t_cur) * v) / t_cur
        drift = v - 0.5 * g2 * score
        dt = t_next - t_cur
        x = x + drift * dt
        if i < len(ts) - 2:  # last step is the noise-free mean
            x = x + (g2 * abs(dt)) ** 0.5 * torch.randn(x.shape, device=dev, generator=gen)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=50_000)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--sampler", choices=("ode", "sde"), default="sde")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--cfg", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from diffusers.models import AutoencoderKL
    dev = torch.device("cuda")
    ck = torch.load(args.ckpt, map_location="cpu")
    model = build(ck["arch"], ck.get("size", "B"), **ck.get("opts", {})).to(dev).eval()
    model.load_state_dict(ck["ema"])
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(dev).eval()
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    labels = torch.randint(0, NUM_CLASSES, (args.n,), generator=torch.Generator().manual_seed(args.seed))
    out = np.zeros((args.n, 256, 256, 3), dtype=np.uint8)
    for i in range(0, args.n, args.batch):
        y = labels[i:i + args.batch].to(dev)
        z = generate(model, y, args.sampler, args.steps, args.cfg, gen)
        with torch.no_grad():  # decode in chunks: a 500-image VAE decode needs over 30 GB
            for j in range(0, len(y), 100):
                img = vae.decode(z[j:j + 100] / SCALE).sample
                out[i + j:i + j + len(img)] = ((img.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy()
        if (i // args.batch) % 10 == 0:
            print(f"{i + len(y)}/{args.n}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, arr_0=out)
    print(f"saved {args.out}  (step {ck['step']}, {ck['arch']}, {args.sampler} {args.steps}, cfg {args.cfg})")


if __name__ == "__main__":
    main()
