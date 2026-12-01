"""Stage 2: convert a trained Loom model into a guided few-step flow map.

    .venv/bin/python distill.py --teacher runs/loom/ckpt.pt --out runs/loom_fm

The student g(x_t, t, d, w, c) predicts an "effective clean image" so that one jump
    x_{t-d} = ((t-d)/t) x_t + (d/t) g
lands where the guided teacher ODE would after time d. Targets:
  d = 0  : the teacher's guided prediction  x_c + (w-1)(x_c - x_u), guidance only inside an
           interval of noise levels (guidance distillation, Meng et al. 2023).
  d > 0  : --target teacher (default): the guided teacher ODE integrated over [t - d, t] in a few
           Euler steps (trajectory / progressive distillation, Salimans & Ho 2022).
           --target self: two chained half jumps of the student itself (shortcut models, Frans et
           al. 2024). In our test this drifted to blurry, blocky images: self-generated targets
           feed errors back into training and the d=0 anchor was too weak to stop it.
Guidance scale w is an input, so sampling needs ONE network call per step instead of two.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from loom.flow import interpolate, logit_normal, step
from train import Stream, build_model, ema_update


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--w_max", type=float, default=5.0)
    ap.add_argument("--interval", type=float, nargs=2, default=(0.0, 1.0))
    ap.add_argument("--max_steps", type=int, default=64, help="smallest jump is 1/max_steps")
    ap.add_argument("--p_inst", type=float, default=0.4, help="fraction of batch on d=0 teacher targets")
    ap.add_argument("--target", choices=("teacher", "self"), default="teacher",
                    help="teacher: jump targets integrate the guided teacher ODE over [t-d, t] (trajectory "
                         "distillation). self: two chained half-jumps of the student (shortcut self-consistency; "
                         "drifted to blurry outputs in our test, kept for the ablation)")
    ap.add_argument("--sub_steps", type=int, default=8, help="teacher Euler sub-steps per jump target")
    ap.add_argument("--spec_first", type=float, default=0.0, help="CelebA: caption-first sampling, as used to train the teacher")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    ck = torch.load(args.teacher, map_location="cpu")
    cfg = ck["cfg"]
    teacher = build_model(cfg).to(dev).eval().requires_grad_(False)
    teacher.load_state_dict(ck["ema"])
    student = build_model(cfg, flow_map=True).to(dev)
    student.load_state_dict(ck["ema"], strict=False)  # new d/w embeddings are zero-init: starts == teacher
    ema = copy.deepcopy(student).eval().requires_grad_(False)
    s_fwd, t_fwd = torch.compile(student), torch.compile(teacher)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 200))
    loader = iter(DataLoader(Stream(args.batch, 7, cfg.get("data", "shapes"), cfg.get("txt_len", 16), spec_first=args.spec_first), batch_size=None,
                             num_workers=args.workers, persistent_workers=True, prefetch_factor=4))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "teacher_cfg": cfg}, f, indent=2)
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    def teacher_guided(x_t, t, ids_, mask_, w_):
        n = x_t.shape[0]
        null = torch.zeros_like(ids_); null[:, 0] = 1
        nmask = torch.zeros_like(mask_); nmask[:, 0] = True
        out = t_fwd(torch.cat([x_t, x_t]), torch.cat([t, t]), torch.cat([ids_, null]), torch.cat([mask_, nmask])).float()
        x_c, x_u = out[:n], out[n:]
        inside = ((t >= args.interval[0]) & (t <= args.interval[1])).float().view(-1, 1, 1, 1)
        return x_c + inside * (w_.view(-1, 1, 1, 1) - 1.0) * (x_c - x_u)

    B = args.batch
    n_i = int(B * args.p_inst)
    n_s = B - n_i
    K = int(math.log2(args.max_steps))
    d_min = 1.0 / args.max_steps
    t0, acc_i, acc_s = time.time(), 0.0, 0.0
    for it in range(1, args.steps + 1):
        imgs, ids, mask, _, _ = (x.to(dev) for x in next(loader))
        x = imgs.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        with torch.no_grad():
            txt_s = student.encode_text(ids, mask)
        w = 1.0 + (args.w_max - 1.0) * torch.rand(B, device=dev)

        # --- d = 0 samples: guided teacher target
        t_i = logit_normal(n_i, 0.4, 1.0, dev)
        x_i = interpolate(x[:n_i], torch.randn_like(x[:n_i]), t_i)
        with torch.no_grad():
            tgt_i = teacher_guided(x_i, t_i, ids[:n_i], mask[:n_i], w[:n_i])

        # --- d > 0 samples: a jump from t to s = t - d on the grid of multiples of d
        k = torch.randint(0, K + 1, (n_s,), device=dev)
        d = 0.5 ** k.float()
        n_cells = torch.round(1.0 / d)
        t_s = d * (1 + torch.floor(torch.rand(n_s, device=dev) * n_cells))  # grid points d, 2d, ..., 1
        s_s = (t_s - d).clamp(min=0.0)
        x_s0 = interpolate(x[n_i:], torch.randn_like(x[n_i:]), t_s)
        with torch.no_grad():
            if args.target == "teacher":
                # Integrate the guided teacher ODE from t to s in sub_steps Euler steps.
                x_end = x_s0
                for j in range(args.sub_steps):
                    a = t_s - d * j / args.sub_steps
                    b = (t_s - d * (j + 1) / args.sub_steps).clamp(min=0.0)
                    x_end = step(x_end, teacher_guided(x_end, a, ids[n_i:], mask[n_i:], w[n_i:]), a, b)
            else:
                # Two chained half jumps of the student itself (stop-grad).
                half = d / 2
                d_in = torch.where(half >= d_min, half, torch.zeros_like(half))
                m = t_s - half
                ws = w[n_i:]
                g1 = s_fwd(x_s0, t_s, mask=mask[n_i:], txt=txt_s[n_i:], d=d_in, w=ws).float()
                x_m = step(x_s0, g1, t_s, m)
                g2 = s_fwd(x_m, m, mask=mask[n_i:], txt=txt_s[n_i:], d=d_in, w=ws).float()
                x_end = step(x_m, g2, m, s_s)
            # Effective clean image that makes the single jump land on x_end.
            r = (s_s / t_s).view(-1, 1, 1, 1)
            tgt_s = (x_end - r * x_s0) / (1 - r)

        tt = torch.cat([t_i, t_s])
        pred = s_fwd(torch.cat([x_i, x_s0]), tt, ids, mask,
                     d=torch.cat([torch.zeros(n_i, device=dev), d]), w=w).float()
        tgt = torch.cat([tgt_i, tgt_s])
        per = ((pred - tgt) ** 2).mean((1, 2, 3)) / tt.clamp(min=0.05) ** 2
        loss = per.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step(); sched.step()
        ema_update(ema, student, min(args.ema, (1 + it) / (10 + it)))
        acc_i += per[:n_i].mean().item(); acc_s += per[n_i:].mean().item()
        if it % args.log_every == 0:
            rec = {"step": it, "loss_inst": acc_i / args.log_every, "loss_shortcut": acc_s / args.log_every,
                   "sec": time.time() - t0}
            print(json.dumps({a: (round(b, 4) if isinstance(b, float) else b) for a, b in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            acc_i = acc_s = 0.0
        if it % 2000 == 0 or it == args.steps:
            torch.save({"model": student.state_dict(), "ema": ema.state_dict(), "cfg": cfg, "step": it,
                        "flow_map": True}, os.path.join(args.out, "ckpt.pt"))
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
