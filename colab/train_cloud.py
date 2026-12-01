"""Loom v2 on CelebA 64x64 at the published budget, for one NVIDIA GPU (Google Colab).

    python train_cloud.py --run_dir /content/drive/MyDrive/loom_v2/run

Survives Colab session ends:
  * every --ckpt_minutes it saves a full checkpoint (model, EMA, optimizer, schedule, step) to
    local disk, then copies it to --run_dir (Google Drive) in a background thread;
  * on start it resumes from the newest checkpoint it finds (local or Drive);
  * SIGTERM (session shutdown) triggers a final save.
For the notebook's monitor cell it writes, at every checkpoint, into --run_dir:
  status.json   step, loss, speed, ETA
  preview.png   16 faces from fixed prompts and fixed noise (watch them sharpen)
  log.jsonl     training curve
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import shutil
import signal
import sys
import threading
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]  # works from the project root or from colab/
from loom import celeba  # noqa: E402
from loom.data import Tokenizer  # noqa: E402
from loom.flow import interpolate, logit_normal, sample, to_uint8, v_loss  # noqa: E402
from train import Stream, build_model, ema_update  # noqa: E402

PREVIEW_PROMPTS = [
    "a photo of a smiling young woman with blond hair",
    "a photo of a serious older man with gray hair and with glasses",
    "a photo of a smiling man wearing a hat",
    "a photo of a young man with a bald head",
    "a portrait of a smiling woman with brown hair and with bangs",
    "a photo of an older woman with gray hair",
    "a photo of a man with a beard and with glasses",
    "a photo of a young woman with black hair and wearing a hat",
]


def newest_checkpoint(paths):
    best, best_step = None, -1
    for p in paths:
        if os.path.exists(p):
            try:
                step = torch.load(p, map_location="cpu", weights_only=False)["step"]
            except Exception as e:  # a half-written file from a killed session
                print(f"skipping unreadable checkpoint {p}: {e}", flush=True)
                continue
            if step > best_step:
                best, best_step = p, step
    return best


@torch.no_grad()
def preview(ema, tok, dev, path, step):
    prompts = [p for p in PREVIEW_PROMPTS for _ in range(2)]
    ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode(prompts))
    nids, nmask = (torch.from_numpy(a).to(dev) for a in tok.encode([""] * len(prompts)))
    txt, null = ema.encode_text(ids, mask), ema.encode_text(nids, nmask)
    imgs = to_uint8(sample(ema, txt, mask, null, nmask, steps=25, w=3.0, seed=123))
    s = 128
    canvas = Image.new("RGB", (4 * 2 * s, 2 * (s + 14) * 2 + 20), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), f"step {step:,}", fill=(0, 0, 0))
    for k in range(len(prompts)):
        r, c = divmod(k, 8)
        x, y = c * s, 20 + r * (s + 14)
        canvas.paste(Image.fromarray(imgs[k]).resize((s, s), Image.LANCZOS), (x, y + 14))
        if k % 2 == 0:
            draw.text((x + 2, y + 1), prompts[k][11:40], fill=(0, 0, 0))
    canvas.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="Google Drive folder: checkpoints, status, previews")
    ap.add_argument("--local_dir", default="/content/run_local")
    ap.add_argument("--steps", type=int, default=500_000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=5000)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--txt_depth", type=int, default=2)
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--txt_len", type=int, default=40)
    ap.add_argument("--t_mean", type=float, default=0.4)
    ap.add_argument("--t_std", type=float, default=1.0)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--extra_frac", type=float, default=0.25, help="extra high-noise copies (part of the validated recipe)")
    ap.add_argument("--extra_tmin", type=float, default=0.5)
    ap.add_argument("--spec_first", type=float, default=1.0, help="caption-first rebalancing strength (Loom v2)")
    ap.add_argument("--ema", type=float, default=0.9999)
    ap.add_argument("--ckpt_minutes", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--device", default="cuda", help="cuda on Colab; cpu only for smoke tests")
    args = ap.parse_args()

    os.makedirs(args.run_dir, exist_ok=True)
    os.makedirs(args.local_dir, exist_ok=True)
    dev = torch.device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(args.seed)

    cfg = {k: getattr(args, k) for k in ("dim", "depth", "heads", "txt_depth", "patch", "txt_len")}
    cfg.update(data="celeba", vocab_size=len(celeba.vocabulary()))
    model = build_model(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95), fused=dev.type == "cuda")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))

    local_ckpt = os.path.join(args.local_dir, "ckpt.pt")
    drive_ckpt = os.path.join(args.run_dir, "ckpt.pt")
    step = 0
    src = newest_checkpoint([local_ckpt, drive_ckpt])
    if src:
        ck = torch.load(src, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print(f"resumed from {src} at step {step:,}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params {n_params / 1e6:.1f}M, starting at step {step:,} of {args.steps:,}", flush=True)
    if step >= args.steps:
        print("training already finished", flush=True)
        return

    fwd = model if args.no_compile else torch.compile(model)
    tok = Tokenizer(args.txt_len, celeba.vocabulary())
    # A different data seed per session, so a resumed run does not replay the same batches.
    loader = iter(DataLoader(Stream(args.batch, args.seed + step, "celeba", args.txt_len, spec_first=args.spec_first),
                             batch_size=None, num_workers=args.workers, persistent_workers=True, prefetch_factor=4))

    copier = {"thread": None}

    def save(final=False):
        if copier["thread"] is not None:
            copier["thread"].join()  # never overwrite the local file while it is being copied
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "step": step, "cfg": cfg, "args": vars(args)}
        tmp = local_ckpt + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, local_ckpt)

        def to_drive():
            dtmp = drive_ckpt + ".tmp"
            shutil.copyfile(local_ckpt, dtmp)
            os.replace(dtmp, drive_ckpt)
            if step % 100_000 == 0 or step >= args.steps:  # keep milestones
                shutil.copyfile(drive_ckpt, os.path.join(args.run_dir, f"ckpt_step{step}.pt"))

        if final:
            to_drive()
        else:
            copier["thread"] = threading.Thread(target=to_drive, daemon=True)
            copier["thread"].start()

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))

    def write_status(step, sec_per_step, state):
        status = {"state": state, "step": step, "total_steps": args.steps, "percent": 100.0 * step / args.steps,
                  "sec_per_step": sec_per_step, "eta_hours": (args.steps - step) * sec_per_step / 3600,
                  "last_checkpoint": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "session_hours": (time.time() - t_session) / 3600, "params_millions": n_params / 1e6}
        with open(os.path.join(args.run_dir, "status.json"), "w") as f:
            json.dump(status, f, indent=1)

    log = open(os.path.join(args.run_dir, "log.jsonl"), "a")
    B, k = args.batch, int(args.batch * args.extra_frac)
    t_session, t_last_ckpt = time.time(), time.time()
    window_t, window_steps, acc = time.time(), 0, 0.0
    sec_per_step = float("nan")
    while step < args.steps and not stop["flag"]:
        imgs, ids, mask, _, _ = (x.to(dev, non_blocking=True) for x in next(loader))
        x = imgs.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        drop = torch.rand(B, device=dev) < args.p_uncond
        ids = torch.where(drop[:, None], torch.zeros_like(ids), ids); ids[:, 0] = 1
        mask = torch.where(drop[:, None], torch.zeros_like(mask), mask); mask[:, 0] = True
        t = logit_normal(B, args.t_mean, args.t_std, dev)
        xs, ts, id_l, m_l, tgt = [interpolate(x, torch.randn_like(x), t)], [t], [ids], [mask], [x]
        keep = (~drop).nonzero().squeeze(1)[:k]
        if keep.numel():
            t_b = args.extra_tmin + (1 - args.extra_tmin) * torch.rand(keep.numel(), device=dev)
            xs.append(interpolate(x[keep], torch.randn_like(x[keep]), t_b)); ts.append(t_b)
            id_l.append(ids[keep]); m_l.append(mask[keep]); tgt.append(x[keep])
        tt = torch.cat(ts)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x_hat = fwd(torch.cat(xs), tt, torch.cat(id_l), torch.cat(m_l))
        loss = v_loss(x_hat, torch.cat(tgt), tt).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        step += 1
        ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
        acc += loss.item() if step % 10 == 0 else 0.0
        window_steps += 1

        if step % args.log_every == 0:
            now = time.time()
            sec_per_step = (now - window_t) / window_steps
            rec = {"step": step, "loss": acc / (args.log_every / 10), "lr": sched.get_last_lr()[0],
                   "sec_per_step": sec_per_step, "time": now}
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(f"step {step:,}/{args.steps:,}  loss {rec['loss']:.4f}  {sec_per_step:.3f} s/step  "
                  f"ETA {(args.steps - step) * sec_per_step / 3600:.1f} h", flush=True)
            window_t, window_steps, acc = now, 0, 0.0

        if time.time() - t_last_ckpt >= args.ckpt_minutes * 60:
            save()
            preview(ema, tok, dev, os.path.join(args.run_dir, "preview.png"), step)
            write_status(step, sec_per_step, "training")
            t_last_ckpt = time.time()

    save(final=True)
    preview(ema, tok, dev, os.path.join(args.run_dir, "preview.png"), step)
    write_status(step, sec_per_step, "finished" if step >= args.steps else "stopped")
    print("finished" if step >= args.steps else f"stopped at step {step:,} (checkpoint saved)", flush=True)


if __name__ == "__main__":
    main()
