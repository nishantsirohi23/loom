"""Stage 1: train the Loom base flow model (x-prediction, v-loss) with the binding-margin loss.

    .venv/bin/python train.py --out runs/loom --bind 0.5
    .venv/bin/python train.py --out runs/baseline --bind 0      # ablation: no binding loss
    .venv/bin/python train.py --out runs/coco64 --data coco --bind 0 --txt_len 32 --resume   # see loom/coco.py

--resume continues from <out>/ckpt.pt (model, EMA, optimizer, LR schedule, step) if it exists.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from loom import celeba, coco
from loom.data import ShapeWorld, Tokenizer
from loom.flow import binding_margin_loss, interpolate, logit_normal, v_loss
from loom.model import Loom

CELEBA_DIR = "data/celeba"
COCO_DIR = "data/coco"


class Stream(IterableDataset):
    """Infinite batches of (images, caption ids/mask, hard-negative ids/mask)."""

    def __init__(self, batch, seed, data="shapes", txt_len=16, rebalance=0.0, spec_first=0.0,
                 data_dir=None, uncond_natural=0.0):
        self.batch, self.seed, self.data, self.txt_len = batch, seed, data, txt_len
        self.rebalance, self.spec_first = rebalance, spec_first
        self.data_dir = data_dir or (COCO_DIR if data == "coco" else CELEBA_DIR)
        self.uncond_natural = uncond_natural

    def __iter__(self):
        wi = get_worker_info()
        wseed = self.seed * 1000 + (wi.id if wi else 0)
        if self.data == "shapes":
            world = ShapeWorld(seed=wseed)
            tok = Tokenizer(self.txt_len)
            while True:
                imgs, caps, negs, _ = world.sample(self.batch)
                yield self._pack(imgs, caps, negs, tok)
        if self.data == "coco":
            images = np.load(os.path.join(self.data_dir, "train_images.npy"), mmap_mode="r")
            with open(os.path.join(self.data_dir, "train_captions.json")) as f:
                captions = json.load(f)
            tok = Tokenizer(self.txt_len, coco.vocabulary(self.data_dir))
            rng, nrng = random.Random(wseed), np.random.default_rng(wseed)
            while True:
                idx = np.sort(nrng.integers(0, len(images), self.batch))
                imgs = np.array(images[idx])
                caps = [rng.choice(captions[i]) for i in idx]  # one of the image's 5 captions
                # left-right flip, except when the caption says which side something is on
                sided = np.array([bool({"left", "right"} & set(c.split())) for c in caps])
                flip = (nrng.random(self.batch) < 0.5) & ~sided
                imgs[flip] = imgs[flip, :, ::-1]
                yield self._pack(imgs, caps, caps, tok)  # no hard negatives on COCO (--bind 0)
        images = np.load(os.path.join(self.data_dir, "train_images.npy"), mmap_mode="r")
        attrs = np.load(os.path.join(self.data_dir, "train_attrs.npy"))
        tok = Tokenizer(self.txt_len, celeba.vocabulary())
        rng, nrng = random.Random(wseed), np.random.default_rng(wseed)
        probs = celeba.balance_weights(attrs, self.rebalance) if self.rebalance > 0 else None
        spec = celeba.SpecFirstSampler(attrs, self.spec_first, seed=wseed) if self.spec_first > 0 else None
        while spec is not None:  # caption-first: choose the caption, then a matching image
            # v2.1: an empty-caption example shows a NATURALLY sampled image, so the no-caption branch
            # (which guidance is computed against) learns the real image mix, not the rebalanced one.
            draws = [(int(nrng.integers(len(images))), "", "") if nrng.random() < self.uncond_natural
                     else spec.sample() for _ in range(self.batch)]
            idx, caps, negs = zip(*draws)
            imgs = np.array(images[np.array(idx)])
            flip = nrng.random(self.batch) < 0.5
            imgs[flip] = imgs[flip, :, ::-1]
            yield self._pack(imgs, caps, negs, tok)
        while True:
            if probs is None:
                idx = np.sort(nrng.integers(0, len(images), self.batch))
            else:
                idx = np.sort(nrng.choice(len(images), self.batch, p=probs))
            imgs = np.array(images[idx])
            flip = nrng.random(self.batch) < 0.5  # faces are left-right symmetric; attributes unchanged
            imgs[flip] = imgs[flip, :, ::-1]
            caps, negs = zip(*(celeba.caption_pair(attrs[i], rng) for i in idx))
            yield self._pack(imgs, caps, negs, tok)

    @staticmethod
    def _pack(imgs, caps, negs, tok):
        ids, mask = tok.encode(caps)
        nids, nmask = tok.encode(negs)
        return (torch.from_numpy(np.ascontiguousarray(imgs)), torch.from_numpy(ids), torch.from_numpy(mask),
                torch.from_numpy(nids), torch.from_numpy(nmask))


def build_model(cfg, flow_map=False):
    return Loom(vocab_size=cfg.get("vocab_size", len(Tokenizer().itos)), img_res=cfg.get("img_res", 64), patch=cfg["patch"],
                dim=cfg["dim"], depth=cfg["depth"], heads=cfg["heads"], txt_depth=cfg["txt_depth"],
                txt_len=cfg.get("txt_len", 16), flow_map=flow_map)


@torch.no_grad()
def ema_update(ema, model, decay):
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1 - decay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", choices=("shapes", "celeba", "coco"), default="shapes")
    ap.add_argument("--txt_len", type=int, default=16)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--txt_depth", type=int, default=2)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--t_mean", type=float, default=0.4, help="logit-normal mean (t=1 is noise; >0 = noisier)")
    ap.add_argument("--t_std", type=float, default=1.0)
    ap.add_argument("--p_uncond", type=float, default=0.1, help="caption dropout for CFG")
    ap.add_argument("--bind", type=float, default=0.5, help="binding-margin loss weight (0 disables)")
    ap.add_argument("--bind_frac", type=float, default=0.25, help="fraction of batch given a hard negative")
    ap.add_argument("--bind_tmin", type=float, default=0.5, help="binding loss only for t >= this")
    ap.add_argument("--margin", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no_compile", action="store_true")
    ap.add_argument("--rebalance", type=float, default=0.0,
                    help="CelebA: sample images with weight (attribute-group size)^-alpha; 0 = natural")
    ap.add_argument("--data_dir", default=None, help="CelebA / COCO arrays folder (default data/celeba, data/coco)")
    ap.add_argument("--img_res", type=int, default=64)
    ap.add_argument("--uncond_natural", type=float, default=0.0,
                    help="v2.1: with caption-first sampling, this share of examples gets an empty caption and a "
                         "naturally sampled image (replaces --p_uncond dropout)")
    ap.add_argument("--spec_first", type=float, default=0.0,
                    help="CelebA: caption-first rebalancing with strength alpha (0 = off)")
    ap.add_argument("--keep_steps", type=int, nargs="*", default=[],
                    help="also save a separate checkpoint at these steps (ckpt_step<N>.pt)")
    ap.add_argument("--stop_at", type=int, default=0,
                    help="end training at this step, keeping the schedule of --steps (for like-for-like early comparisons)")
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--ckpt_every", type=int, default=2000)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/ckpt.pt if it exists")
    args = ap.parse_args()
    if args.data == "coco" and args.bind > 0:
        ap.error("COCO captions have no hard negatives: use --bind 0")

    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    cfg = {k: getattr(args, k) for k in ("dim", "depth", "heads", "txt_depth", "patch", "txt_len", "data", "img_res")}
    if args.data == "celeba":
        cfg["vocab_size"] = len(celeba.vocabulary())
    elif args.data == "coco":
        cfg["vocab_size"] = len(coco.vocabulary(args.data_dir or COCO_DIR))
    else:
        cfg["vocab_size"] = len(Tokenizer().itos)
    model = build_model(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M  device: {dev}", flush=True)
    fwd = model if args.no_compile else torch.compile(model)  # ~1.9x faster on MPS (fused elementwise ops)

    # AdamW, no weight decay on norms / gains / offsets (1-D params).
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))

    start, prev_sec = 0, 0.0
    ckpt_path = os.path.join(args.out, "ckpt.pt")
    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu")
        if "opt" not in ck:
            raise SystemExit(f"{ckpt_path} has no optimizer state (saved before --resume existed), cannot resume")
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        start, prev_sec = ck["step"], ck.get("sec", 0.0)
        print(f"resumed from {ckpt_path} at step {start:,}", flush=True)

    # seed + start: a resumed run draws fresh data instead of replaying the first batches
    loader = iter(DataLoader(Stream(args.batch, args.seed + start, args.data, args.txt_len, args.rebalance, args.spec_first,
                                    args.data_dir, args.uncond_natural), batch_size=None, num_workers=args.workers,
                             persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None))
    with open(os.path.join(args.out, "config.json"), "w") as f:
        json.dump({**vars(args), "params": n_params}, f, indent=2)
    log = open(os.path.join(args.out, "log.jsonl"), "a")

    B, k = args.batch, int(args.batch * args.bind_frac)
    t0 = time.time() - prev_sec
    acc = {"fm": 0.0, "bind": 0.0, "active": 0.0, "ratio": 0.0}
    for step in range(start + 1, args.steps + 1):
        imgs, ids, mask, nids, nmask = (x.to(dev, non_blocking=True) for x in next(loader))
        x = imgs.permute(0, 3, 1, 2).float() / 127.5 - 1.0

        # Caption dropout: an empty prompt is just [<bos>], the null condition for CFG.
        if args.uncond_natural > 0:  # the stream already emitted empty captions (with natural images)
            drop = mask.sum(1) <= 1
        else:
            drop = torch.rand(B, device=dev) < args.p_uncond
        ids = torch.where(drop[:, None], torch.zeros_like(ids), ids)
        ids[:, 0] = 1
        mask = torch.where(drop[:, None], torch.zeros_like(mask), mask)
        mask[:, 0] = True

        t = logit_normal(B, args.t_mean, args.t_std, dev)
        eps = torch.randn_like(x)
        xs, ts, id_l, m_l, tgt = [interpolate(x, eps, t)], [t], [ids], [mask], [x]

        # Extra high-noise copies of k captioned samples. With --bind > 0 each copy is also
        # run under its hard-negative caption; the baseline keeps the copies (same data and
        # timestep distribution) but skips the negative pass.
        keep = (~drop).nonzero().squeeze(1)[:k]
        kk = keep.numel()
        if kk:
            t_b = args.bind_tmin + (1 - args.bind_tmin) * torch.rand(kk, device=dev)
            x_b = interpolate(x[keep], torch.randn_like(x[keep]), t_b)
            xs.append(x_b); ts.append(t_b); id_l.append(ids[keep]); m_l.append(mask[keep]); tgt.append(x[keep])
            if args.bind > 0:
                xs.append(x_b); ts.append(t_b); id_l.append(nids[keep]); m_l.append(nmask[keep])

        x_hat = fwd(torch.cat(xs), torch.cat(ts), torch.cat(id_l), torch.cat(m_l))
        tt = torch.cat(ts)
        n_main = B + kk
        per = v_loss(x_hat[:n_main], torch.cat(tgt), tt[:n_main])
        loss_fm = per.mean()
        loss = loss_fm
        if args.bind > 0 and kk:
            l_neg = v_loss(x_hat[n_main:], x[keep], t_b)
            l_pos = per[B:]
            loss_bind = binding_margin_loss(l_pos, l_neg, args.margin)
            loss = loss + args.bind * loss_bind
            acc["bind"] += loss_bind.item()
            acc["active"] += (l_neg < l_pos * (1 + args.margin)).float().mean().item()
            acc["ratio"] += (l_neg / l_pos).mean().item()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_update(ema, model, min(args.ema, (1 + step) / (10 + step)))
        acc["fm"] += loss_fm.item()

        if step % args.log_every == 0:
            n = args.log_every
            rec = {"step": step, "fm": acc["fm"] / n, "bind": acc["bind"] / n, "bind_active": acc["active"] / n,
                   "neg_pos_ratio": acc["ratio"] / n, "grad_norm": float(gn), "lr": sched.get_last_lr()[0],
                   "sec": time.time() - t0}
            print(json.dumps({k2: (round(v, 4) if isinstance(v, float) else v) for k2, v in rec.items()}), flush=True)
            log.write(json.dumps(rec) + "\n"); log.flush()
            acc = {key: 0.0 for key in acc}
        if step % args.ckpt_every == 0 or step in (args.steps, args.stop_at) or step in args.keep_steps:
            state = {"model": model.state_dict(), "ema": ema.state_dict(), "cfg": cfg, "step": step}
            # optimizer + schedule for --resume; write then rename, so a crash never leaves a half-written ckpt.pt
            torch.save({**state, "opt": opt.state_dict(), "sched": sched.state_dict(), "sec": time.time() - t0},
                       ckpt_path + ".tmp")
            os.replace(ckpt_path + ".tmp", ckpt_path)
            if step in args.keep_steps:
                torch.save(state, os.path.join(args.out, f"ckpt_step{step}.pt"))
        if step == args.stop_at:
            break
    print(f"done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
