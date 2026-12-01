"""Weft kill test (WEFT.md section 4): Loom baseline vs Weft on MultiShape.

    python weft_exp.py train --model loom  --run_dir runs/weft/loom
    python weft_exp.py train --model weft  --run_dir runs/weft/weft
    python weft_exp.py train --model units --run_dir runs/weft/units      # ablation: no routing
    python weft_exp.py train --model compose --run_dir runs/weft/compose  # baseline: Composable Diffusion
    python weft_exp.py eval  --run_dir runs/weft/weft
    python weft_exp.py compare --run_dirs runs/weft/loom runs/weft/weft

Training is plain fp32 (works on a Colab T4, the Mac, or a CPU), saves a resumable checkpoint every
--ckpt_minutes into --run_dir and resumes from it automatically, and writes status.json and
preview.png there for the notebook's monitor.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import shutil
import signal
import sys
import threading
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, IterableDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loom.checker import detect  # noqa: E402
from loom.data import COLORS  # noqa: E402
from loom.flow import interpolate, logit_normal, v_loss  # noqa: E402
from loom.model import Loom  # noqa: E402
from weft import multishape as ms  # noqa: E402
from weft.model import Weft  # noqa: E402

POOL = 32  # pointer pool size


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def build(kind, cfg):
    common = dict(img_res=64, patch=cfg["patch"], dim=cfg["dim"], depth=cfg["depth"], heads=cfg["heads"])
    if kind in ("loom", "compose"):  # compose: the Loom network, trained on one-object captions
        return Loom(len(ms.VOCAB), txt_len=ms.FULL_LEN, **common)
    return Weft(len(ms.VOCAB), mode=kind, pointer_pool=POOL, **common)


def make_cond(kind, scenes, rng, dev):
    if kind in ("loom", "compose"):
        ids, mask = ms.encode_full(scenes)
        return {"ids": torch.from_numpy(ids).to(dev), "mask": torch.from_numpy(mask).to(dev)}
    units, present, ptr = ms.encode_units(scenes, rng, POOL)
    return {"units": torch.from_numpy(units).to(dev), "present": torch.from_numpy(present).to(dev),
            "ptr": torch.from_numpy(ptr).to(dev)}


def predict(model, kind, x, t, cond, **kw):
    if kind in ("loom", "compose"):
        return model(x, t, cond["ids"], cond["mask"])
    return model(x, t, cond["units"], cond["present"], cond["ptr"], **kw)


def one_object_caption(units, present):
    """Composable Diffusion training caption: '<bos> a <colour> <shape>' for one random object of each scene."""
    B = units.shape[0]
    pick = torch.multinomial(present.float(), 1).squeeze(1)
    ids = torch.zeros(B, ms.FULL_LEN, dtype=torch.long, device=units.device)
    ids[:, 0] = ms.BOS
    ids[:, 1:1 + ms.UNIT_LEN] = units[torch.arange(B, device=units.device), pick]
    mask = torch.zeros(B, ms.FULL_LEN, dtype=torch.bool, device=units.device)
    mask[:, :1 + ms.UNIT_LEN] = True
    return {"ids": ids, "mask": mask}


def drop_caption(kind, cond, drop):
    """Caption dropout for classifier-free guidance: <bos> only (Loom) or no units (Weft)."""
    if kind in ("loom", "compose"):
        ids = torch.where(drop[:, None], torch.zeros_like(cond["ids"]), cond["ids"]); ids[:, 0] = ms.BOS
        mask = torch.where(drop[:, None], torch.zeros_like(cond["mask"]), cond["mask"]); mask[:, 0] = True
        return {"ids": ids, "mask": mask}
    return {**cond, "present": cond["present"] & ~drop[:, None]}


class Stream(IterableDataset):
    def __init__(self, batch, seed):
        self.batch, self.seed = batch, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        while True:
            yield tuple(torch.from_numpy(a) for a in ms.make_batch(rng, self.batch, POOL))


@torch.no_grad()
def generate(model, kind, scenes, dev, steps=50, w=3.0, seed=0, chunk=200, routing_t=0.6):
    """Euler sampling with classifier-free guidance. Returns uint8 images and, for Weft, the
    unit each image token is routed to (argmax over the last block, -1 = none) at t ~ routing_t.
    compose (Composable Diffusion, Liu et al. 2022): one pass per object plus one empty-caption pass,
    x_hat = x_null + w * sum_k (x_k - x_null)."""
    model.eval()
    rng = random.Random(seed)
    imgs, maps = [], []
    ts = torch.linspace(1.0, 0.0, steps + 1).tolist()
    k_route = min(range(steps), key=lambda i: abs(ts[i] - routing_t))
    for c0 in range(0, len(scenes), chunk):
        part = scenes[c0:c0 + chunk]
        n = len(part)
        cond = make_cond(kind, part, rng, dev)
        null = drop_caption(kind, cond, torch.ones(n, dtype=torch.bool, device=dev))
        if kind == "compose":
            own = torch.tensor([j for j, objs in enumerate(part) for _ in objs], device=dev)
            ids, mask = ms.encode_full([[]] * n + [[o] for objs in part for o in objs])
            cids, cmask = torch.from_numpy(ids).to(dev), torch.from_numpy(mask).to(dev)
        g = torch.Generator().manual_seed(seed * 100_003 + c0)
        x = torch.randn(n, 3, 64, 64, generator=g).to(dev)
        route = None
        for i in range(steps):
            t, s = ts[i], ts[i + 1]
            tt = torch.full((n,), t, device=dev)
            if kind == "compose":
                out = model(torch.cat([x, x[own]]), torch.cat([tt, tt[own]]), cids, cmask)
                xu = out[:n]
                xh = xu + w * torch.zeros_like(xu).index_add_(0, own, out[n:] - xu[own])
                x = xh if s == 0 else (s / t) * x + (1 - s / t) * xh
                continue
            if kind == "weft" and i == k_route:
                xc, rt = predict(model, kind, x, tt, cond, return_routing=True)
                gl = rt[-1]  # (n, N, K)
                best = gl.max(-1)
                route = torch.where(best.values > 0.3, best.indices, torch.full_like(best.indices, -1)).cpu()
            else:
                xc = predict(model, kind, x, tt, cond)
            if w != 1.0:
                xu = predict(model, kind, x, tt, null)
                xc = xu + w * (xc - xu)
            xh = xc
            x = xh if s == 0 else (s / t) * x + (1 - s / t) * xh
        imgs.append(((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy())
        if route is not None:
            maps.append(route.numpy())
    return np.concatenate(imgs), (np.concatenate(maps) if maps else None)


def grid(images, captions, routes=None, scenes=None, per_row=6, s=96):
    rows = math.ceil(len(images) / per_row)
    cell_h = s + 26 + (s if routes is not None else 0)
    canvas = Image.new("RGB", (per_row * s, rows * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for k, img in enumerate(images):
        r, c = divmod(k, per_row)
        x, y = c * s, r * cell_h
        cap = captions[k].replace(" and ", ", ").replace("a ", "")
        draw.text((x + 2, y + 1), cap[:22], fill=(0, 0, 0))
        draw.text((x + 2, y + 12), cap[22:44], fill=(0, 0, 0))
        canvas.paste(Image.fromarray(img).resize((s, s), Image.NEAREST), (x, y + 26))
        if routes is not None:  # each image token coloured by the colour of the object it is routed to
            G = int(math.sqrt(routes.shape[1]))
            m = np.zeros((G, G, 3), dtype=np.uint8)
            for idx, u in enumerate(routes[k]):
                if 0 <= u < len(scenes[k]):
                    m[idx // G, idx % G] = COLORS[scenes[k][u][0]]
            canvas.paste(Image.fromarray(m).resize((s, s), Image.NEAREST), (x, y + 26 + s))
    return canvas


PREVIEW = ms.test_suite(n_per_count=2, n_heldout=0, seed=99)


def preview(ema, kind, dev, path, step):
    scenes = [o for o, _ in PREVIEW]
    imgs, routes = generate(ema, kind, scenes, dev, steps=25, w=3.0, seed=7)
    caps = [ms.full_caption(o) for o in scenes]
    order = list(range(0, len(scenes), 2)) + list(range(1, len(scenes), 2))  # one row per seed, n = 1..6
    canvas = grid(imgs[order], [caps[i] for i in order], None if routes is None else routes[order],
                  [scenes[i] for i in order])
    ImageDraw.Draw(canvas).text((canvas.width - 90, 1), f"step {step:,}", fill=(200, 0, 0))
    canvas.save(path)


def newest_checkpoint(paths):
    best, best_step = None, -1
    for p in paths:
        if os.path.exists(p):
            try:
                step = torch.load(p, map_location="cpu", weights_only=False)["step"]
            except Exception as e:  # half-written file from a killed session
                print(f"skipping unreadable checkpoint {p}: {e}", flush=True)
                continue
            if step > best_step:
                best, best_step = p, step
    return best


def train(args):
    dev = pick_device(args.device)
    torch.manual_seed(args.seed)
    os.makedirs(args.run_dir, exist_ok=True)
    local_dir = args.local_dir or args.run_dir
    os.makedirs(local_dir, exist_ok=True)
    cfg = {"model": args.model, "dim": args.dim, "depth": args.depth, "heads": args.heads, "patch": args.patch}
    model = build(args.model, cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    decay = [p for p in model.parameters() if p.ndim >= 2]
    no_decay = [p for p in model.parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.01}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / args.steps)))))

    local_ckpt, drive_ckpt = os.path.join(local_dir, "ckpt.pt"), os.path.join(args.run_dir, "ckpt.pt")
    step = 0
    src = newest_checkpoint({local_ckpt, drive_ckpt})
    if src:
        ck = torch.load(src, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        step = ck["step"]
        print(f"resumed from {src} at step {step:,}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params / 1e6:.2f}M parameters, device {dev}, step {step:,} of {args.steps:,}", flush=True)
    with open(os.path.join(args.run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "params": n_params}, f, indent=1)
    if step >= args.steps:
        print("training already finished", flush=True)
        return

    fwd = torch.compile(model) if args.compile else model
    loader = iter(DataLoader(Stream(args.batch, args.seed + step), batch_size=None, num_workers=args.workers,
                             persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None))
    copier = {"thread": None}

    def save(final=False):
        if copier["thread"] is not None:
            copier["thread"].join()
        state = {"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                 "sched": sched.state_dict(), "step": step, "cfg": cfg}
        torch.save(state, local_ckpt + ".tmp")
        os.replace(local_ckpt + ".tmp", local_ckpt)
        if local_ckpt == drive_ckpt:
            return

        def to_drive():
            shutil.copyfile(local_ckpt, drive_ckpt + ".tmp")
            os.replace(drive_ckpt + ".tmp", drive_ckpt)

        if final:
            to_drive()
        else:
            copier["thread"] = threading.Thread(target=to_drive, daemon=True)
            copier["thread"].start()

    def status(state, sec_per_step, loss):
        with open(os.path.join(args.run_dir, "status.json"), "w") as f:
            json.dump({"model": args.model, "state": state, "step": step, "total_steps": args.steps,
                       "percent": round(100.0 * step / args.steps, 1), "loss": loss,
                       "sec_per_step": sec_per_step, "eta_minutes": round((args.steps - step) * sec_per_step / 60, 1),
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)

    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(flag=True))
    log = open(os.path.join(args.run_dir, "log.jsonl"), "a")
    t_ckpt = window_t = time.time()
    window_steps, acc, n_acc, sec_per_step, last_loss = 0, 0.0, 0, float("nan"), float("nan")
    while step < args.steps and not stop["flag"]:
        imgs, ids, mask, units, present, ptr = (a.to(dev, non_blocking=True) for a in next(loader))
        B = imgs.shape[0]
        x = imgs.permute(0, 3, 1, 2).float() / 127.5 - 1.0
        if args.model == "loom":
            cond = {"ids": ids, "mask": mask}
        elif args.model == "compose":
            cond = one_object_caption(units, present)
        else:
            cond = {"units": units, "present": present, "ptr": ptr}
        cond = drop_caption(args.model, cond, torch.rand(B, device=dev) < args.p_uncond)
        t = logit_normal(B, args.t_mean, args.t_std, dev)
        x_hat = predict(fwd, args.model, interpolate(x, torch.randn_like(x), t), t, cond)
        loss = v_loss(x_hat, x, t).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        step += 1
        with torch.no_grad():
            d = min(args.ema, (1 + step) / (10 + step))
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - d)
        if step % 10 == 0:
            acc += loss.item(); n_acc += 1
        window_steps += 1
        if step % args.log_every == 0:
            now = time.time()
            sec_per_step, last_loss = (now - window_t) / window_steps, acc / max(n_acc, 1)
            log.write(json.dumps({"step": step, "loss": last_loss, "lr": sched.get_last_lr()[0],
                                  "sec_per_step": sec_per_step}) + "\n"); log.flush()
            print(f"step {step:,}/{args.steps:,}  loss {last_loss:.4f}  {sec_per_step:.3f} s/step  "
                  f"ETA {(args.steps - step) * sec_per_step / 60:.0f} min", flush=True)
            window_t, window_steps, acc, n_acc = now, 0, 0.0, 0
        if time.time() - t_ckpt >= args.ckpt_minutes * 60:
            save()
            preview(ema, args.model, dev, os.path.join(args.run_dir, "preview.png"), step)
            status("training", sec_per_step, last_loss)
            t_ckpt = time.time()
    save(final=True)
    preview(ema, args.model, dev, os.path.join(args.run_dir, "preview.png"), step)
    status("finished" if step >= args.steps else "stopped", sec_per_step, last_loss)
    print("finished" if step >= args.steps else f"stopped at step {step:,} (checkpoint saved)", flush=True)


def routing_accuracy(objs, img, route):
    """Weft: for each requested object the checker finds, the share of its image tokens (at the routing step)
    routed to that object's own unit; averaged over found objects. nan if none is found."""
    G = int(round(math.sqrt(len(route))))
    p = img.shape[0] // G
    scores = []
    for d, pts in detect(img, return_pts=True):
        if (d.color, d.shape) in objs:  # objects in a MultiShape scene are distinct (colour, shape) pairs
            tok = np.unique((pts[:, 0] // p) * G + pts[:, 1] // p)
            scores.append(float(np.mean(route[tok] == objs.index((d.color, d.shape)))))
    return float(np.mean(scores)) if scores else float("nan")


def evaluate(args):
    dev = pick_device(args.device)
    ck = torch.load(os.path.join(args.run_dir, "ckpt.pt"), map_location="cpu", weights_only=False)
    kind = ck["cfg"]["model"]
    model = build(kind, ck["cfg"]).to(dev)
    model.load_state_dict(ck["ema"])
    suite = ms.test_suite(args.n_per_count, args.n_heldout)
    scenes = [o for o, _ in suite]
    splits = sorted({sp for _, sp in suite}, key=lambda s: (s == "heldout", s))
    results = {"model": kind, "step": ck["step"], "sample_steps": args.sample_steps, "seed": args.seed,
               "n_per_count": args.n_per_count, "n_heldout": args.n_heldout, "splits": [sp for _, sp in suite]}
    for w in args.ws:
        t0 = time.time()
        imgs, routes = generate(model, kind, scenes, dev, steps=args.sample_steps, w=w, seed=args.seed)
        rows = [ms.score_image(o, im) for o, im in zip(scenes, imgs)]
        res = {}
        for sp in splits:
            sel = [r for r, (_, s) in zip(rows, suite) if s == sp]
            n_obj = len(next(o for o, s in suite if s == sp)) if sp != "heldout" else None
            recall = float(np.mean([r["recall"] for r in sel]))
            res[sp] = {"prompt_acc": float(np.mean([r["correct"] for r in sel])), "object_recall": recall,
                       "extra_rate": float(np.mean([r["extra"] > 0 for r in sel])),
                       "swap_rate": float(np.mean([r["swap"] for r in sel]))}
            if n_obj:
                res[sp]["independent_errors_prediction"] = recall ** n_obj
        results[f"w={w:g}"] = res
        # per prompt, aligned with results["splits"]: correct, recall, extra objects, swap (for bootstrap CIs)
        results[f"per_prompt_w={w:g}"] = [[int(r["correct"]), round(r["recall"], 4), r["extra"], int(r["swap"])]
                                          for r in rows]
        if routes is not None:
            acc = [routing_accuracy(o, im, rt) for o, im, rt in zip(scenes, imgs, routes)]
            per_split = {sp: [a for a, (_, s) in zip(acc, suite) if s == sp and not math.isnan(a)] for sp in splits}
            results[f"routing_w={w:g}"] = {sp: float(np.mean(v)) if v else float("nan") for sp, v in per_split.items()}
        print(f"{kind} step {ck['step']:,}  w={w:g}  ({time.time() - t0:.0f} s)", flush=True)
        for sp in splits:
            r = res[sp]
            print(f"  {sp:8s} prompt {r['prompt_acc']:.3f}  objects {r['object_recall']:.3f}  "
                  f"extra {r['extra_rate']:.3f}  swap {r['swap_rate']:.3f}", flush=True)
        if w == args.ws[-1]:  # sample grid: 6 prompts per object count, plus held-out
            pick = [i for sp in splits for i in [j for j, (_, s) in enumerate(suite) if s == sp][:6]]
            grid(imgs[pick], [ms.full_caption(scenes[i]) for i in pick],
                 None if routes is None else routes[pick], [scenes[i] for i in pick]).save(
                os.path.join(args.run_dir, f"{args.eval_name[:-5]}_samples_w{w:g}.png"))
    with open(os.path.join(args.run_dir, args.eval_name), "w") as f:
        json.dump(results, f, indent=1)


def compare(args):
    runs = []
    for d in args.run_dirs:
        with open(os.path.join(d, "eval.json")) as f:
            runs.append(json.load(f))
    key = f"w={args.w:g}"
    names = [r["model"] for r in runs]
    lines = [f"Prompt-level accuracy at guidance {args.w:g} (object recall in brackets); training used 1-3 objects", "",
             "| Prompt | " + " | ".join(names) + " |", "|---" * (len(names) + 1) + "|"]
    for sp in runs[0][key]:
        label = f"{sp[1:]} objects" if sp.startswith("n") else "held-out pairs (2-3 objects)"
        cells = [f"{r[key][sp]['prompt_acc'] * 100:.1f}% ({r[key][sp]['object_recall'] * 100:.0f}%)" for r in runs]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    lines += ["", "Swap rate (right colours and shapes, wrong pairing) at 2-3 objects:"]
    for r in runs:
        lines.append(f"  {r['model']}: " + ", ".join(f"{sp} {r[key][sp]['swap_rate'] * 100:.1f}%" for sp in ("n2", "n3")))
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("train", "eval", "compare"))
    ap.add_argument("--model", choices=("loom", "weft", "units", "compose"), default="weft")
    ap.add_argument("--run_dir", default="runs/weft/weft")
    ap.add_argument("--local_dir", default="", help="fast local disk for checkpoints (copied to --run_dir)")
    ap.add_argument("--run_dirs", nargs="*", default=[])
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--sample_steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--patch", type=int, default=8)
    ap.add_argument("--t_mean", type=float, default=0.4)
    ap.add_argument("--t_std", type=float, default=1.0)
    ap.add_argument("--p_uncond", type=float, default=0.1)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ckpt_minutes", type=float, default=5.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--compile", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ws", type=float, nargs="*", default=[1.0, 3.0])
    ap.add_argument("--w", type=float, default=3.0, help="compare: which guidance to tabulate")
    ap.add_argument("--n_per_count", type=int, default=100)
    ap.add_argument("--n_heldout", type=int, default=100)
    ap.add_argument("--out", default="")
    ap.add_argument("--eval_name", default="eval.json", help="eval: results file in --run_dir (samples grid named to match)")
    args = ap.parse_args()
    if args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
