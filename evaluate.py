"""Grade a trained ShapeWorld model under several guidance settings.

    .venv/bin/python evaluate.py --ckpt runs/loom/ckpt.pt

Every setting uses the same prompts and the same starting noise (paired comparison),
over several seeds. Writes metrics.json and a labelled sample grid next to the checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
from PIL import Image, ImageDraw

from loom.checker import evaluate as grade
from loom.data import ShapeWorld, Tokenizer, caption, eval_suite, negative_spec
from loom.flow import interpolate, sample, sample_flow_map, to_uint8, v_loss
from train import build_model

SETTINGS = {
    "no guidance": dict(w=1.0),
    "cfg w=2": dict(w=2.0),
    "cfg w=3": dict(w=3.0),
    "cfg w=3, interval": dict(w=3.0, interval=(0.1, 0.8)),
    "cfg w=3 + negatives 1.0": dict(w=3.0, w_neg=1.0),
    "cfg w=3 + negatives 2.0": dict(w=3.0, w_neg=2.0),
    # Guidance only on part of the trajectory (t = 1 is pure noise).
    "cfg w=3, skip high noise": dict(w=3.0, interval=(0.0, 0.7)),
    "cfg w=3, skip low noise": dict(w=3.0, interval=(0.3, 1.0)),
    # Second-order sampler at the same number of network calls as 50 Euler steps.
    "heun 25 steps, cfg w=3": dict(w=3.0, sampler="heun", steps=25),
    "heun 25 steps, cfg w=2": dict(w=2.0, sampler="heun", steps=25),
    # Autoguidance (needs --weak): guide away from a small, briefly trained model.
    "autoguidance w=2": dict(w_weak=2.0),
    "autoguidance w=3": dict(w_weak=3.0),
    "cfg w=2 + autoguidance w=2": dict(w=2.0, w_weak=2.0),
    "autoguidance w=1.5": dict(w_weak=1.5),
    "cfg w=1.5 + autoguidance w=1.5": dict(w=1.5, w_weak=1.5),
    "cfg w=2 + autoguidance w=1.5": dict(w=2.0, w_weak=1.5),
    "cfg w=2.5 + autoguidance w=1.5": dict(w=2.5, w_weak=1.5),
    # Resolution shift of the sampling schedule (SD3): more of the steps at high noise.
    "no guidance, shift 2": dict(w=1.0, shift=2.0),
    "cfg w=2, shift 1.5": dict(w=2.0, shift=1.5),
    "cfg w=2, shift 2": dict(w=2.0, shift=2.0),
    "cfg w=3, shift 2": dict(w=3.0, shift=2.0),
}


def load(ckpt_path, dev, flow_map=False):
    ck = torch.load(ckpt_path, map_location="cpu")
    model = build_model(ck["cfg"], flow_map=flow_map)
    missing, unexpected = model.load_state_dict(ck["ema"], strict=not flow_map)
    return model.to(dev).eval(), ck


def encode(model, tok, texts, dev):
    ids, mask = tok.encode(texts)
    ids, mask = torch.from_numpy(ids).to(dev), torch.from_numpy(mask).to(dev)
    with torch.no_grad():
        return model.encode_text(ids, mask), mask


def labelled_grid(images, captions, n=24, cols=6, scale=2):
    s = images.shape[1] * scale
    cell_h = s + 30
    rows = (n + cols - 1) // cols
    canvas = Image.new("RGB", (cols * s, rows * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i in range(min(n, len(images))):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(images[i]).resize((s, s), Image.NEAREST), (c * s, r * cell_h))
        words = captions[i].split()
        lines = [" ".join(words[: len(words) // 2]), " ".join(words[len(words) // 2:])] if len(captions[i]) > 22 else [captions[i]]
        for j, line in enumerate(lines):
            draw.text((c * s + 2, r * cell_h + s + 2 + 12 * j), line, fill=(0, 0, 0))
    return canvas


@torch.no_grad()
def caption_sensitivity(model, tok, dev, n=1024, seed=5):
    """Diffusion-classifier view: on fresh training-distribution images at high noise
    (t in [0.5, 1]), how often is the denoising loss lower under the true caption than
    under its hard negative, and by how much. Same noise for both captions."""
    imgs, caps, negs, _ = ShapeWorld(seed=10_000 + seed).sample(n)
    x = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
    g = torch.Generator(device="cpu").manual_seed(seed)
    t = (0.5 + 0.5 * torch.rand(n, generator=g)).to(dev)
    x_t = interpolate(x, torch.randn(x.shape, generator=g).to(dev), t)
    losses = []
    for texts in (caps, negs):
        ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode(texts))
        losses.append(torch.cat([v_loss(model(x_t[i:i + 256], t[i:i + 256], ids[i:i + 256], mask[i:i + 256]),
                                        x[i:i + 256], t[i:i + 256]) for i in range(0, n, 256)]))
    pos, neg = losses
    return {"prefers_true_caption": float((pos < neg).float().mean()), "median_neg_over_pos": float((neg / pos).median())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--n_neg", type=int, default=2)
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--w", type=float, default=3.0, help="guidance scale for flow-map students")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    is_fm = torch.load(args.ckpt, map_location="cpu").get("flow_map", False)
    model, ck = load(args.ckpt, dev, flow_map=is_fm)
    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval")
    os.makedirs(out_dir, exist_ok=True)

    tok = Tokenizer()
    suite = eval_suite()
    caps = [c for _, c, _ in suite]
    B = len(suite)
    txt, mask = encode(model, tok, caps, dev)
    null_txt, null_mask = encode(model, tok, [""] * B, dev)
    # Hard negatives a planner would emit: minimal edits of each prompt's structured meaning.
    rng = random.Random(99)
    negs = [caption(negative_spec(spec, rng, allow_heldout=True), rng) for _ in range(args.n_neg) for spec, _, _ in suite]
    neg_txt, neg_mask = encode(model, tok, negs, dev)

    results = {}
    if not is_fm:
        results["caption_sensitivity"] = caption_sensitivity(model, tok, dev)
        print("caption sensitivity", json.dumps(results["caption_sensitivity"]), flush=True)
    if is_fm:  # distilled student: one network call per step, guidance baked in
        args.settings = [f"flow map {n} step{'s' if n > 1 else ''} w={args.w:g}" for n in (1, 2, 4, 8)]
    for name in args.settings:
        per_seed = []
        for seed in range(args.seeds):
            if is_fm:
                n = int(name.split()[2])
                x = sample_flow_map(model, txt, mask, steps=n, w=args.w, seed=seed)
            else:
                x = sample(model, txt, mask, null_txt, null_mask, steps=args.steps, seed=seed,
                           neg_txt=neg_txt, neg_mask=neg_mask, n_neg=args.n_neg, **SETTINGS[name])
            imgs = to_uint8(x)
            per_seed.append(grade(imgs, suite))
            if seed == 0:
                tag = name.replace(" ", "_").replace(",", "").replace("=", "")
                labelled_grid(imgs[60:84], caps[60:84]).save(os.path.join(out_dir, f"pairs_{tag}.png"))
                labelled_grid(imgs[300:324], caps[300:324]).save(os.path.join(out_dir, f"heldout_{tag}.png"))
        keys = per_seed[0].keys()
        results[name] = {k: {"mean": float(np.mean([r[k] for r in per_seed])),
                             "std": float(np.std([r[k] for r in per_seed]))} for k in keys}
        print(name.ljust(26), "  ".join(f"{k} {results[name][k]['mean']:.3f}" for k in keys), flush=True)

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"ckpt": args.ckpt, "step": ck["step"], "seeds": args.seeds, "steps": args.steps,
                   "n_prompts": B, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
