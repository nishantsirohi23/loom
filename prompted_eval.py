"""Prompted FID and copy check for a CelebA Loom model.

    python prompted_eval.py --ckpt RUN/ckpt.pt --out RUN/eval

Prompted FID (the COCO-FID-30K procedure, applied to CelebA):
  every held-out test photo gets its own caption (from its attributes); the model generates one
  face per caption at each guidance strength; FID compares the generated set with those exact real
  photos (standard Inception features). It measures realism and variety *under prompts*.
  The same generated faces are also scored for prompt-following by the attribute judge (if trained).
Copy check:
  for generated faces and for held-out real photos, the distance to the most similar training photo
  (or its mirror image). Generated faces that sit closer to a training photo than 99% of real
  held-out photos do are flagged; about 1% or less means no sign of memorisation.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image, ImageDraw
from pytorch_fid.inception import InceptionV3

from eval_celeba import FACETS, facet_correct, frechet, load_judge, predict
from evaluate import load
from loom import celeba
from loom.data import Tokenizer
from loom.flow import sample, to_uint8

D = "data/celeba"
ORDER = ["hair", "glasses", "hat", "beard"]


@torch.no_grad()
def inception_feats(inception, u8, dev, bs):
    out = []
    for i in range(0, len(u8), bs):
        x = torch.from_numpy(np.ascontiguousarray(u8[i:i + bs])).to(dev).permute(0, 3, 1, 2).float() / 255.0
        out.append(inception(x)[0].flatten(1).cpu().double())
    return torch.cat(out).numpy()


def fid(a, b):
    # Our own Frechet distance (eigendecomposition, float64): pytorch-fid's version calls
    # scipy.linalg.sqrtm(..., disp=False), which recent SciPy releases no longer accept.
    return frechet(a, b)


@torch.no_grad()
def nearest_train(imgs, train, dev, chunk=16384):
    """Per-pixel mean squared distance to the closest training photo or its mirror; index of it."""
    q = torch.from_numpy(np.ascontiguousarray(imgs)).to(dev).float().div(255.0).flatten(1)
    qf = torch.from_numpy(np.ascontiguousarray(imgs[:, :, ::-1])).to(dev).float().div(255.0).flatten(1)
    best = torch.full((len(q),), float("inf"), device=dev)
    arg = torch.zeros(len(q), dtype=torch.long, device=dev)
    for s in range(0, len(train), chunk):
        X = torch.from_numpy(np.ascontiguousarray(train[s:s + chunk])).to(dev).float().div(255.0).flatten(1)
        xx = (X * X).sum(1)
        for v in (q, qf):
            d = (v * v).sum(1, keepdim=True) + xx[None] - 2 * v @ X.T
            m, j = d.min(1)
            upd = m < best
            best[upd], arg[upd] = m[upd], s + j[upd]
    return (best / q.shape[1]).cpu().numpy(), arg.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=0, help="number of held-out photos / captions (0 = all test photos)")
    ap.add_argument("--ws", type=float, nargs="+", default=[1.0, 2.0, 3.0])
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=500, help="generation batch")
    ap.add_argument("--inc_batch", type=int, default=250, help="Inception batch (lower it if memory runs out)")
    ap.add_argument("--copy_n", type=int, default=2000)
    ap.add_argument("--copy_w", type=float, default=2.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    model, ck = load(args.ckpt, dev)
    tok = Tokenizer(ck["cfg"]["txt_len"], celeba.vocabulary())
    te_x = np.load(os.path.join(D, "test_images.npy"))
    te_a = np.load(os.path.join(D, "test_attrs.npy"))
    n = args.n or len(te_x)
    te_x, te_a = te_x[:n], te_a[:n]
    descs = [celeba.describe(a) for a in te_a]
    caps = [celeba.render(d, {f for f in FACETS if f in d}, ORDER, "a photo of") for d in descs]
    judge = load_judge(dev) if os.path.exists(os.path.join(D, "judge.pt")) else None
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    real = inception_feats(inception, te_x, dev, args.inc_batch)
    print(f"{n:,} held-out photos and their captions; example: '{caps[0]}'", flush=True)

    def generate(idx, w, seed):
        ids, mask = (torch.from_numpy(z).to(dev) for z in tok.encode([caps[i] for i in idx]))
        nids, nmask = (torch.from_numpy(z).to(dev) for z in tok.encode([""] * len(idx)))
        with torch.no_grad():
            txt, null = model.encode_text(ids, mask), model.encode_text(nids, nmask)
        return to_uint8(sample(model, txt, mask, null, nmask, steps=args.steps, w=w, seed=seed))

    results = {"n": n, "steps": args.steps, "prompted": {}}
    for w in args.ws:
        t0 = time.time()
        feats, correct = [], []
        for b, s in enumerate(range(0, n, args.batch)):
            idx = list(range(s, min(n, s + args.batch)))
            imgs = generate(idx, w, seed=1000 + b)
            feats.append(inception_feats(inception, imgs, dev, args.inc_batch))
            if judge is not None:
                lg, _ = predict(judge, imgs, dev)
                correct += [all(facet_correct(descs[i], l).values()) for i, l in zip(idx, lg)]
        r = {"prompted_fid": fid(np.concatenate(feats), real)}
        if correct:
            r["all_attributes_correct"] = float(np.mean(correct))
        results["prompted"][f"w={w:g}"] = r
        print(f"guidance w={w:g}: prompted FID {r['prompted_fid']:.2f}"
              + (f" | all attributes correct {r['all_attributes_correct']:.1%}" if correct else "")
              + f"   ({(time.time() - t0) / 60:.1f} min)", flush=True)

    # Copy check
    train = np.load(os.path.join(D, "train_images.npy"), mmap_mode="r")
    m = min(args.copy_n, n)
    gen = np.concatenate([generate(list(range(s, min(m, s + args.batch))), args.copy_w, seed=5000 + s)
                          for s in range(0, m, args.batch)])
    d_gen, j_gen = nearest_train(gen, train, dev)
    d_real, _ = nearest_train(te_x[:m], train, dev)
    thr = float(np.quantile(d_real, 0.01))
    results["copy_check"] = {"generated_median_distance": float(np.median(d_gen)),
                             "held_out_real_median_distance": float(np.median(d_real)),
                             "threshold_1st_percentile_of_real": thr,
                             "near_copy_rate": float((d_gen < thr).mean())}
    cc = results["copy_check"]
    print(f"copy check ({m:,} prompted faces at w={args.copy_w:g}): median distance to the closest training photo "
          f"{cc['generated_median_distance']:.4f} vs {cc['held_out_real_median_distance']:.4f} for real held-out photos; "
          f"near-copies {cc['near_copy_rate']:.1%} (about 1% expected by chance)", flush=True)

    # The 6 generated faces closest to a training photo, each above its closest training photo
    order = np.argsort(d_gen)[:6]
    S = 128
    canvas = Image.new("RGB", (6 * S, 2 * S + 30), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 2), "6 generated faces closest to any training photo (top) and that training photo (bottom)", fill="black")
    for k, i in enumerate(order):
        canvas.paste(Image.fromarray(gen[i]).resize((S, S), Image.LANCZOS), (k * S, 16))
        canvas.paste(Image.fromarray(np.asarray(train[j_gen[i]])).resize((S, S), Image.LANCZOS), (k * S, 16 + S))
        draw.text((k * S + 3, 16 + 2 * S), f"{d_gen[i]:.4f}", fill="black")
    canvas.save(os.path.join(args.out, "copy_check_closest.png"))
    with open(os.path.join(args.out, "prompted_eval.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("saved", os.path.join(args.out, "prompted_eval.json"), "and copy_check_closest.png", flush=True)


if __name__ == "__main__":
    main()
