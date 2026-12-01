"""Caption-sampled FID for a prompt-driven model.

    python caption_fid.py --ckpt RUN/ckpt.pt --n 50000

A fair "random faces" FID for a model trained mainly with captions: instead of the empty prompt
(the weakly trained unconditional branch), each sample is generated from a random real caption
drawn in natural proportions (a random training photo's attributes, with the same mention plan the
natural captioning uses), at guidance w = 1. If the model matches p(image | caption) for every
caption, this mixture reproduces the natural image distribution, so it is compared with the same
50,000-photo reference statistics as fid_celeba.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch
from pytorch_fid.inception import InceptionV3

from evaluate import load
from fid_celeba import activations, calculate_frechet_distance, real_batches, stats
from loom import celeba
from loom.data import Tokenizer
from loom.flow import sample

D = "data/celeba"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--w", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--inc_batch", type=int, default=250)
    ap.add_argument("--ref_n", type=int, default=50000)
    ap.add_argument("--out", default="runs/caption_fid.json")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()

    ref_path = os.path.join(D, f"fid_ref_train{args.ref_n or 'all'}.npz")
    if not os.path.exists(ref_path):  # same reference as fid_celeba.py; reused if it already exists
        train = np.load(os.path.join(D, "train_images.npy"), mmap_mode="r")
        if args.ref_n:
            train = train[: args.ref_n]
        mu, sigma = stats(activations(inception, real_batches(train, args.inc_batch), dev))
        np.savez(ref_path, mu=mu, sigma=sigma)
    ref = np.load(ref_path)

    attrs = np.load(os.path.join(D, "train_attrs.npy"))
    rng = random.Random(0)
    caps = []
    for i in np.random.default_rng(0).integers(0, len(attrs), args.n):
        desc = celeba.describe(attrs[i])
        mentioned, order, opener = celeba.mention_plan(desc, rng)
        caps.append(celeba.render(desc, mentioned, order, opener))
    print("example captions:", caps[:3], flush=True)

    model, ck = load(args.ckpt, dev)
    tok = Tokenizer(ck["cfg"]["txt_len"], celeba.vocabulary())

    def gen():
        for b, s in enumerate(range(0, args.n, args.batch)):
            batch = caps[s:s + args.batch]
            ids, mask = (torch.from_numpy(z).to(dev) for z in tok.encode(batch))
            nids, nmask = (torch.from_numpy(z).to(dev) for z in tok.encode([""] * len(batch)))
            with torch.no_grad():
                txt, null = model.encode_text(ids, mask), model.encode_text(nids, nmask)
            x = sample(model, txt, mask, null, nmask, steps=args.steps, w=args.w, seed=20_000 + b)
            x = ((x.clamp(-1, 1) + 1) / 2).cpu()
            for k in range(0, len(x), args.inc_batch):
                yield x[k:k + args.inc_batch]

    t0 = time.time()
    mu, sigma = stats(activations(inception, gen(), dev))
    score = calculate_frechet_distance(mu, sigma, ref["mu"], ref["sigma"])
    res = {"ckpt": args.ckpt, "step": ck["step"], "n": args.n, "steps": args.steps, "w": args.w,
           "caption_sampled_fid": score, "minutes": (time.time() - t0) / 60}
    print(json.dumps(res), flush=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
