"""Standard FID (Inception-v3, pytorch-fid weights) for CelebA 64x64 models.

    .venv/bin/python fid_celeba.py --ckpts runs/celeba/ckpt.pt runs/celeba_long/ckpt.pt --n 50000

Reference statistics come from our preprocessed CelebA training set (148x148 centre crop,
resized to 64x64). Generated images are unconditional (empty caption, no guidance), which is
what published CelebA-64 FIDs measure. Also reports real test photos vs the training set
(the floor for this protocol at that sample size).
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from pytorch_fid.inception import InceptionV3

from evaluate import load
from loom import celeba
from loom.data import Tokenizer
from loom.flow import sample

D = "data/celeba"


@torch.no_grad()
def activations(inception, batches, dev):
    feats = []
    for x in batches:  # x: float tensor (B, 3, 64, 64) in [0, 1]
        feats.append(inception(x.to(dev))[0].squeeze(-1).squeeze(-1).cpu().double())
    return torch.cat(feats).numpy()


def stats(a):
    return a.mean(0), np.cov(a, rowvar=False)


def calculate_frechet_distance(mu1, s1, mu2, s2):
    """FID between two Gaussians. Same formula as pytorch-fid, computed by eigendecomposition
    (pytorch-fid's own version breaks on recent SciPy: sqrtm no longer accepts disp=)."""
    w, v = np.linalg.eigh(s1)
    r1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    w2 = np.linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(w2, 0, None)).sum())


def real_batches(u8, bs=100):
    for i in range(0, len(u8), bs):
        yield torch.from_numpy(np.ascontiguousarray(u8[i:i + bs])).permute(0, 3, 1, 2).float() / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=50000)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--out", default="runs/fid_celeba.json")
    ap.add_argument("--ref_n", type=int, default=0, help="reference statistics from the first N training images "
                    "(0 = all; the papers used 50000)")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()

    ref_path = os.path.join(D, f"fid_ref_train{args.ref_n or 'all'}.npz")
    if not os.path.exists(ref_path):
        train = np.load(os.path.join(D, "train_images.npy"), mmap_mode="r")
        if args.ref_n:
            train = train[: args.ref_n]
        mu, sigma = stats(activations(inception, real_batches(train), dev))
        np.savez(ref_path, mu=mu, sigma=sigma)
    ref = np.load(ref_path)
    results = {}
    test = np.load(os.path.join(D, "test_images.npy"))
    mu_t, sig_t = stats(activations(inception, real_batches(test), dev))
    results["real test photos (19,867) vs train"] = calculate_frechet_distance(mu_t, sig_t, ref["mu"], ref["sigma"])
    print(json.dumps(results), flush=True)

    tok = Tokenizer(40, celeba.vocabulary())
    for ck in args.ckpts:
        model, info = load(ck, dev)
        ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode([""] * args.batch))
        with torch.no_grad():
            txt = model.encode_text(ids, mask)
        fwd = torch.compile(model)

        def gen():
            for k in range(args.n // args.batch):
                x = sample(fwd, txt, mask, txt, mask, steps=args.steps, w=1.0, seed=10_000 + k)
                yield ((x.clamp(-1, 1) + 1) / 2).cpu()

        t0 = time.time()
        mu, sigma = stats(activations(inception, gen(), dev))
        name = f"{ck} (step {info['step']}, {args.n} samples, {args.steps} Euler steps, unconditional)"
        results[name] = calculate_frechet_distance(mu, sigma, ref["mu"], ref["sigma"])
        print(json.dumps({name: round(results[name], 3), "minutes": round((time.time() - t0) / 60, 1)}), flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
