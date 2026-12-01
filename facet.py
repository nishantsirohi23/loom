"""FACET parts 2-3 on a trained CelebA model: decision windows + windowed per-facet guidance.

    .venv/bin/python facet.py --ckpt runs/celeba_long/ckpt.pt

Part 2  For each facet f, measure how much flipping f changes the model's step at each noise
        level:  E_f(t) = RMS( x_hat(x_t, t, c) - x_hat(x_t, t, flip_f(c)) ) / t
        (the per-unit-time change of the trajectory). The window W_f is where E_f(t) is at
        least half its maximum.
Part 3  x_hat = x_c + (w_base - 1)(x_c - x_null) + sum_f 1[t in W_f] w_f (x_c - x_flip_f)
        compared against the plain CFG curve on the same model, prompts and noise.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch

from eval_celeba import FACETS, adherence, build_suite, frechet, load_judge, predict
from evaluate import load
from loom import celeba
from loom.data import Tokenizer
from loom.flow import interpolate, sample, step, to_uint8

ORDER = ["hair", "glasses", "hat", "beard"]
T_GRID = [round(0.05 * k, 2) for k in range(1, 21)]  # 0.05 .. 1.00


def flip_caption(desc, f, rng):
    mentioned = {x for x in FACETS if x in desc}
    return celeba.render(celeba.flip(desc, f, rng), mentioned, ORDER, "a photo of")


@torch.no_grad()
def run_chunks(model, x, t, txt, mask, chunk=1000):
    out = []
    for i in range(0, x.shape[0], chunk):
        out.append(model(x[i:i + chunk], t[i:i + chunk], mask=mask[i:i + chunk], txt=txt[i:i + chunk]).float())
    return torch.cat(out)


class Prompts:
    """Encoded captions, null captions and one flipped caption per stated facet."""

    def __init__(self, model, tok, suite, dev, seed=0):
        rng = random.Random(seed)
        self.B = len(suite)
        self.dev = dev

        def enc(texts):
            ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode(texts))
            return model.encode_text(ids, mask), mask

        with torch.no_grad():
            self.txt, self.mask = enc([c for _, _, c in suite])
            self.null_txt, self.null_mask = enc([""] * self.B)
            self.flips = {}  # facet -> (indices, txt, mask)
            for f in FACETS:
                idx = [i for i, (_, desc, _) in enumerate(suite) if f in desc]
                if idx:
                    t_, m_ = enc([flip_caption(suite[i][1], f, rng) for i in idx])
                    self.flips[f] = (torch.tensor(idx, device=dev), t_, m_)


@torch.no_grad()
def measure_windows(model, P, x0, n_probe=128, seed=0):
    g = torch.Generator().manual_seed(seed)
    curves = {f: [] for f in P.flips}
    for t_val in T_GRID:
        eps = torch.randn(x0[:n_probe].shape, generator=g).to(P.dev)
        t = torch.full((n_probe,), t_val, device=P.dev)
        x_t = interpolate(x0[:n_probe], eps, t)
        x_c = run_chunks(model, x_t, t, P.txt[:n_probe], P.mask[:n_probe])
        for f, (idx, ft, fm) in P.flips.items():
            sel = idx[idx < n_probe]
            if len(sel) == 0:
                continue
            j = torch.arange(len(idx), device=P.dev)[idx < n_probe]
            x_f = run_chunks(model, x_t[sel], t[: len(sel)], ft[j], fm[j])
            rms = ((x_c[sel] - x_f) ** 2).mean().sqrt().item()
            curves[f].append(rms / t_val)
    windows = {}
    for f, e in curves.items():
        e = np.array(e)
        on = [T_GRID[i] for i in range(len(T_GRID)) if e[i] >= 0.5 * e.max()]
        windows[f] = (min(on) - 0.025, max(on) + 0.025)
    return curves, windows


@torch.no_grad()
def facet_sample(model, P, windows, w_base=1.5, w_f=1.0, steps=50, seed=0, use_windows=True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, dev = P.B, P.dev
    x = torch.randn(B, 3, model.img_res, model.img_res, generator=g).to(dev)
    ts = torch.linspace(1.0, 0.0, steps + 1).tolist()
    for i in range(steps):
        t_val = ts[i]
        t = torch.full((B,), t_val, device=dev)
        s = torch.full((B,), ts[i + 1], device=dev)
        xs, tx, mk, parts = [x], [P.txt], [P.mask], []
        if w_base != 1.0:
            xs.append(x); tx.append(P.null_txt); mk.append(P.null_mask); parts.append(("null", None))
        for f, (idx, ft, fm) in P.flips.items():
            lo, hi = windows[f]
            if (not use_windows) or lo <= t_val <= hi:
                xs.append(x[idx]); tx.append(ft); mk.append(fm); parts.append((f, idx))
        xa = torch.cat(xs)
        out = run_chunks(model, xa, torch.full((xa.shape[0],), t_val, device=dev), torch.cat(tx), torch.cat(mk))
        x_c = out[:B]
        x_hat = x_c.clone()
        k = B
        for name, idx in parts:
            if name == "null":
                x_hat += (w_base - 1.0) * (x_c - out[k:k + B]); k += B
            else:
                n = len(idx)
                x_hat[idx] += w_f * (x_c[idx] - out[k:k + n]); k += n
        x = step(x, x_hat, t, s)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model, ck = load(args.ckpt, dev)
    tok = Tokenizer(ck["cfg"]["txt_len"], celeba.vocabulary())
    judge = load_judge(dev)
    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval")
    os.makedirs(out_dir, exist_ok=True)

    suite = build_suite()
    P = Prompts(model, tok, suite, dev)
    te = np.load("data/celeba/test_images.npy")
    x0 = torch.from_numpy(te[[i for i, _, _ in suite]]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1

    # ---- Part 2: decision windows
    curves, windows = measure_windows(model, P, x0)
    print("decision curves  E_f(t) = RMS change of x_hat / t   (t = " + " ".join(f"{t:.2f}" for t in T_GRID) + ")")
    for f, e in curves.items():
        peak = max(e)
        bar = "".join("#" if v >= 0.5 * peak else ("+" if v >= 0.25 * peak else ".") for v in e)
        print(f"  {f:10s} {bar}   window t in [{windows[f][0]:.3f}, {windows[f][1]:.3f}]", flush=True)

    # ---- Part 3: compare against the CFG curve on the same prompts and noise
    _, ref_feats = predict(judge, te[:5000], dev)
    caps_null = (P.null_txt, P.null_mask)
    settings = [("cfg w=1.5", "cfg", dict(w=1.5)), ("cfg w=2.5", "cfg", dict(w=2.5)),
                ("FACET base 1.5, facet 1.0", "facet", dict(w_base=1.5, w_f=1.0)),
                ("FACET base 1.5, facet 2.0", "facet", dict(w_base=1.5, w_f=2.0)),
                ("FACET base 1.0, facet 2.0", "facet", dict(w_base=1.0, w_f=2.0)),
                ("ablation: base 1.5, facet 1.0, NO windows", "facet", dict(w_base=1.5, w_f=1.0, use_windows=False))]
    results = {"windows": windows, "curves": curves}
    for name, kind, kw in settings:
        logits, feats = [], []
        for seed in range(args.seeds):
            if kind == "cfg":
                x = sample(model, P.txt, P.mask, *caps_null, steps=50, seed=seed, **kw)
            else:
                x = facet_sample(model, P, windows, seed=seed, **kw)
            lg, ft = predict(judge, to_uint8(x), dev)
            logits.append(lg); feats.append(ft)
        res = [adherence(suite, lg) for lg in logits]
        r = {k: float(np.mean([q[k] for q in res])) for k in res[0]}
        r["fd_judge"] = frechet(np.concatenate(feats), ref_feats)
        results[name] = r
        print(f"{name:44s} all facets {r['all_facets']:.3f}  hat asked {r['hat_when_asked']:.3f}  "
              f"glasses asked {r['glasses_when_asked']:.3f}  distance {r['fd_judge']:.2f}", flush=True)
    with open(os.path.join(out_dir, "facet_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
