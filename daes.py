"""Data-Anchored Early Steps (DAES): use the exact caption-conditional data average for the
noisy steps of sampling, hand off to the network when too few training images still contribute.

    .venv/bin/python daes.py premise --ckpt runs/celeba_long/ckpt.pt
    .venv/bin/python daes.py test    --ckpt runs/celeba_long/ckpt.pt

Empirical posterior mean for caption c at noise level t (x_t = (1-t) x + t eps):
    w_i proportional to exp(-|| x_t - (1-t) x_i ||^2 / (2 t^2))   over training images i matching c
                                                                  (and their mirror images)
    x_hat_data = sum_i w_i x_i,          ESS = 1 / sum_i w_i^2   (effective number of images)
While ESS >= E_min the sampler steps with x_hat_data; once ESS drops below E_min (too few images,
risk of copying one) that sample switches to the network for the rest of the trajectory.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from eval_celeba import FACETS, RARE, adherence, build_suite, frechet, load_judge, partial_correct, predict, showcase_grid
from evaluate import load
from facet import Prompts
from loom import celeba
from loom.data import Tokenizer
from loom.flow import guided_prediction, interpolate, step, to_uint8

D = "data/celeba"


class DataBank:
    """Training images on the GPU, flattened, plus per-image structured descriptions."""

    def __init__(self, dev):
        imgs = np.load(os.path.join(D, "train_images.npy"))
        self.X = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float().div_(127.5).sub_(1.0)
        self.N = self.X.shape[0]
        self.X = self.X.reshape(self.N, -1)
        self.sq = (self.X ** 2).sum(1)
        attrs = np.load(os.path.join(D, "train_attrs.npy"))
        self.descs = [celeba.describe(a) for a in attrs]
        self.dev = dev

    def match_mask(self, descs):
        """(B, N) bool: training image i satisfies every facet stated in prompt b."""
        cols = {}
        keys = sorted({k for d in descs for k in d})
        for k in keys:
            cols[k] = np.array([d.get(k, None) for d in self.descs], dtype=object)
        M = np.ones((len(descs), self.N), dtype=bool)
        for b, d in enumerate(descs):
            for k, v in d.items():
                M[b] &= cols[k] == v
        return torch.from_numpy(M).to(self.dev)

    @torch.no_grad()
    def posterior(self, x_t, t, M, chunk=125):
        """Empirical posterior mean and ESS. x_t: (B, 3, H, W); M: (B, N) bool."""
        B = x_t.shape[0]
        a = 1.0 - t
        outs, esss = [], []
        for i in range(0, B, chunk):
            xt = x_t[i:i + chunk]
            m = M[i:i + chunk]
            views = [xt.reshape(len(xt), -1), xt.flip(3).reshape(len(xt), -1)]  # mirror = flipped query
            logits = []
            for v in views:
                d2 = (v ** 2).sum(1, keepdim=True) + a * a * self.sq[None] - 2 * a * (v @ self.X.T)
                lg = -d2 / (2 * t * t)
                logits.append(lg.masked_fill(~m, float("-inf")))
            lg = torch.cat(logits, 1)
            w = torch.softmax(lg, 1)
            w = torch.nan_to_num(w, nan=0.0)
            mean = w[:, :self.N] @ self.X
            mean_flip = (w[:, self.N:] @ self.X).reshape(len(xt), 3, 64, 64).flip(3).reshape(len(xt), -1)
            outs.append((mean + mean_flip).reshape(len(xt), 3, 64, 64))
            esss.append(1.0 / (w ** 2).sum(1).clamp(min=1e-12))
        return torch.cat(outs), torch.cat(esss)

    @torch.no_grad()
    def nn_dist(self, imgs, chunk=250):
        """Per-pixel mean squared distance to the nearest training image (or its mirror)."""
        x = torch.from_numpy(np.ascontiguousarray(imgs)).to(self.dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        out = []
        for i in range(0, len(x), chunk):
            best = None
            for v in (x[i:i + chunk], x[i:i + chunk].flip(3)):
                v = v.reshape(len(v), -1)
                d2 = (v ** 2).sum(1, keepdim=True) + self.sq[None] - 2 * (v @ self.X.T)
                m = d2.min(1).values
                best = m if best is None else torch.minimum(best, m)
            out.append(best / self.X.shape[1])
        return torch.cat(out).cpu().numpy()


@torch.no_grad()
def daes_sample(model, P, bank, M, e_min=32, w_after=1.0, t_floor=0.5, min_matches=8, steps=50, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    B, dev = P.B, P.dev
    x = torch.randn(B, 3, model.img_res, model.img_res, generator=g).to(dev)
    active = M.sum(1) >= min_matches
    anchored_steps = torch.zeros(B, device=dev)
    ts = torch.linspace(1.0, 0.0, steps + 1).tolist()
    for i in range(steps):
        t_val = ts[i]
        t = torch.full((B,), t_val, device=dev)
        s = torch.full((B,), ts[i + 1], device=dev)
        x_hat = guided_prediction(model, x, t, P.txt, P.mask, P.null_txt, P.null_mask, w=w_after)
        if active.any() and t_val >= t_floor:
            idx = active.nonzero().squeeze(1)
            xd, ess = bank.posterior(x[idx], t_val, M[idx])
            keep = ess >= e_min
            use = idx[keep]
            x_hat[use] = xd[keep]
            anchored_steps[use] += 1
            active[idx[~keep]] = False
        x = step(x, x_hat, t, s)
    return x, anchored_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("premise", "test"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seeds", type=int, default=2)
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model, ck = load(args.ckpt, dev)
    tok = Tokenizer(ck["cfg"]["txt_len"], celeba.vocabulary())
    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval")
    bank = DataBank(dev)
    suite = build_suite()
    P = Prompts(model, tok, suite, dev)
    M = bank.match_mask([d for _, d, _ in suite])
    counts = M.sum(1).cpu().numpy()
    print(f"training images matching each prompt: min {counts.min()}, median {int(np.median(counts))}, "
          f"max {counts.max()}, prompts with < 8 matches: {(counts < 8).mean():.1%}", flush=True)

    if args.cmd == "premise":
        te = np.load(os.path.join(D, "test_images.npy"))
        x0 = torch.from_numpy(te[[i for i, _, _ in suite]]).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        ok = torch.from_numpy(counts >= 32).to(dev)
        allm = torch.ones_like(M)
        g = torch.Generator().manual_seed(0)
        print("  t     median ESS   network caption effect / data caption effect   cosine(network, data)")
        for t_val in (0.98, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5):
            t = torch.full((len(suite),), t_val, device=dev)
            x_t = interpolate(x0, torch.randn(x0.shape, generator=g).to(dev), t)
            xc_d, ess = bank.posterior(x_t, t_val, M)
            xu_d, _ = bank.posterior(x_t, t_val, allm)
            with torch.no_grad():
                xc_n = model(x_t, t, mask=P.mask, txt=P.txt).float()
                xu_n = model(x_t, t, mask=P.null_mask, txt=P.null_txt).float()
            dn = (xc_n - xu_n)[ok].flatten(1)
            dd = (xc_d - xu_d)[ok].flatten(1)
            ratio = (dn.norm(dim=1) / dd.norm(dim=1)).median().item()
            cos = torch.nn.functional.cosine_similarity(dn, dd, dim=1).median().item()
            print(f"  {t_val:.2f}   {ess[ok].median().item():9.1f}      {ratio:6.2f}                                        {cos:5.2f}", flush=True)
        return

    judge = load_judge(dev)
    te = np.load(os.path.join(D, "test_images.npy"))
    _, ref_feats = predict(judge, te[:5000], dev)
    nn_test = bank.nn_dist(te[:2000])
    copy_thr = float(np.quantile(nn_test, 0.01))  # closer than 99% of held-out real photos are
    print(f"held-out real photos: median distance to nearest training image {np.median(nn_test):.4f}, "
          f"1st percentile {copy_thr:.4f} (near-copy threshold)", flush=True)

    settings = [("cfg w=1 (network only)", dict(kind="cfg", w=1.0)),
                ("cfg w=2 (network only)", dict(kind="cfg", w=2.0)),
                ("DAES ESS>=32, then w=1", dict(kind="daes", e_min=32, w_after=1.0)),
                ("DAES ESS>=32, then w=1.5", dict(kind="daes", e_min=32, w_after=1.5)),
                ("DAES ESS>=8, then w=1", dict(kind="daes", e_min=8, w_after=1.0)),
                ("DAES ESS>=128, then w=1", dict(kind="daes", e_min=128, w_after=1.0))]
    results = {}
    for name, kw in settings:
        kw = dict(kw)
        kind = kw.pop("kind")
        logits, feats, nns, anch = [], [], [], []
        for seed in range(args.seeds):
            if kind == "cfg":
                x, a = daes_sample(model, P, bank, torch.zeros_like(M), w_after=kw["w"], seed=seed), None
                x = x[0]
            else:
                x, a = daes_sample(model, P, bank, M, seed=seed, **kw)
                anch.append(a.cpu().numpy())
            imgs = to_uint8(x)
            lg, ft = predict(judge, imgs, dev)
            logits.append(lg); feats.append(ft); nns.append(bank.nn_dist(imgs))
            if seed == 0:
                tag = name.split(" (")[0].replace(" ", "_").replace(">=", "ge").replace(",", "").replace("=", "")
                from PIL import Image
                Image.fromarray(np.concatenate([np.concatenate(list(imgs[r * 10:(r + 1) * 10]), 1) for r in range(6)], 0)).resize(
                    (1280, 768), Image.LANCZOS).save(os.path.join(out_dir, f"daes_{tag}.png"))
        res = [adherence(suite, lg) for lg in logits]
        r = {k: float(np.mean([q[k] for q in res])) for k in res[0]}
        r["fd_judge"] = frechet(np.concatenate(feats), ref_feats)
        nn = np.concatenate(nns)
        r["near_copy_rate"] = float((nn < copy_thr).mean())
        r["median_nn_dist"] = float(np.median(nn))
        if anch:
            r["mean_anchored_steps"] = float(np.mean(np.concatenate(anch)))
        results[name] = r
        print(f"{name:28s} all facets {r['all_facets']:.3f}  hat asked {r['hat_when_asked']:.3f}  glasses asked "
              f"{r['glasses_when_asked']:.3f}  distance {r['fd_judge']:.2f}  near-copies {r['near_copy_rate']:.3f}"
              + (f"  anchored steps {r['mean_anchored_steps']:.1f}" if anch else ""), flush=True)

    # Rare combinations: fewer stated facets, so many more matching images.
    rare_descs = [d for _, d in RARE]
    n = 64
    descs = [d for d in rare_descs for _ in range(n)]
    prompts = [p for p, _ in RARE for _ in range(n)]
    ids, mask = (torch.from_numpy(z).to(dev) for z in tok.encode(prompts))
    nids, nmask = (torch.from_numpy(z).to(dev) for z in tok.encode([""] * len(prompts)))

    class RP:
        pass
    rp = RP()
    rp.B, rp.dev, rp.mask, rp.null_mask = len(prompts), dev, mask, nmask
    with torch.no_grad():
        rp.txt, rp.null_txt = model.encode_text(ids, mask), model.encode_text(nids, nmask)
    Mr = bank.match_mask(descs)
    rare = {}
    grids = []
    for name, MM, w in (("network w=3", torch.zeros_like(Mr), 3.0), ("DAES ESS>=32, then w=1", Mr, 1.0)):
        x, _ = daes_sample(model, rp, bank, MM, e_min=32, w_after=w, seed=321)
        imgs = to_uint8(x)
        lg, _ = predict(judge, imgs, dev)
        rare[name] = {}
        for k, (p, d) in enumerate(RARE):
            c = [partial_correct(d, l) for l in lg[k * n:(k + 1) * n]]
            rare[name][p] = float(np.mean([all(v.values()) for v in c]))
        grids.append(np.concatenate([imgs[k * n:k * n + 8] for k in range(len(RARE))]))
        print(name, json.dumps({p: round(v, 3) for p, v in rare[name].items()}), flush=True)
    showcase_grid(grids[1], [p for p, _ in RARE], 8).save(os.path.join(out_dir, "daes_rare.png"))
    results["rare"] = rare
    results["matches_per_rare_prompt"] = {p: int(Mr[k * n].sum()) for k, (p, _) in enumerate(RARE)}
    with open(os.path.join(out_dir, "daes_results.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
