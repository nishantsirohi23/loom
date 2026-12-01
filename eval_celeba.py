"""CelebA evaluation: a from-scratch attribute classifier acts as the judge.

    .venv/bin/python eval_celeba.py judge                       # train the judge once
    .venv/bin/python eval_celeba.py eval --ckpt runs/celeba/ckpt.pt

Prompt adherence: for each prompt (built from a held-out test face's attributes), does the
generated image show the stated attributes? Reported next to the same judge applied to the
real test photos, which is the ceiling given label noise and judge error.
Quality: Frechet distance in the judge's feature space (FD-judge). This is NOT the standard
Inception FID and is only comparable between our own runs.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw

from loom import celeba
from loom.celeba import IDX
from loom.data import Tokenizer
from loom.flow import sample, to_uint8

D = "data/celeba"
JUDGE = os.path.join(D, "judge.pt")
FACETS = ("gender", "age", "expression", "hair", "glasses", "hat", "beard")
HAIR_ATTR = {"black": "Black_Hair", "blond": "Blond_Hair", "brown": "Brown_Hair", "gray": "Gray_Hair", "bald": "Bald"}


# --------------------------------------------------------------------------- judge

class Judge(nn.Module):
    def __init__(self):
        super().__init__()
        chans, layers, c_in = (64, 128, 256, 256), [], 3
        for i, c in enumerate(chans):
            layers += [nn.Conv2d(c_in, c, 3, stride=1 if i == 0 else 2, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(),
                       nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU()]
            c_in = c
        self.body = nn.Sequential(*layers)
        self.fc = nn.Linear(c_in, 40)

    def features(self, x):
        return self.body(x).mean((2, 3))

    def forward(self, x):
        return self.fc(self.features(x))


def to_input(u8, dev):
    return torch.from_numpy(np.ascontiguousarray(u8)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1


def train_judge(dev, epochs=3, batch=256):
    imgs = np.load(os.path.join(D, "train_images.npy"))
    attrs = torch.from_numpy(np.load(os.path.join(D, "train_attrs.npy"))).float()
    model = Judge().to(dev)
    opt = torch.optim.AdamW(model.parameters(), 1e-3, weight_decay=1e-4)
    steps = epochs * (len(imgs) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    rng = np.random.default_rng(0)
    model.train()
    for s in range(steps):
        idx = rng.integers(0, len(imgs), batch)
        x = to_input(imgs[idx], dev)
        x = torch.where(torch.rand(batch, 1, 1, 1, device=dev) < 0.5, x.flip(3), x)
        loss = F.binary_cross_entropy_with_logits(model(x), attrs[idx].to(dev))
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if s % 500 == 0:
            print(f"judge step {s}/{steps} loss {loss.item():.4f}", flush=True)
    torch.save(model.state_dict(), JUDGE)
    te_x, te_a = np.load(os.path.join(D, "test_images.npy")), np.load(os.path.join(D, "test_attrs.npy"))
    pred = predict(model.eval(), te_x, dev)[0] > 0
    acc = {a: float((pred[:, IDX[a]] == te_a[:, IDX[a]]).mean()) for a in
           ("Male", "Young", "Smiling", "Eyeglasses", "Wearing_Hat", "No_Beard", "Black_Hair", "Blond_Hair", "Brown_Hair", "Gray_Hair", "Bald")}
    print("judge test accuracy:", json.dumps({k: round(v, 3) for k, v in acc.items()}))
    with open(os.path.join(D, "judge_accuracy.json"), "w") as f:
        json.dump(acc, f, indent=2)


@torch.no_grad()
def predict(judge, u8, dev, batch=500):
    if u8.shape[1] != 64:  # the judge was trained on 64x64 faces; shrink larger images the same way
        u8 = np.stack([np.asarray(Image.fromarray(im).resize((64, 64), Image.BICUBIC)) for im in u8])
    logits, feats = [], []
    for i in range(0, len(u8), batch):
        x = to_input(u8[i:i + batch], dev)
        f = judge.features(x)
        logits.append(judge.fc(f).cpu()); feats.append(f.cpu())
    return torch.cat(logits).numpy(), torch.cat(feats).numpy()


def load_judge(dev):
    j = Judge().to(dev)
    j.load_state_dict(torch.load(JUDGE, map_location="cpu"))
    return j.eval()


# --------------------------------------------------------------------------- prompts & scoring

def build_suite(n_random=300, n_hat=100, n_glasses=100, seed=0):
    """Prompts from held-out test faces, stating a fixed set of facets. Hats and glasses are
    rare (about 5% of faces), so they get extra prompts."""
    attrs = np.load(os.path.join(D, "test_attrs.npy"))
    rng = np.random.default_rng(seed)
    pick = list(rng.choice(len(attrs), n_random, replace=False))
    pick += list(rng.choice(np.nonzero(attrs[:, IDX["Wearing_Hat"]])[0], n_hat, replace=False))
    pick += list(rng.choice(np.nonzero(attrs[:, IDX["Eyeglasses"]])[0], n_glasses, replace=False))
    suite = []
    for i in pick:
        desc = celeba.describe(attrs[i])
        mentioned = {f for f in FACETS if f in desc}
        suite.append((int(i), desc, celeba.render(desc, mentioned, ["hair", "glasses", "hat", "beard"], "a photo of")))
    return suite


def facet_correct(desc, logits):
    p = logits > 0
    out = {"gender": p[IDX["Male"]] == (desc["gender"] == "man"),
           "age": p[IDX["Young"]] == (desc["age"] == "young"),
           "expression": p[IDX["Smiling"]] == (desc["expression"] == "smiling"),
           "glasses": p[IDX["Eyeglasses"]] == desc["glasses"],
           "hat": p[IDX["Wearing_Hat"]] == desc["hat"]}
    if "hair" in desc:
        out["hair"] = bool(p[IDX[HAIR_ATTR[desc["hair"]]]])
    if "beard" in desc:
        out["beard"] = (not p[IDX["No_Beard"]]) == desc["beard"]
    return {k: bool(v) for k, v in out.items()}


def adherence(suite, logits):
    per = {f: [] for f in FACETS}
    allc, hat_pos, glasses_pos = [], [], []
    for (_, desc, _), lg in zip(suite, logits):
        c = facet_correct(desc, lg)
        for f, v in c.items():
            per[f].append(v)
        allc.append(all(c.values()))
        if desc["hat"]:
            hat_pos.append(c["hat"])
        if desc["glasses"]:
            glasses_pos.append(c["glasses"])
    res = {f: float(np.mean(v)) for f, v in per.items() if v}
    res["all_facets"] = float(np.mean(allc))
    res["hat_when_asked"] = float(np.mean(hat_pos))
    res["glasses_when_asked"] = float(np.mean(glasses_pos))
    return res


def frechet(a, b):
    mu1, mu2 = a.mean(0), b.mean(0)
    s1, s2 = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    # sqrt of s1 s2 via eigen-decomposition of the symmetric form s1^1/2 s2 s1^1/2
    w, v = np.linalg.eigh(s1)
    r1 = (v * np.sqrt(np.clip(w, 0, None))) @ v.T
    w2 = np.linalg.eigvalsh(r1 @ s2 @ r1)
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1) + np.trace(s2) - 2 * np.sqrt(np.clip(w2, 0, None)).sum())


RARE = [  # combinations that are rare in CelebA (share of training photos in brackets)
    ("a photo of a young man with a bald head", {"gender": "man", "age": "young", "hair": "bald"}),            # 0.55%
    ("a photo of a young woman with gray hair", {"gender": "woman", "age": "young", "hair": "gray"}),         # 0.07%
    ("a photo of an older woman wearing a hat", {"gender": "woman", "age": "older", "hat": True}),           # 0.15%
    ("a photo of a man with blond hair", {"gender": "man", "hair": "blond"}),                                # 0.85%
    ("a photo of a woman with glasses", {"gender": "woman", "glasses": True}),                               # 1.32%
    ("a photo of a smiling young man with gray hair", {"expression": "smiling", "gender": "man", "age": "young", "hair": "gray"}),
]


def unprompted_eval(model, tok, judge, dev, out_path, seeds=2, ws=(1.0, 3.0)):
    """For prompts that do NOT mention hats or glasses, how often does the model draw them, versus
    how often real training photos matching the same prompt have them? A model that learned
    p(image | caption) correctly should match the data rate; image-level rebalancing shifts it."""
    attrs = np.load(os.path.join(D, "train_attrs.npy"))
    train_descs = [celeba.describe(a) for a in attrs]
    hat = attrs[:, IDX["Wearing_Hat"]]
    glasses = attrs[:, IDX["Eyeglasses"]]
    keys = ("gender", "age", "expression", "hair", "beard")
    cols = {k: np.array([d.get(k) for d in train_descs], dtype=object) for k in keys}
    suite = build_suite()
    prompts, data_hat, data_gl = [], [], []
    for _, desc, _ in suite:
        stated = {k: desc[k] for k in keys if k in desc}
        prompts.append(celeba.render(desc, set(stated), ["hair", "beard"], "a photo of"))
        m = np.ones(len(attrs), bool)
        for k, v in stated.items():
            m &= cols[k] == v
        data_hat.append(hat[m].mean() if m.any() else np.nan)
        data_gl.append(glasses[m].mean() if m.any() else np.nan)
    data_hat, data_gl = np.array(data_hat), np.array(data_gl)
    ok = ~np.isnan(data_hat)
    ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode(prompts))
    nids, nmask = (torch.from_numpy(a).to(dev) for a in tok.encode([""] * len(prompts)))
    with torch.no_grad():
        txt, null = model.encode_text(ids, mask), model.encode_text(nids, nmask)
    res = {"data hat rate": float(data_hat[ok].mean()), "data glasses rate": float(data_gl[ok].mean())}
    for w in ws:
        hats, gls = [], []
        for seed in range(seeds):
            lg, _ = predict(judge, to_uint8(sample(model, txt, mask, null, nmask, steps=50, w=w, seed=seed)), dev)
            hats.append(lg[:, IDX["Wearing_Hat"]] > 0); gls.append(lg[:, IDX["Eyeglasses"]] > 0)
        mh, mg = np.mean(hats, 0), np.mean(gls, 0)
        res[f"w={w:g}"] = {"model hat rate": float(mh[ok].mean()), "model glasses rate": float(mg[ok].mean()),
                           "hat rate gap (model - data)": float((mh - data_hat)[ok].mean()),
                           "glasses rate gap (model - data)": float((mg - data_gl)[ok].mean())}
    print(json.dumps(res, indent=1), flush=True)
    with open(out_path + ".json", "w") as f:
        json.dump(res, f, indent=2)
    return res


def fewstep_eval(args, dev, load):
    """Few-step student (1 network call per step, guidance built in) vs the full model with
    classifier-free guidance (2 calls per step) at equal numbers of network calls."""
    from loom.flow import sample_flow_map
    student, ck = load(args.ckpt, dev, flow_map=True)
    teacher, _ = load(args.teacher, dev)
    tok = Tokenizer(ck["cfg"]["txt_len"], celeba.vocabulary())
    judge = load_judge(dev)
    suite = build_suite()
    if args.n_prompts:
        suite = suite[: args.n_prompts]
    caps = [c for _, _, c in suite]
    ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode(caps))
    nids, nmask = (torch.from_numpy(a).to(dev) for a in tok.encode([""] * len(caps)))
    with torch.no_grad():
        st = student.encode_text(ids, mask)
        tt, tn = teacher.encode_text(ids, mask), teacher.encode_text(nids, nmask)
    te = np.load(os.path.join(D, "test_images.npy"))
    _, ref_feats = predict(judge, te[:5000], dev)
    results = {}
    for w in (2.0, 3.0):
        runs = [(f"student {n} step{'s' if n > 1 else ''} ({n} calls)", lambda seed, n=n: sample_flow_map(student, st, mask, steps=n, w=w, seed=seed)) for n in (1, 2, 4, 8)]
        runs += [(f"full model {n} step{'s' if n > 1 else ''} + guidance ({2 * n} calls)", lambda seed, n=n: sample(teacher, tt, mask, tn, nmask, steps=n, w=w, seed=seed)) for n in (2, 4)]
        for name, fn in runs:
            logits, feats = [], []
            for seed in range(args.seeds):
                lg, ft = predict(judge, to_uint8(fn(seed)), dev)
                logits.append(lg); feats.append(ft)
            res = [adherence(suite, lg) for lg in logits]
            r = {k: float(np.mean([q[k] for q in res])) for k in res[0]}
            r["fd_judge"] = frechet(np.concatenate(feats), ref_feats)
            results[f"w={w:g}, {name}"] = r
            print(f"w={w:g}  {name:42s} all facets {r['all_facets']:.3f}  distance {r['fd_judge']:.2f}", flush=True)
    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"fewstep{args.tag}.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def partial_correct(desc, logits):
    """Like facet_correct, but only checks the facets the prompt states."""
    p = logits > 0
    checks = {"gender": lambda v: p[IDX["Male"]] == (v == "man"), "age": lambda v: p[IDX["Young"]] == (v == "young"),
              "expression": lambda v: p[IDX["Smiling"]] == (v == "smiling"), "glasses": lambda v: p[IDX["Eyeglasses"]] == v,
              "hat": lambda v: p[IDX["Wearing_Hat"]] == v, "hair": lambda v: bool(p[IDX[HAIR_ATTR[v]]])}
    return {k: bool(checks[k](v)) for k, v in desc.items()}


def rare_eval(model, tok, judge, dev, out_path, n=64, w=3.0, steps=50, shift=1.0):
    """Success rate per rare prompt: all stated attributes right, plus each attribute."""
    res = {}
    grid_rows = []
    for prompt, desc in RARE:
        ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode([prompt] * n))
        nids, nmask = (torch.from_numpy(a).to(dev) for a in tok.encode([""] * n))
        with torch.no_grad():
            st, nt = model.encode_text(ids, mask), model.encode_text(nids, nmask)
        imgs = to_uint8(sample(model, st, mask, nt, nmask, steps=steps, w=w, seed=321, shift=shift))
        logits, _ = predict(judge, imgs, dev)
        checks = [partial_correct(desc, lg) for lg in logits]
        res[prompt] = {"all": float(np.mean([all(c.values()) for c in checks])),
                       **{k: float(np.mean([c[k] for c in checks])) for k in desc}}
        grid_rows.append(imgs[:8])
        print(prompt.ljust(48), json.dumps({k: round(v, 3) for k, v in res[prompt].items()}), flush=True)
    showcase_grid(np.concatenate(grid_rows), [p for p, _ in RARE], 8).save(out_path + ".png")
    with open(out_path + ".json", "w") as f:
        json.dump(res, f, indent=2)
    return res


SHOWCASE = [
    "a photo of a smiling young woman with blond hair",
    "a photo of a serious older man with gray hair and with glasses",
    "a photo of a smiling man wearing a hat",
    "a photo of a young woman with black hair and wearing a hat",
    "a photo of a man with a beard and with glasses",
    "a portrait of a smiling woman with brown hair and with bangs",
    "a photo of an older woman with gray hair",
    "a photo of a young man with a bald head",
]


def showcase_grid(images, prompts, per_row, scale=2):
    s = 64 * scale
    rows = len(prompts)
    canvas = Image.new("RGB", (per_row * s, rows * (s + 16)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r, p in enumerate(prompts):
        draw.text((2, r * (s + 16) + 2), p, fill=(0, 0, 0))
        for c in range(per_row):
            canvas.paste(Image.fromarray(images[r * per_row + c]).resize((s, s), Image.LANCZOS), (c * s, r * (s + 16) + 16))
    return canvas


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("judge", "eval", "peek", "rare", "unprompted", "fewstep"))
    ap.add_argument("--ckpt")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--settings", nargs="*", default=["no guidance", "cfg w=2", "cfg w=3", "cfg w=3 + negatives 1.0"])
    ap.add_argument("--weak", help="checkpoint of a small, briefly trained model for autoguidance")
    ap.add_argument("--tag", default="", help="suffix for the metrics file, so experiments don't overwrite each other")
    ap.add_argument("--no_showcase", action="store_true")
    ap.add_argument("--teacher", help="fewstep: the full model, compared at equal network calls")
    ap.add_argument("--n_prompts", type=int, default=0, help="use only the first N suite prompts (0 = all)")
    ap.add_argument("--shift", type=float, default=1.0, help="rare: sampler time shift (more steps at high noise)")
    args = ap.parse_args()
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if args.cmd == "judge":
        return train_judge(dev)

    from evaluate import SETTINGS, load
    if args.cmd == "fewstep":
        return fewstep_eval(args, dev, load)
    model, ck = load(args.ckpt, dev)
    tok = Tokenizer(ck["cfg"]["txt_len"], celeba.vocabulary())
    out_dir = os.path.join(os.path.dirname(args.ckpt), "eval")
    os.makedirs(out_dir, exist_ok=True)
    if args.cmd == "unprompted":
        return unprompted_eval(model, tok, load_judge(dev), dev, os.path.join(out_dir, f"unprompted_step{ck['step']}{args.tag}"))
    if args.cmd == "rare":
        tag = f"rare_step{ck['step']}{args.tag}"
        return rare_eval(model, tok, load_judge(dev), dev, os.path.join(out_dir, tag), shift=args.shift)
    if args.cmd == "peek":  # quick look mid-training: showcase prompts only
        sc = [p for p in SHOWCASE for _ in range(6)]
        ids, mask = (torch.from_numpy(a).to(dev) for a in tok.encode(sc))
        nids, nmask = (torch.from_numpy(a).to(dev) for a in tok.encode([""] * len(sc)))
        with torch.no_grad():
            st, nt = model.encode_text(ids, mask), model.encode_text(nids, nmask)
        x = sample(model, st, mask, nt, nmask, steps=30, w=2.0, seed=123)
        showcase_grid(to_uint8(x), SHOWCASE, 6).save(os.path.join(out_dir, f"peek_step{ck['step']}.png"))
        return
    judge = load_judge(dev)

    def enc(texts):
        ids, mask = tok.encode(texts)
        ids, mask = torch.from_numpy(ids).to(dev), torch.from_numpy(mask).to(dev)
        with torch.no_grad():
            return model.encode_text(ids, mask), mask

    suite = build_suite()
    caps = [c for _, _, c in suite]
    B = len(caps)
    txt, mask = enc(caps)
    null_txt, null_mask = enc([""] * B)
    rng = random.Random(7)
    negs = []
    for _ in range(2):  # two planner negatives per prompt: flip one stated facet each
        for _, desc, _ in suite:
            f = rng.choice([x for x in celeba.FLIPPABLE if x in desc and x in FACETS])
            negs.append(celeba.render(celeba.flip(desc, f, rng), {x for x in FACETS if x in desc},
                                      ["hair", "glasses", "hat", "beard"], "a photo of"))
    neg_txt, neg_mask = enc(negs)

    te_imgs = np.load(os.path.join(D, "test_images.npy"))
    real_logits, real_feats = predict(judge, te_imgs[[i for i, _, _ in suite]], dev)
    _, ref_feats = predict(judge, te_imgs[:5000], dev)
    tr_imgs = np.load(os.path.join(D, "train_images.npy"), mmap_mode="r")
    _, tr_feats = predict(judge, np.array(tr_imgs[:5000]), dev)
    results = {"real test photos (ceiling)": {**adherence(suite, real_logits), "fd_judge": frechet(tr_feats, ref_feats)}}
    print("real photos".ljust(26), json.dumps({k: round(v, 3) for k, v in results["real test photos (ceiling)"].items()}), flush=True)

    weak = None
    if args.weak:
        weak_model, _ = load(args.weak, dev)
        ids_w, mask_w = (torch.from_numpy(a).to(dev) for a in tok.encode(caps))
        with torch.no_grad():
            weak = (weak_model, weak_model.encode_text(ids_w, mask_w), mask_w)

    for name in args.settings:
        kw = dict(SETTINGS[name])
        steps = kw.pop("steps", args.steps)
        if "w_weak" in kw and weak is None:
            raise SystemExit(f"setting '{name}' needs --weak")
        all_logits, all_feats = [], []
        for seed in range(args.seeds):
            x = sample(model, txt, mask, null_txt, null_mask, steps=steps, seed=seed,
                       neg_txt=neg_txt, neg_mask=neg_mask, n_neg=2, weak=weak, **kw)
            imgs = to_uint8(x)
            lg, ft = predict(judge, imgs, dev)
            all_logits.append(lg); all_feats.append(ft)
            if seed == 0:
                tag = name.replace(" ", "_").replace(",", "").replace("=", "")
                Image.fromarray(np.concatenate([np.concatenate(list(imgs[r * 10:(r + 1) * 10]), 1) for r in range(6)], 0)).resize(
                    (1280, 768), Image.LANCZOS).save(os.path.join(out_dir, f"samples_{tag}.png"))
        res = [adherence(suite, lg) for lg in all_logits]
        results[name] = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
        results[name]["fd_judge"] = frechet(np.concatenate(all_feats), ref_feats)
        print(name.ljust(26), json.dumps({k: round(v, 3) for k, v in results[name].items()}), flush=True)

    if args.no_showcase:
        with open(os.path.join(out_dir, f"metrics{args.tag}.json"), "w") as f:
            json.dump({"ckpt": args.ckpt, "step": ck["step"], "seeds": args.seeds, "n_prompts": B, "results": results}, f, indent=2)
        return
    # Showcase: fixed prompts, 8 seeds each, with the best-guess default setting.
    per_row = 8
    sc_caps = [p for p in SHOWCASE for _ in range(per_row)]
    st, sm = enc(sc_caps)
    nt, nm = enc([""] * len(sc_caps))
    x = sample(model, st, sm, nt, nm, steps=args.steps, w=3.0, seed=123)
    showcase_grid(to_uint8(x), SHOWCASE, per_row).save(os.path.join(out_dir, "showcase.png"))

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump({"ckpt": args.ckpt, "step": ck["step"], "seeds": args.seeds, "n_prompts": B, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
