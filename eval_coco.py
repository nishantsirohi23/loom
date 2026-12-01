"""COCO 64x64 evaluation for Loom checkpoints: FID against val2017 and a CLIP score for caption match.

    .venv/bin/python eval_coco.py --prepare      # once: val images at 64 px, captions, references
    .venv/bin/python eval_coco.py --ckpts runs/coco64/ckpt_step11552.pt runs/coco64/ckpt_step23103.pt \
        runs/coco64/ckpt_step34655.pt runs/coco64/ckpt.pt

FID: one image per val2017 image (5,000), generated from that image's first caption (the same captions
and noise every run), against the 5,000 real val images preprocessed exactly like training (center square
crop, 64x64; pytorch-fid's Inception upsamples both to 299). FID on 5,000 images reads higher than the
usual 50,000-image FID, so compare checkpoints with each other, not with published numbers. --prepare also
measures 5,000 real train images against the same reference: the best score possible at this sample size.

CLIP score: max(100 * cosine(image, caption), 0) with OpenAI CLIP ViT-B/32 (the CLIPScore model of
Hessel et al. 2021, scaled like torchmetrics), on the original caption text. --prepare also scores the
real 64x64 val images with their own captions (the ceiling at this resolution) and with shuffled
captions (chance level).

Results go to <run>/eval/coco_eval.json, with a captioned sample grid per checkpoint. Generated images are
saved too (gen_step<N>_w<w>.npy, 61 MB each), so a score can be recomputed without sampling again.
"""
from __future__ import annotations

import argparse
import json
import os
import time
import zipfile
from multiprocessing import Pool

import numpy as np
import torch
from pytorch_fid.inception import InceptionV3

from evaluate import load
from fid_celeba import activations, calculate_frechet_distance, real_batches, stats
from loom import coco
from loom.data import Tokenizer
from loom.flow import sample, to_uint8
from sample_coco import grid

D = "data/coco"
CLIP = "openai/clip-vit-base-patch32"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))


# --------------------------------------------------------------------------- CLIP score

class ClipScorer:
    def __init__(self, dev):
        from transformers import CLIPModel, CLIPProcessor
        self.model = CLIPModel.from_pretrained(CLIP).to(dev).eval()
        self.proc = CLIPProcessor.from_pretrained(CLIP)
        self.dev = dev

    @torch.no_grad()
    def embed(self, images, texts, bs=100):
        """uint8 (N, H, W, 3) images and N texts -> unit-norm CLIP embeddings (N, 512) each."""
        im, tx = [], []
        for i in range(0, len(images), bs):
            inp = self.proc(text=list(texts[i:i + bs]), images=list(images[i:i + bs]), return_tensors="pt",
                            padding=True, truncation=True, max_length=77)
            out = self.model(**{k: v.to(self.dev) for k, v in inp.items()})
            im.append(out.image_embeds.float().cpu())  # CLIPOutput: projected and L2-normalised
            tx.append(out.text_embeds.float().cpu())
        return torch.cat(im), torch.cat(tx)

    @staticmethod
    def score(img_emb, txt_emb):
        return float((100 * (img_emb * txt_emb).sum(-1)).clamp(min=0).mean())


# --------------------------------------------------------------------------- reference data

def prepare(workers=12, n_train=5000):
    raw = coco._captions(coco.RAW, "val")
    ids = sorted(raw)
    vocab = set(coco.vocabulary(D))
    with open(os.path.join(D, "val_captions.json")) as f:
        cleaned = json.load(f)
    assert cleaned == [coco.clean(raw[i][0], vocab) for i in ids], "val_captions.json is out of step with the annotations"
    zpath = os.path.join(coco.RAW, "val2017.zip")
    with zipfile.ZipFile(zpath) as z:
        by_id = {int(os.path.basename(n)[:-4]): n for n in z.namelist() if n.endswith(".jpg")}
    with Pool(workers, initializer=coco._open, initargs=(zpath,)) as pool:
        imgs = np.stack(pool.map(coco._decode, [by_id[i] for i in ids], chunksize=64))
    np.save(os.path.join(D, "val_images.npy"), imgs)
    np.save(os.path.join(D, "val_ids.npy"), np.array(ids, dtype=np.int64))
    with open(os.path.join(D, "val_captions_raw.json"), "w") as f:
        json.dump([raw[i][0] for i in ids], f)
    print(f"val: {imgs.shape} images with one caption each", flush=True)

    dev = device()
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    mu, sigma = stats(activations(inception, real_batches(imgs), dev))
    np.savez(os.path.join(D, "fid_ref_val64.npz"), mu=mu, sigma=sigma)
    train = np.load(os.path.join(D, "train_images.npy"), mmap_mode="r")
    pick = np.sort(np.random.default_rng(0).choice(len(train), n_train, replace=False))
    mu_t, sig_t = stats(activations(inception, real_batches(train[pick]), dev))
    floor = calculate_frechet_distance(mu_t, sig_t, mu, sigma)

    clip = ClipScorer(dev)
    caps = [raw[i][0] for i in ids]
    im, tx = clip.embed(imgs, caps)
    perm = np.random.default_rng(0).permutation(len(caps))
    ref = {"fid_real_train_vs_val": floor, "clip_real_val": clip.score(im, tx),
           "clip_real_val_shuffled_captions": clip.score(im, tx[perm]), "n": len(ids), "clip_model": CLIP}
    with open(os.path.join(D, "eval_reference.json"), "w") as f:
        json.dump(ref, f, indent=2)
    print(json.dumps(ref), flush=True)


# --------------------------------------------------------------------------- one checkpoint

def evaluate_ckpt(path, ws, steps, batch, n, inception, clip, dev):
    model, ck = load(path, dev)
    vocab = coco.vocabulary(D)
    assert len(vocab) == ck["cfg"]["vocab_size"], "checkpoint was trained with a different vocabulary"
    with open(os.path.join(D, "val_captions.json")) as f:
        cleaned = json.load(f)[:n]
    with open(os.path.join(D, "val_captions_raw.json")) as f:
        raw = json.load(f)[:n]
    ref = np.load(os.path.join(D, "fid_ref_val64.npz"))
    tok = Tokenizer(ck["cfg"]["txt_len"], vocab)
    fwd = torch.compile(model)
    out_dir = os.path.join(os.path.dirname(path), "eval")
    os.makedirs(out_dir, exist_ok=True)
    results = {}
    for w in ws:
        t0 = time.time()
        gen = []
        for b, s in enumerate(range(0, n, batch)):
            ids, mask = (torch.from_numpy(z).to(dev) for z in tok.encode(cleaned[s:s + batch]))
            nids, nmask = (torch.from_numpy(z).to(dev) for z in tok.encode([""] * len(ids)))
            with torch.no_grad():
                txt, null = model.encode_text(ids, mask), model.encode_text(nids, nmask)
            gen.append(to_uint8(sample(fwd, txt, mask, null, nmask, steps=steps, w=w, seed=30_000 + b)))
        gen = np.concatenate(gen)
        t_gen = time.time() - t0
        tag = f"step{ck['step']}_w{w:g}"
        np.save(os.path.join(out_dir, f"gen_{tag}.npy"), gen)
        grid(gen[:24], raw[:24]).save(os.path.join(out_dir, f"grid_{tag}.png"))
        mu, sigma = stats(activations(inception, real_batches(gen), dev))
        im, tx = clip.embed(gen, raw)
        results[tag] = {"ckpt": path, "step": ck["step"], "w": w, "n": n, "sample_steps": steps,
                        "fid": calculate_frechet_distance(mu, sigma, ref["mu"], ref["sigma"]),
                        "clip_score": clip.score(im, tx), "minutes_sampling": t_gen / 60,
                        "minutes_total": (time.time() - t0) / 60}
        print(json.dumps({tag: {k: round(v, 3) if isinstance(v, float) else v for k, v in results[tag].items()}}),
              flush=True)
    return out_dir, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="build val images, captions and references (once)")
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--ws", type=float, nargs="+", default=[2.0], help="guidance scales to evaluate")
    ap.add_argument("--steps", type=int, default=50, help="Euler sampling steps")
    ap.add_argument("--batch", type=int, default=250)
    ap.add_argument("--n", type=int, default=5000, help="number of val captions (fewer = quicker, noisier)")
    args = ap.parse_args()
    if args.prepare:
        prepare()
    if not args.ckpts:
        return
    dev = device()
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    clip = ClipScorer(dev)
    with open(os.path.join(D, "eval_reference.json")) as f:
        print("reference:", f.read().replace("\n", " "), flush=True)
    for path in args.ckpts:
        out_dir, res = evaluate_ckpt(path, args.ws, args.steps, args.batch, args.n, inception, clip, dev)
        log = os.path.join(out_dir, "coco_eval.json")
        allres = json.load(open(log)) if os.path.exists(log) else {}
        allres.update({k if args.n == 5000 else f"{k}_n{args.n}": v for k, v in res.items()})
        with open(log, "w") as f:
            json.dump(allres, f, indent=2)


if __name__ == "__main__":
    main()
