"""Put Stable Diffusion 1.5 through our CelebA face benchmark: same 500 prompts, same attribute judge.

    .venv/bin/python sd_compare.py preview      # a few prompts, to check framing and the face crop
    .venv/bin/python sd_compare.py run          # all 500 prompts, scored by the judge

SD is prompted the way it is normally used: the requested attributes go in the prompt (plus
"close-up portrait" so the framing resembles CelebA), and attributes that must be ABSENT go in the
negative prompt, because CLIP text encoders handle "without ..." poorly. Images are generated at
512x512, centre-cropped to the face and resized to our 64x64 format before judging.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image

from eval_celeba import FACETS, adherence, build_suite, frechet, load_judge, predict
from loom import celeba

OUT = "runs/sd15_compare"
SUFFIX = ", color headshot photo, full head and shoulders visible, centered, looking at the camera"


def sd_prompt(desc):
    mentioned = {f for f in FACETS if f in desc}
    neg = []
    if not desc["glasses"]:
        mentioned.discard("glasses"); neg.append("glasses, sunglasses")
    if not desc["hat"]:
        mentioned.discard("hat"); neg.append("hat, cap")
    if desc.get("beard") is False:
        mentioned.discard("beard"); neg.append("beard, mustache")
    text = celeba.render(desc, mentioned, ["hair", "glasses", "hat", "beard"], "a photo of") + SUFFIX
    return text, ", ".join(neg)


def to_face64(img, frac=0.66, up=0.13):
    """Centre crop (frac of the side, shifted up by `up` of the side) then resize to 64x64."""
    W = img.size[0]
    c = int(W * frac)
    x0 = (W - c) // 2
    y0 = max(0, (W - c) // 2 - int(W * up))
    return np.asarray(img.crop((x0, y0, x0 + c, y0 + c)).resize((64, 64), Image.BICUBIC), dtype=np.uint8)


def load_pipe(dev):
    from diffusers import DPMSolverMultistepScheduler, StableDiffusionPipeline
    pipe = StableDiffusionPipeline.from_pretrained("data/sd15", torch_dtype=torch.float16, variant="fp16",
                                                   safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)
    pipe.set_progress_bar_config(disable=True)
    return pipe.to(dev)


def generate(pipe, prompts, negs, seeds, steps=25, scale=7.5):
    gens = [torch.Generator("cpu").manual_seed(s) for s in seeds]
    return pipe(prompt=prompts, negative_prompt=negs, num_inference_steps=steps, guidance_scale=scale,
                generator=gens, height=512, width=512).images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("preview", "run"))
    ap.add_argument("--batch", type=int, default=4)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    suite = build_suite()
    pipe = load_pipe(dev)

    if args.cmd == "preview":
        idx = [0, 1, 2, 300, 301, 400, 401, 402]  # random prompts plus hat and glasses prompts
        t0 = time.time()
        imgs = []
        for s in range(0, len(idx), args.batch):
            chunk = idx[s:s + args.batch]
            p, n = zip(*(sd_prompt(suite[i][1]) for i in chunk))
            imgs += generate(pipe, list(p), list(n), chunk)
        print(f"{len(imgs)} images in {time.time() - t0:.0f} s ({(time.time() - t0) / len(imgs):.1f} s/image)")
        for i in idx[:3]:
            print("prompt:", sd_prompt(suite[i][1]))
        full = Image.new("RGB", (8 * 192, 192 + 128), "white")
        for k, im in enumerate(imgs):
            full.paste(im.resize((192, 192)), (k * 192, 0))
            full.paste(Image.fromarray(to_face64(im)).resize((128, 128), Image.NEAREST), (k * 192 + 32, 192))
        full.save(os.path.join(OUT, "preview.png"))
        print("saved", os.path.join(OUT, "preview.png"))
        return

    judge = load_judge(dev)
    faces, t0 = [], time.time()
    for s in range(0, len(suite), args.batch):
        chunk = list(range(s, min(len(suite), s + args.batch)))
        p, n = zip(*(sd_prompt(suite[i][1]) for i in chunk))
        faces += [to_face64(im) for im in generate(pipe, list(p), list(n), chunk)]
        if s % 100 == 0:
            print(f"{len(faces)}/{len(suite)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    faces = np.stack(faces)
    np.save(os.path.join(OUT, "faces64.npy"), faces)
    logits, feats = predict(judge, faces, dev)
    res = adherence(suite, logits)
    te = np.load("data/celeba/test_images.npy")
    _, ref = predict(judge, te[:5000], dev)
    res["fd_judge"] = frechet(feats, ref)
    print("Stable Diffusion 1.5 (guidance 7.5, 25 steps):", json.dumps({k: round(v, 3) for k, v in res.items()}), flush=True)
    with open(os.path.join(OUT, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    grid = np.concatenate([np.concatenate(list(faces[r * 10:(r + 1) * 10]), 1) for r in range(6)], 0)
    Image.fromarray(grid).resize((1280, 768), Image.LANCZOS).save(os.path.join(OUT, "faces_grid.png"))


if __name__ == "__main__":
    main()
