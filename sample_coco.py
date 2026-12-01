"""Sample grid from a COCO-trained Loom checkpoint, on held-out (val2017) captions.

    .venv/bin/python sample_coco.py --ckpt runs/coco64/ckpt.pt      # -> runs/coco64/samples_step<N>_w3.png

The same captions and starting noise every time (--seed), so grids from different steps are comparable.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import textwrap

import torch
from PIL import Image, ImageDraw

from evaluate import encode, load
from loom import coco
from loom.data import Tokenizer
from loom.flow import sample, to_uint8


def grid(images, captions, cols=6, scale=3, chars=30, lines=3):
    s = images.shape[1] * scale
    cell_h = s + 12 * lines + 4
    rows = (len(images) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * s, rows * cell_h), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for i, (img, cap) in enumerate(zip(images, captions)):
        r, c = divmod(i, cols)
        canvas.paste(Image.fromarray(img).resize((s, s), Image.NEAREST), (c * s, r * cell_h))
        for j, line in enumerate(textwrap.wrap(cap, chars)[:lines]):
            draw.text((c * s + 2, r * cell_h + s + 2 + 12 * j), line, fill=(0, 0, 0))
    return canvas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", default="data/coco")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--w", type=float, default=3.0, help="guidance scale")
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    model, ck = load(args.ckpt, dev)
    vocab = coco.vocabulary(args.data_dir)
    assert len(vocab) == ck["cfg"]["vocab_size"], "checkpoint was trained with a different vocabulary"
    with open(os.path.join(args.data_dir, "val_captions.json")) as f:
        caps = random.Random(args.seed).sample(json.load(f), args.n)
    tok = Tokenizer(model.txt_len, vocab)
    txt, mask = encode(model, tok, caps, dev)
    null_txt, null_mask = encode(model, tok, [""] * len(caps), dev)
    x = sample(model, txt, mask, null_txt, null_mask, steps=args.steps, w=args.w, seed=args.seed)
    out = args.out or os.path.join(os.path.dirname(args.ckpt), f"samples_step{ck['step']}_w{args.w:g}.png")
    grid(to_uint8(x), caps).save(out)
    print(out)


if __name__ == "__main__":
    main()
