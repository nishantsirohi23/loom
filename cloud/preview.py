"""Side-by-side preview grid: the same classes and the same noise through several checkpoints.

    python cloud/preview.py --ckpts ~/runs/sit_s2/ckpt.pt ~/runs/loom_s2/ckpt.pt --cfgs 1 4 --out grid.png

One row per (checkpoint, guidance scale), one column per class. EMA weights, same sampler as
sample.py (SDE 250 by default), and the noise is re-seeded for every row, so differences
between rows come from the model and the guidance only.
"""
from __future__ import annotations

import argparse
import os
import re

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from models import build
from sample import SCALE, generate

# DiT's preview classes, then four more: retriever, otter, red panda, geyser, macaw, valley,
# balloon, arctic fox, lion, flamingo, cheeseburger, space shuttle
CLASSES = [207, 360, 387, 974, 88, 979, 417, 279, 291, 130, 933, 812]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def class_names(path):
    """Short names in label order (classes.py lists the WordNet ids sorted)."""
    return [name.split(",")[0] for _, name in re.findall(r'"(n\d{8})": "([^"]+)"', open(path).read())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--cfgs", nargs="+", type=float, default=[1.0, 4.0])
    ap.add_argument("--classes", nargs="+", type=int, default=CLASSES)
    ap.add_argument("--names", default=os.path.expanduser("~/imagenet/classes.py"))
    ap.add_argument("--sampler", choices=("ode", "sde"), default="sde")
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    from diffusers.models import AutoencoderKL
    dev = torch.device("cuda")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(dev).eval()
    y = torch.tensor(args.classes, device=dev)
    rows, row_labels = [], []
    for path in args.ckpts:
        ck = torch.load(path, map_location="cpu")
        model = build(ck["arch"], ck["size"], **ck.get("opts", {})).to(dev).eval()
        model.load_state_dict(ck["ema"])
        for cfg in args.cfgs:
            gen = torch.Generator(device=dev).manual_seed(args.seed)
            z = generate(model, y, args.sampler, args.steps, cfg, gen)
            with torch.no_grad():
                img = vae.decode(z / SCALE).sample
            rows.append(((img.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8).permute(0, 2, 3, 1).cpu().numpy())
            name = {"sit": "SiT", "loom": "Loom"}[ck["arch"]]
            row_labels.append([f"{name}-{ck['size']}", f"{ck['step'] // 1000}K steps", "no guidance" if cfg == 1 else f"CFG {cfg:g}"])
        del model

    names = class_names(args.names)
    S, left, top = 256, 220, 40
    grid = Image.new("RGB", (left + S * len(args.classes), top + S * len(rows)), "white")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.truetype(FONT, 20)
    for j, c in enumerate(args.classes):
        draw.text((left + j * S + S // 2, top // 2), names[c], fill="black", font=font, anchor="mm")
    for i, (row, label) in enumerate(zip(rows, row_labels)):
        draw.multiline_text((left // 2, top + i * S + S // 2), "\n".join(label), fill="black", font=font, anchor="mm", align="center", spacing=8)
        for j, im in enumerate(row):
            grid.paste(Image.fromarray(im), (left + j * S, top + i * S))
    grid.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
