"""Encode ImageNet-1k train into SD-VAE latent posteriors.

    python cloud/prepare_imagenet.py --src ~/imagenet/data --classes ~/imagenet/classes.py --out ~/latents

Input: the Hugging Face ILSVRC/imagenet-1k parquet shards (columns image{bytes, path}, label).
Shards are processed as soon as they exist, so this can run while the download is in progress.

For every training image: ADM center crop to 256 (the DiT / SiT / REPA preprocessing), then
the stabilityai/sd-vae-ft-ema encoder on the image and its mirror. Stored per image and flip:
the posterior mean and std (float16, 4 x 32 x 32), so training draws a fresh latent sample
each step exactly like encoding on the fly. Labels are checked against the WordNet id in each
file name (label must equal that id's index in the sorted list of the 1000 ids).
"""
from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import re
import time

import numpy as np

N_TRAIN = 1_281_167
N_SHARDS = 294
WNID = re.compile(r"n\d{8}")


def center_crop_arr(pil_image, image_size=256):
    """ADM's preprocessing (also used by DiT, SiT, REPA)."""
    from PIL import Image
    while min(*pil_image.size) >= 2 * image_size:
        pil_image = pil_image.resize(tuple(x // 2 for x in pil_image.size), resample=Image.BOX)
    scale = image_size / min(*pil_image.size)
    pil_image = pil_image.resize(tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC)
    arr = np.array(pil_image)
    cy, cx = (arr.shape[0] - image_size) // 2, (arr.shape[1] - image_size) // 2
    return arr[cy:cy + image_size, cx:cx + image_size]


def worker(shards, q, wnid_index, chunk=128):
    """Decode the assigned shards (waiting for each to finish downloading) into chunks."""
    import pyarrow.parquet as pq
    from PIL import Image
    for path in shards:
        while not os.path.exists(path):
            time.sleep(5)
        pf = pq.ParquetFile(path)
        for rg in range(pf.num_row_groups):
            rows = pf.read_row_group(rg, columns=["image", "label"]).to_pylist()
            for i in range(0, len(rows), chunk):
                part = rows[i:i + chunk]
                imgs, labels = [], []
                for r in part:
                    wnid = WNID.findall(r["image"]["path"])[-1]
                    if wnid_index[wnid] != r["label"]:
                        raise ValueError(f"label {r['label']} does not match {wnid} in {path}")
                    imgs.append(center_crop_arr(Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")))
                    labels.append(r["label"])
                q.put((np.stack(imgs), np.array(labels, dtype=np.int16)))
    q.put(None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="directory with train-XXXXX-of-00294.parquet")
    ap.add_argument("--classes", required=True, help="classes.py from the dataset repo (sorted WordNet ids)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--limit_shards", type=int, default=0, help="only the first N shards (testing)")
    args = ap.parse_args()

    import torch
    from diffusers.models import AutoencoderKL

    wnids = re.findall(r"\"(n\d{8})\"", open(args.classes).read())
    assert len(wnids) == 1000 and wnids == sorted(wnids)
    wnid_index = {w: i for i, w in enumerate(wnids)}
    n_shards = args.limit_shards or N_SHARDS
    shards = [os.path.join(args.src, f"train-{i:05d}-of-{N_SHARDS:05d}.parquet") for i in range(n_shards)]
    n_max = N_TRAIN if not args.limit_shards else n_shards * 4400

    os.makedirs(args.out, exist_ok=True)
    mean = np.lib.format.open_memmap(os.path.join(args.out, "mean.npy"), "w+", np.float16, (n_max, 2, 4, 32, 32))
    std = np.lib.format.open_memmap(os.path.join(args.out, "std.npy"), "w+", np.float16, (n_max, 2, 4, 32, 32))
    labels = np.full(n_max, -1, dtype=np.int16)

    dev = torch.device("cuda")
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(dev).eval()
    ctx = mp.get_context("spawn")
    q = ctx.Queue(maxsize=48)
    procs = [ctx.Process(target=worker, args=(shards[w::args.workers], q, wnid_index)) for w in range(args.workers)]
    for p in procs:
        p.start()

    buf_x, buf_y, n, done, t0 = [], [], 0, 0, time.time()

    def encode(xs, ys):
        nonlocal n
        k = len(xs)
        x = torch.from_numpy(np.stack(xs)).to(dev).permute(0, 3, 1, 2).float() / 127.5 - 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for f, xx in enumerate((x, x.flip(3))):
                post = vae.encode(xx).latent_dist
                mean[n:n + k, f] = post.mean.float().cpu().numpy().astype(np.float16)
                std[n:n + k, f] = post.std.float().cpu().numpy().astype(np.float16)
        labels[n:n + k] = ys
        n += k

    last_print = time.time()
    while done < len(procs):
        item = q.get(timeout=1800)  # a crashed worker surfaces as an error instead of a hang
        if item is None:
            done += 1
            continue
        imgs, ys = item
        buf_x += list(imgs)
        buf_y += list(ys)
        while len(buf_x) >= args.batch:
            encode(buf_x[:args.batch], buf_y[:args.batch])
            del buf_x[:args.batch], buf_y[:args.batch]
        if time.time() - last_print > 60:
            rate = n / (time.time() - t0)
            print(f"{n}/{n_max} images, {rate:.0f} img/s, eta {(n_max - n) / max(rate, 1) / 60:.1f} min", flush=True)
            last_print = time.time()
    if buf_x:
        encode(buf_x, buf_y)
    for p in procs:
        p.join()

    np.save(os.path.join(args.out, "labels.npy"), labels[:n])
    mean.flush(); std.flush()
    counts = np.bincount(labels[:n], minlength=1000)
    json.dump({"n": n, "n_classes": int((counts > 0).sum()), "min_per_class": int(counts.min()),
               "max_per_class": int(counts.max()), "minutes": (time.time() - t0) / 60},
              open(os.path.join(args.out, "meta.json"), "w"))
    print(f"done: {n} images, {(counts > 0).sum()} classes, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
