"""COCO 2017 as a text-to-image dataset: real photos with 5 human captions each.

Unlike CelebA there is no structure behind the captions, so there are no hard negatives (train with
--bind 0). Captions are lowercased, split on anything that is not a letter or digit, and words seen
fewer than MIN_COUNT times in the training captions become <unk>, so the word-level Tokenizer and
Loom's own text refiner work unchanged.

Images: the shorter side is center-cropped to a square and resized to 64x64 (bicubic), read
straight from data/coco/raw/train2017.zip (no unzip needed).
License note: COCO annotations are CC BY 4.0; the images come from Flickr under their own licenses.

    .venv/bin/python -m loom.coco                 # -> data/coco/{train_images.npy, train_captions.json, ...}
"""
from __future__ import annotations

import json
import os
import re
import zipfile
from collections import Counter
from multiprocessing import Pool

import numpy as np

RES = 64
MIN_COUNT = 5
RAW = "data/coco/raw"
OUT = "data/coco"
_WORD = re.compile(r"[a-z0-9]+")


def words(caption):
    return _WORD.findall(caption.lower())


def clean(caption, vocab):
    """Caption -> space-separated known words (<unk> for the rest), as the Tokenizer expects."""
    return " ".join(w if w in vocab else "<unk>" for w in words(caption))


# --------------------------------------------------------------------------- preprocessing

_zip = None


def _open(path):
    global _zip
    _zip = zipfile.ZipFile(path)


def _decode(name):
    import io

    from PIL import Image
    im = Image.open(io.BytesIO(_zip.read(name)))
    im.draft("RGB", (2 * RES, 2 * RES))  # JPEG DCT downscale, still at least 2x the target size
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((RES, RES), Image.BICUBIC, reducing_gap=None), dtype=np.uint8)


def _captions(raw, split):
    with zipfile.ZipFile(os.path.join(raw, "annotations_trainval2017.zip")) as z:
        ann = json.loads(z.read(f"annotations/captions_{split}2017.json"))
    caps = {}
    for a in ann["annotations"]:
        caps.setdefault(a["image_id"], []).append(a["caption"].strip())
    return caps


def preprocess(raw=RAW, out=OUT, workers=12, limit=0):
    """limit > 0 keeps only the first `limit` training images (for quick tests)."""
    os.makedirs(out, exist_ok=True)
    caps = _captions(raw, "train")
    zpath = os.path.join(raw, "train2017.zip")
    with zipfile.ZipFile(zpath) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".jpg"))
    names = [n for n in names if int(os.path.basename(n)[:-4]) in caps]  # every 2017 train image has captions
    if limit:
        names = names[:limit]
    ids = np.array([int(os.path.basename(n)[:-4]) for n in names], dtype=np.int64)

    counts = Counter(w for i in ids for c in caps[i] for w in words(c))
    vocab = ["<pad>", "<bos>", "<unk>"] + sorted(w for w, n in counts.items() if n >= MIN_COUNT)
    known = set(vocab)
    with open(os.path.join(out, "vocab.json"), "w") as f:
        json.dump(vocab, f)
    with open(os.path.join(out, "train_captions.json"), "w") as f:
        json.dump([[clean(c, known) for c in caps[i]] for i in ids], f)
    val = _captions(raw, "val")
    with open(os.path.join(out, "val_captions.json"), "w") as f:
        json.dump([clean(c, known) for i in sorted(val) for c in val[i][:1]], f)  # one caption per val image
    np.save(os.path.join(out, "train_ids.npy"), ids)

    imgs = np.lib.format.open_memmap(os.path.join(out, "train_images.npy.tmp"), mode="w+", dtype=np.uint8,
                                     shape=(len(names), RES, RES, 3))
    with Pool(workers, initializer=_open, initargs=(zpath,)) as pool:
        for k, im in enumerate(pool.imap(_decode, names, chunksize=64)):
            imgs[k] = im
            if (k + 1) % 20000 == 0:
                print(f"  {k + 1:,} / {len(names):,} images", flush=True)
    imgs.flush()
    del imgs
    os.replace(os.path.join(out, "train_images.npy.tmp"), os.path.join(out, "train_images.npy"))
    n_unk = sum(w not in known for w, n in counts.items())
    print(f"{len(names):,} images, {sum(len(caps[i]) for i in ids):,} captions, vocabulary {len(vocab):,} words "
          f"({n_unk:,} rare words -> <unk>), {len(val):,} val images", flush=True)


def vocabulary(data_dir=OUT):
    with open(os.path.join(data_dir, "vocab.json")) as f:
        return json.load(f)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    preprocess(a.raw, a.out, a.workers, a.limit)
