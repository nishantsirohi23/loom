"""CelebA as a text-to-image dataset: 40 binary attribute labels -> structured captions.

This mirrors the full-scale design: captions are rendered from a structured description
(here, attributes; at scale, a VLM's JSON caption), with randomly varying length, and hard
negatives are exact minimal edits of that structure (flip one stated attribute).

Images: the standard aligned 178x218 crops, center-cropped to 148x148 and resized to 64x64.
License note: CelebA is for non-commercial research use only.
"""
from __future__ import annotations

import glob
import random
import io
import os
from multiprocessing import Pool

import numpy as np

RES = 64
CROP = (15, 40, 163, 188)  # x0, y0, x1, y1: the usual 148x148 face crop of aligned CelebA (our Mac runs)
# The crop used by DDIM / U-ViT / Min-SNR for their published CelebA 64x64 FIDs: a 128x128 box centred
# at (x=89, y=121), resized with bilinear filtering. Use this one to compare FID with those papers.
PAPER_CROP = (25, 57, 153, 185)

ATTRS = ['5_o_Clock_Shadow', 'Arched_Eyebrows', 'Attractive', 'Bags_Under_Eyes', 'Bald', 'Bangs', 'Big_Lips',
         'Big_Nose', 'Black_Hair', 'Blond_Hair', 'Blurry', 'Brown_Hair', 'Bushy_Eyebrows', 'Chubby', 'Double_Chin',
         'Eyeglasses', 'Goatee', 'Gray_Hair', 'Heavy_Makeup', 'High_Cheekbones', 'Male', 'Mouth_Slightly_Open',
         'Mustache', 'Narrow_Eyes', 'No_Beard', 'Oval_Face', 'Pale_Skin', 'Pointy_Nose', 'Receding_Hairline',
         'Rosy_Cheeks', 'Sideburns', 'Smiling', 'Straight_Hair', 'Wavy_Hair', 'Wearing_Earrings', 'Wearing_Hat',
         'Wearing_Lipstick', 'Wearing_Necklace', 'Wearing_Necktie', 'Young']
IDX = {a: i for i, a in enumerate(ATTRS)}
HAIR = {"Black_Hair": "black", "Blond_Hair": "blond", "Brown_Hair": "brown", "Gray_Hair": "gray"}

# --------------------------------------------------------------------------- preprocessing


def _decode(job):
    from PIL import Image
    blob, crop, resample, res = job
    im = Image.open(io.BytesIO(blob)).convert("RGB").crop(crop)
    method = Image.BILINEAR if resample == "bilinear" else Image.BICUBIC
    return np.asarray(im.resize((res, res), method, reducing_gap=None), dtype=np.uint8)


def preprocess(raw_dir="data/celeba/raw", out_dir="data/celeba", workers=8, crop=CROP, resample="bicubic", res=RES):
    import pyarrow.parquet as pq
    for split in ("train", "validation", "test"):
        files = sorted(glob.glob(os.path.join(raw_dir, f"{split}-*.parquet")))
        blobs, attrs = [], []
        for f in files:
            t = pq.read_table(f)
            blobs += [d["bytes"] for d in t.column("image").to_pylist()]
            attrs.append(np.stack([np.asarray(t.column(a).to_pylist()) for a in ATTRS], 1) > 0)
        with Pool(workers) as pool:
            imgs = np.stack(pool.map(_decode, [(b, crop, resample, res) for b in blobs], chunksize=256))
        np.save(os.path.join(out_dir, f"{split}_images.npy"), imgs)
        np.save(os.path.join(out_dir, f"{split}_attrs.npy"), np.concatenate(attrs))
        print(split, imgs.shape, flush=True)


# --------------------------------------------------------------------------- structured description

def describe(a):
    """Attribute row (bool[40]) -> dict of facet -> value. Facets are what captions talk about."""
    d = {"gender": "man" if a[IDX["Male"]] else "woman",
         "age": "young" if a[IDX["Young"]] else "older",
         "expression": "smiling" if a[IDX["Smiling"]] else "serious",
         "glasses": bool(a[IDX["Eyeglasses"]]),
         "hat": bool(a[IDX["Wearing_Hat"]]),
         "mouth": "open" if a[IDX["Mouth_Slightly_Open"]] else "closed"}
    colors = [c for k, c in HAIR.items() if a[IDX[k]]]
    if a[IDX["Bald"]]:
        d["hair"] = "bald"
    elif len(colors) == 1:
        d["hair"] = colors[0]
    if a[IDX["Male"]]:
        d["beard"] = not a[IDX["No_Beard"]]
    for k, name in (("Bangs", "bangs"), ("Wearing_Lipstick", "lipstick"), ("Wearing_Earrings", "earrings"),
                    ("Wearing_Necktie", "tie")):
        if a[IDX[k]]:
            d[name] = True
    return d


FLIPPABLE = ("gender", "age", "expression", "hair", "glasses", "hat", "beard", "mouth")
OPENERS = ("a photo of", "a portrait of", "a close-up photo of")


def _clause(facet, v):
    if facet == "hair":
        return "with a bald head" if v == "bald" else f"with {v} hair"
    if facet == "glasses":
        return "with glasses" if v else "without glasses"
    if facet == "hat":
        return "wearing a hat" if v else "without a hat"
    if facet == "beard":
        return "with a beard" if v else "with no beard"
    if facet == "mouth":
        return f"with an {v} mouth" if v == "open" else f"with a {v} mouth"
    return {"bangs": "with bangs", "lipstick": "wearing lipstick", "earrings": "wearing earrings",
            "tie": "wearing a tie"}[facet]


def render(desc, mentioned, order, opener):
    """Structured description + which facets to mention -> caption text."""
    adjs = [desc[f] for f in ("expression", "age") if f in mentioned]
    head = " ".join(adjs + [desc["gender"]])
    article = "an" if head[0] in "aeiou" else "a"
    clauses = [_clause(f, desc[f]) for f in order if f in mentioned and f not in ("gender", "age", "expression")]
    text = f"{opener} {article} {head}"
    if clauses:
        text += " " + " and ".join(clauses)
    return text


def mention_plan(desc, rng):
    """Random caption length: which facets to state, and in what order (structured -> text)."""
    if rng.random() < 0.15:
        mentioned = {"gender"}
    else:
        p = {"age": 0.5, "expression": 0.6, "hair": 0.6, "glasses": 0.8 if desc["glasses"] else 0.35,
             "hat": 0.8 if desc["hat"] else 0.3, "beard": 0.5, "mouth": 0.3,
             "bangs": 0.5, "lipstick": 0.4, "earrings": 0.3, "tie": 0.5}
        mentioned = {"gender"} | {f for f, q in p.items() if f in desc and rng.random() < q}
    order = [f for f in desc if f not in ("gender", "age", "expression")]
    rng.shuffle(order)
    return mentioned, order, rng.choice(OPENERS)


def flip(desc, facet, rng):
    d = dict(desc)
    v = d[facet]
    if facet == "gender":
        d[facet] = "woman" if v == "man" else "man"
    elif facet == "age":
        d[facet] = "older" if v == "young" else "young"
    elif facet == "expression":
        d[facet] = "serious" if v == "smiling" else "smiling"
    elif facet == "mouth":
        d[facet] = "closed" if v == "open" else "open"
    elif facet == "hair":
        d[facet] = rng.choice([c for c in ("black", "blond", "brown", "gray", "bald") if c != v])
    else:
        d[facet] = not v
    return d


def caption_pair(a, rng):
    """(caption, hard-negative caption) for one attribute row. The negative states the same
    facets in the same words, except one stated facet is flipped to a contradicting value."""
    desc = describe(a)
    mentioned, order, opener = mention_plan(desc, rng)
    pos = render(desc, mentioned, order, opener)
    facet = rng.choice([f for f in FLIPPABLE if f in mentioned])
    neg = render(flip(desc, facet, rng), mentioned, order, opener)
    return pos, neg


def vocabulary():
    words = set()
    for o in OPENERS:
        words.update(o.split())
    words.update("a an man woman young older smiling serious and".split())
    for facet, vals in (("hair", ("black", "blond", "brown", "gray", "bald")), ("glasses", (True, False)),
                        ("hat", (True, False)), ("beard", (True, False)), ("mouth", ("open", "closed"))):
        for v in vals:
            words.update(_clause(facet, v).split())
    for f in ("bangs", "lipstick", "earrings", "tie"):
        words.update(_clause(f, True).split())
    return ["<pad>", "<bos>"] + sorted(words)


if __name__ == "__main__":
    preprocess()


# --------------------------------------------------------------------------- rebalancing

BALANCE_ATTRS = ("Male", "Young", "Bald", "Gray_Hair", "Blond_Hair", "Eyeglasses", "Wearing_Hat")


def balance_weights(attrs, alpha=0.5, cap=10.0):
    """Per-image sampling weights that up-weight rare attribute combinations.

    Images are grouped by their joint values of BALANCE_ATTRS; each image gets weight
    (group size)^-alpha, normalised so the average image has weight 1, then capped so no
    single image is shown more than `cap` times as often as average (limits memorisation of
    tiny groups). alpha = 0 is the natural distribution, alpha = 1 equalises groups.
    """
    cols = np.stack([attrs[:, IDX[a]] for a in BALANCE_ATTRS], 1).astype(np.int64)
    key = (cols * (1 << np.arange(cols.shape[1]))).sum(1)
    _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
    w = counts[inv].astype(np.float64) ** -alpha
    w /= w.mean()
    w = np.minimum(w, cap)
    return w / w.sum()


# --------------------------------------------------------------------------- caption-first sampling

FACET_ORDER = ("gender", "age", "expression", "glasses", "hat", "mouth", "hair", "beard",
               "bangs", "lipstick", "earrings", "tie")
VALUE_CODES = {"gender": {"man": 0, "woman": 1}, "age": {"young": 0, "older": 1},
               "expression": {"smiling": 0, "serious": 1}, "glasses": {False: 0, True: 1},
               "hat": {False: 0, True: 1}, "mouth": {"open": 0, "closed": 1},
               "hair": {"black": 0, "blond": 1, "brown": 2, "gray": 3, "bald": 4}, "beard": {False: 0, True: 1},
               "bangs": {True: 0}, "lipstick": {True: 0}, "earrings": {True: 0}, "tie": {True: 0}}


class SpecFirstSampler:
    """Caption-first rebalancing.

    1. choose which facets the caption states, as the natural pipeline would (mention plan of a random image)
    2. choose their values: group the images by those facets' values and pick a group with
       probability proportional to n^(1 - alpha) (n = group size; alpha = 0 is natural), with each
       image's rate capped at `cap` times its natural rate
    3. pick an image uniformly inside the group, and state exactly those facets

    For every caption, the images it is paired with are an unbiased sample of the images that
    match it, so p(image | caption) is the data's. Facets the caption leaves out keep their natural
    conditional rates. Only how often each caption is practised changes.
    """

    def __init__(self, attrs, alpha=0.5, cap=10.0, seed=0, cache_size=500):
        self.descs = [describe(a) for a in attrs]
        self.V = np.full((len(attrs), len(FACET_ORDER)), -1, dtype=np.int8)
        for i, d in enumerate(self.descs):
            for j, f in enumerate(FACET_ORDER):
                if f in d:
                    self.V[i, j] = VALUE_CODES[f][d[f]]
        self.alpha, self.cap, self.cache_size = alpha, cap, cache_size
        self.cache = {}
        self.rng = np.random.default_rng(seed)
        self.pyrng = random.Random(seed)

    def _groups(self, F):
        if F in self.cache:
            return self.cache[F]
        cols = self.V[:, list(F)]
        valid = np.nonzero((cols >= 0).all(1))[0]
        key = (cols[valid].astype(np.int64) * (6 ** np.arange(len(F)))).sum(1)
        _, inv, counts = np.unique(key, return_inverse=True, return_counts=True)
        order = np.argsort(inv, kind="stable")
        starts = np.concatenate([[0], np.cumsum(counts)])
        p_nat = counts / counts.sum()
        p = counts.astype(np.float64) ** (1.0 - self.alpha)
        p /= p.sum()
        for _ in range(50):  # cap then renormalise until no group exceeds cap x its natural rate
            p = np.minimum(p, self.cap * p_nat)
            p /= p.sum()
            if (p <= self.cap * p_nat * (1 + 1e-9)).all():
                break
        if len(self.cache) >= self.cache_size:
            self.cache.pop(next(iter(self.cache)))
        self.cache[F] = (valid[order].astype(np.int32), starts, counts, p)
        return self.cache[F]

    def sample(self):
        # Which facets to state follows the natural pipeline: take the mention plan of a random
        # image, so unusual facet sets (e.g. "a man with a beard wearing lipstick") stay as rare as
        # they naturally are. Only the VALUES of the stated facets are rebalanced.
        j0 = int(self.rng.integers(len(self.descs)))
        mentioned, _, opener = mention_plan(self.descs[j0], self.pyrng)
        F = tuple(j for j, f in enumerate(FACET_ORDER) if f in mentioned)
        members, starts, counts, p = self._groups(F)
        g = self.rng.choice(len(p), p=p)
        i = int(members[starts[g] + self.rng.integers(counts[g])])
        desc = self.descs[i]
        order = [f for f in desc if f not in ("gender", "age", "expression")]
        self.pyrng.shuffle(order)
        pos = render(desc, mentioned, order, opener)
        f = self.pyrng.choice([x for x in FLIPPABLE if x in mentioned])
        neg = render(flip(desc, f, self.pyrng), mentioned, order, opener)
        return i, pos, neg
