"""MultiShape: ShapeWorld scenes with a list of 1-6 objects, for the Weft kill test (WEFT.md section 4).

Each scene is a set of distinct (colour, shape) objects. The caption lists them in random order:
    "a red circle and a blue square and a green triangle"
Training uses 1-3 objects and never shows the held-out colour-shape pairs; the test suite asks for
1-6 objects (length generalisation) and for held-out pairs (compositional generalisation).

Two text formats come from the same scene:
  full caption  token ids for the Loom baseline (one sequence, every token sees every token)
  entity units  one "a <colour> <shape>" unit per object, for Weft (encoded separately)
Scoring reuses ShapeWorld's programmatic checker (palette match + connected components).
"""
from __future__ import annotations

import random

import numpy as np

from loom.checker import detect
from loom.data import COLORS, HELDOUT, SHAPES, Obj, _place, render

MAX_OBJ = 6
TRAIN_MAX_OBJ = 3
UNIT_LEN = 3                      # "a red circle"
FULL_LEN = 1 + 4 * MAX_OBJ        # <bos> + "a c s" per object + "and" between objects (one spare)
R_RANGE = (3.8, 5.5)              # same object sizes for every object count, so only the count changes

PAIRS = [(c, s) for c in COLORS for s in SHAPES]
TRAIN_PAIRS = [p for p in PAIRS if p not in HELDOUT]
VOCAB = ["<pad>", "<bos>", "<ent>", "a", "and"] + list(COLORS) + list(SHAPES)
STOI = {w: i for i, w in enumerate(VOCAB)}
PAD, BOS, ENT = 0, 1, 2


def layout_scene(objs, rng, tries=60):
    for _ in range(tries):
        placed = [Obj(c, s, rng.uniform(*R_RANGE), 0.0, 0.0) for c, s in objs]
        if _place(placed, rng, tries=400):
            return placed
    raise RuntimeError(f"could not lay out {objs}")


def full_caption(objs):
    return " and ".join(f"a {c} {s}" for c, s in objs)


def encode_full(objs_list):
    """Loom baseline: (B, FULL_LEN) ids and mask. An empty list = unconditional (<bos> only)."""
    ids = np.zeros((len(objs_list), FULL_LEN), dtype=np.int64)
    mask = np.zeros((len(objs_list), FULL_LEN), dtype=bool)
    for i, objs in enumerate(objs_list):
        toks = [BOS] + ([STOI[w] for w in full_caption(objs).split()] if objs else [])
        ids[i, :len(toks)] = toks
        mask[i, :len(toks)] = True
    return ids, mask


def encode_units(objs_list, rng, pool):
    """Weft: unit ids (B, MAX_OBJ, UNIT_LEN), presence (B, MAX_OBJ) and pointer indices
    (B, MAX_OBJ): a fresh random identity from a pool of `pool` vectors for every unit."""
    B = len(objs_list)
    units = np.zeros((B, MAX_OBJ, UNIT_LEN), dtype=np.int64)
    present = np.zeros((B, MAX_OBJ), dtype=bool)
    ptr = np.zeros((B, MAX_OBJ), dtype=np.int64)
    for i, objs in enumerate(objs_list):
        ptr[i] = rng.sample(range(pool), MAX_OBJ)
        for k, (c, s) in enumerate(objs):
            units[i, k] = (STOI["a"], STOI[c], STOI[s])
            present[i, k] = True
    return units, present, ptr


def draw_scene(rng, n, pairs):
    return rng.sample(pairs, n)


def make_batch(rng, batch, pool, max_obj=TRAIN_MAX_OBJ, pairs=TRAIN_PAIRS):
    scenes, images = [], []
    for _ in range(batch):
        objs = draw_scene(rng, rng.randint(1, max_obj), pairs)
        images.append(render(layout_scene(objs, rng), bg=rng.uniform(10, 40)))
        scenes.append(objs)
    ids, mask = encode_full(scenes)
    units, present, ptr = encode_units(scenes, rng, pool)
    return np.stack(images), ids, mask, units, present, ptr


def test_suite(n_per_count=100, n_heldout=100, seed=4321):
    """[(objs, split)]: n_per_count prompts for each count 1..6 from training pairs, plus
    n_heldout prompts of 2-3 objects that each include at least one held-out pair."""
    rng = random.Random(seed)
    suite = [(draw_scene(rng, n, TRAIN_PAIRS), f"n{n}") for n in range(1, MAX_OBJ + 1) for _ in range(n_per_count)]
    heldout = sorted(HELDOUT)
    for _ in range(n_heldout):
        n = rng.choice((2, 3))
        objs = [rng.choice(heldout)] + rng.sample(TRAIN_PAIRS, n - 1)
        rng.shuffle(objs)
        suite.append((objs, "heldout"))
    return suite


def score_image(objs, img):
    """correct: exactly the requested objects, nothing else. recall: share of requested objects
    found. swap: right colours and right shapes are all there but bound to each other wrongly."""
    found = [(d.color, d.shape) for d in detect(img)]
    want = list(objs)
    left = list(found)
    hit = 0
    for o in want:
        if o in left:
            left.remove(o)
            hit += 1
    correct = hit == len(want) and not left
    swap = (not correct and len(found) == len(want)
            and sorted(c for c, _ in found) == sorted(c for c, _ in want)
            and sorted(s for _, s in found) == sorted(s for _, s in want))
    return {"correct": correct, "recall": hit / len(want), "extra": len(left), "swap": swap}
