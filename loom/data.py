"""ShapeWorld: a procedural, compositional text-to-image dataset.

Every image is rendered from a symbolic scene spec, which gives us three things
real web data cannot:
  1. exact captions (no caption noise),
  2. hard-negative captions built by editing the spec (swap attributes, flip a
     relation, change a count), used by the binding-margin loss,
  3. programmatic scoring of generated images (see checker.py), a GenEval-style
     benchmark with known ground truth.

Some (color, shape) pairs are held out of training entirely, so we can measure
compositional generalisation: can the model draw a "purple triangle" if it has
only ever seen purple things and triangles separately?
"""
from __future__ import annotations

import random
from dataclasses import dataclass

import numpy as np

RES = 64
SUPERSAMPLE = 4  # render at 4x and box-filter down for anti-aliased edges

COLORS = {
    "red": (230, 50, 50),
    "yellow": (240, 210, 40),
    "green": (40, 180, 70),
    "cyan": (40, 205, 215),
    "blue": (50, 95, 240),
    "purple": (160, 70, 225),
    "white": (235, 235, 235),
}
SHAPES = ("circle", "square", "triangle")
PLURALS = {"circle": "circles", "square": "squares", "triangle": "triangles"}
NUMBERS = {1: "one", 2: "two", 3: "three", 4: "four"}
SIZE_RANGES = {"small": (4.5, 6.0), "large": (8.0, 10.0)}
SIZE_WORDS = {"small": ("small", "tiny"), "large": ("large", "big")}
RELATIONS = {
    "left": ("to the left of", "left of"),
    "right": ("to the right of", "right of"),
    "above": ("above", "over"),
    "below": ("below", "under"),
}
OPPOSITE = {"left": "right", "right": "left", "above": "below", "below": "above"}
HELDOUT = frozenset({("purple", "triangle"), ("yellow", "circle"), ("cyan", "square")})

# Bounding radius of each shape relative to its size parameter r. All shapes are
# drawn with equal area (pi r^2) so size words mean the same thing for each.
EXTENT = {"circle": 1.0, "square": 1.26, "triangle": 1.56}
_SQ_HALF = 0.5 * np.sqrt(np.pi)                       # square half-side for area pi r^2
_TRI_R = np.sqrt(4 * np.pi / (3 * np.sqrt(3)))         # triangle circumradius for area pi r^2


@dataclass(frozen=True)
class Spec:
    """Symbolic meaning of a caption.

    kind  : "single" | "pair" | "count"
    objs  : ((color, shape),) or ((color, shape), (color, shape)) for pairs
    sizes : size word per entry in objs ("small" | "large" | None = unspecified)
    rel   : for pairs, relation of objs[0] with respect to objs[1]
    count : for count scenes, number of identical objects
    """

    kind: str
    objs: tuple
    sizes: tuple
    rel: str | None = None
    count: int = 1

    def canonical(self):
        """Meaning-preserving normal form ("A left of B" == "B right of A")."""
        if self.kind == "pair" and self.rel in ("right", "below"):
            return ("pair", (self.objs[1], self.objs[0]), (self.sizes[1], self.sizes[0]),
                    OPPOSITE[self.rel], 1)
        if self.kind == "count" and self.count == 1:
            return ("single", self.objs, self.sizes, None, 1)
        return (self.kind, self.objs, self.sizes, self.rel, self.count)


# --------------------------------------------------------------------------- captions

def _noun_phrase(obj, size, rng):
    color, shape = obj
    words = ["a"]
    if size is not None:
        words.append(rng.choice(SIZE_WORDS[size]))
    words += [color, shape]
    return " ".join(words)


def caption(spec: Spec, rng: random.Random) -> str:
    """Render a spec to text with randomised but meaning-preserving phrasing."""
    if spec.kind == "single" or (spec.kind == "count" and spec.count == 1):
        return _noun_phrase(spec.objs[0], spec.sizes[0], rng)
    if spec.kind == "count":
        color, shape = spec.objs[0]
        words = [NUMBERS[spec.count]]
        if spec.sizes[0] is not None:
            words.append(rng.choice(SIZE_WORDS[spec.sizes[0]]))
        words += [color, PLURALS[shape]]
        return " ".join(words)
    a = _noun_phrase(spec.objs[0], spec.sizes[0], rng)
    b = _noun_phrase(spec.objs[1], spec.sizes[1], rng)
    if rng.random() < 0.5:
        return f"{a} {rng.choice(RELATIONS[spec.rel])} {b}"
    return f"{b} {rng.choice(RELATIONS[OPPOSITE[spec.rel]])} {a}"


def vocabulary():
    words = {"a"}
    for ws in SIZE_WORDS.values():
        words.update(ws)
    words.update(COLORS)
    words.update(SHAPES)
    words.update(PLURALS.values())
    words.update(NUMBERS.values())
    for phrases in RELATIONS.values():
        for p in phrases:
            words.update(p.split())
    return ["<pad>", "<bos>"] + sorted(words)


# --------------------------------------------------------------------------- spec sampling

def _random_obj(rng, allow_heldout):
    while True:
        obj = (rng.choice(list(COLORS)), rng.choice(SHAPES))
        if allow_heldout or obj not in HELDOUT:
            return obj


def _random_size(rng, p_specified=0.4):
    return rng.choice(("small", "large")) if rng.random() < p_specified else None


def sample_spec(rng, allow_heldout=False, kind_probs=(0.3, 0.5, 0.2)):
    kind = rng.choices(("single", "pair", "count"), weights=kind_probs)[0]
    if kind == "single":
        return Spec("single", (_random_obj(rng, allow_heldout),), (_random_size(rng),))
    if kind == "count":
        size = "small" if rng.random() < 0.3 else None
        return Spec("count", (_random_obj(rng, allow_heldout),), (size,), count=rng.choice((2, 3, 4)))
    a = _random_obj(rng, allow_heldout)
    b = _random_obj(rng, allow_heldout)
    while b == a:
        b = _random_obj(rng, allow_heldout)
    return Spec("pair", (a, b), (_random_size(rng), _random_size(rng)), rel=rng.choice(list(RELATIONS)))


def negative_spec(spec: Spec, rng, allow_heldout=False):
    """A minimal edit of the spec that changes its meaning: the hard negative.

    These are exactly the confusions a bag-of-words text encoder cannot tell
    apart: swapped attribute binding, flipped relation, wrong count.
    """
    for _ in range(50):
        if spec.kind == "pair":
            (ca, sa), (cb, sb) = spec.objs
            options = ["flip_rel", "recolor"]
            if ca != cb:
                options.append("swap_color")
            if sa != sb:
                options.append("swap_shape")
            op = rng.choice(options)
            if op == "swap_color":
                neg = Spec("pair", ((cb, sa), (ca, sb)), spec.sizes, spec.rel)
            elif op == "swap_shape":
                neg = Spec("pair", ((ca, sb), (cb, sa)), spec.sizes, spec.rel)
            elif op == "flip_rel":
                neg = Spec("pair", spec.objs, spec.sizes, OPPOSITE[spec.rel])
            else:
                i = rng.randrange(2)
                objs = list(spec.objs)
                objs[i] = (rng.choice([c for c in COLORS if c != objs[i][0]]), objs[i][1])
                if objs[0] == objs[1]:
                    continue
                neg = Spec("pair", tuple(objs), spec.sizes, spec.rel)
        elif spec.kind == "count":
            color, shape = spec.objs[0]
            if rng.random() < 0.6:
                n = rng.choice([k for k in NUMBERS if k != spec.count])
                neg = Spec("count", spec.objs, spec.sizes, count=n)
            else:
                c2 = rng.choice([c for c in COLORS if c != color])
                neg = Spec("count", ((c2, shape),), spec.sizes, count=spec.count)
        else:
            color, shape = spec.objs[0]
            if rng.random() < 0.5:
                obj = (rng.choice([c for c in COLORS if c != color]), shape)
            else:
                obj = (color, rng.choice([s for s in SHAPES if s != shape]))
            neg = Spec("single", (obj,), spec.sizes)
        if not allow_heldout and any(o in HELDOUT for o in neg.objs):
            continue
        if neg.canonical() != spec.canonical():
            return neg
    raise RuntimeError(f"could not build a negative for {spec}")


# --------------------------------------------------------------------------- layout & rendering

@dataclass
class Obj:
    color: str
    shape: str
    r: float
    cx: float
    cy: float

    @property
    def rho(self):
        return self.r * EXTENT[self.shape]


def relation_holds(a: Obj, b: Obj, rel: str, margin: float = 0.0) -> bool:
    """Is `a` <rel> `b`? Image y grows downward."""
    dx, dy = b.cx - a.cx, b.cy - a.cy
    if rel == "left":
        return dx > margin and abs(dx) > abs(dy)
    if rel == "right":
        return -dx > margin and abs(dx) > abs(dy)
    if rel == "above":
        return dy > margin and abs(dy) > abs(dx)
    if rel == "below":
        return -dy > margin and abs(dy) > abs(dx)
    raise ValueError(rel)


def _radius(size, rng, count=1):
    if size is not None:
        return rng.uniform(*SIZE_RANGES[size])
    hi = 10.0 if count == 1 else (8.0 if count == 2 else 6.5)
    return rng.uniform(4.5, hi)


def _place(objs, rng, constraint=None, tries=400):
    for _ in range(tries):
        for o in objs:
            pad = o.rho + 1.5
            o.cx = rng.uniform(pad, RES - pad)
            o.cy = rng.uniform(pad, RES - pad)
        ok = all(
            np.hypot(p.cx - q.cx, p.cy - q.cy) > p.rho + q.rho + 2.0
            for i, p in enumerate(objs) for q in objs[i + 1:]
        )
        if ok and (constraint is None or constraint(objs)):
            return True
    return False


def layout(spec: Spec, rng) -> list[Obj]:
    for _ in range(20):
        if spec.kind == "pair":
            objs = [Obj(c, s, _radius(z, rng), 0, 0) for (c, s), z in zip(spec.objs, spec.sizes)]
            ok = _place(objs, rng, lambda o: relation_holds(o[0], o[1], spec.rel, margin=6.0))
        else:
            (c, s), z = spec.objs[0], spec.sizes[0]
            objs = [Obj(c, s, _radius(z, rng, spec.count), 0, 0) for _ in range(spec.count)]
            ok = _place(objs, rng)
        if ok:
            return objs
    raise RuntimeError(f"could not lay out {spec}")


_SS = RES * SUPERSAMPLE
_COORDS = (np.arange(_SS, dtype=np.float32) + 0.5) / SUPERSAMPLE


def _mask(shape, dx, dy, r):
    if shape == "circle":
        return dx * dx + dy * dy <= r * r
    if shape == "square":
        h = _SQ_HALF * r
        return (np.abs(dx) <= h) & (np.abs(dy) <= h)
    R = _TRI_R * r  # equilateral, pointing up, centroid at origin
    return (dy <= 0.5 * R) & (np.sqrt(3.0) * np.abs(dx) <= dy + R)


def render(objs: list[Obj], bg: float) -> np.ndarray:
    canvas = np.full((_SS, _SS, 3), bg, dtype=np.float32)
    for o in objs:
        x0 = max(0, int((o.cx - o.rho - 1) * SUPERSAMPLE))
        x1 = min(_SS, int((o.cx + o.rho + 1) * SUPERSAMPLE) + 1)
        y0 = max(0, int((o.cy - o.rho - 1) * SUPERSAMPLE))
        y1 = min(_SS, int((o.cy + o.rho + 1) * SUPERSAMPLE) + 1)
        dx = _COORDS[x0:x1][None, :] - o.cx
        dy = _COORDS[y0:y1][:, None] - o.cy
        m = _mask(o.shape, dx, dy, o.r)
        canvas[y0:y1, x0:x1][m] = COLORS[o.color]
    img = canvas.reshape(RES, SUPERSAMPLE, RES, SUPERSAMPLE, 3).mean(axis=(1, 3))
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- tokenizer & batches

class Tokenizer:
    def __init__(self, max_len=16, vocab=None):
        self.itos = vocab or vocabulary()
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.max_len = max_len
        self.pad, self.bos = 0, 1

    def encode(self, texts):
        """Returns (ids, mask) as int64/bool numpy arrays. Empty text = unconditional."""
        ids = np.zeros((len(texts), self.max_len), dtype=np.int64)
        mask = np.zeros((len(texts), self.max_len), dtype=bool)
        for i, t in enumerate(texts):
            toks = [self.bos] + [self.stoi[w] for w in t.split()]
            toks = toks[: self.max_len]
            ids[i, : len(toks)] = toks
            mask[i, : len(toks)] = True
        return ids, mask


class ShapeWorld:
    """Infinite stream of (image, caption, hard-negative caption) triples."""

    def __init__(self, seed=0, allow_heldout=False):
        self.rng = random.Random(seed)
        self.allow_heldout = allow_heldout

    def sample(self, n, with_negatives=True):
        images, caps, negs, specs = [], [], [], []
        for _ in range(n):
            spec = sample_spec(self.rng, self.allow_heldout)
            objs = layout(spec, self.rng)
            images.append(render(objs, bg=self.rng.uniform(10, 40)))
            caps.append(caption(spec, self.rng))
            if with_negatives:
                negs.append(caption(negative_spec(spec, self.rng, self.allow_heldout), self.rng))
            specs.append(spec)
        return np.stack(images), caps, negs, specs


def eval_suite(seed=1234, n_single=60, n_pair=160, n_count=80, n_heldout=60):
    """Fixed prompt set: in-distribution prompts plus prompts that use held-out pairs."""
    rng = random.Random(seed)
    suite = []

    def draw(kind, heldout):
        while True:
            probs = {"single": (1, 0, 0), "pair": (0, 1, 0), "count": (0, 0, 1)}[kind]
            spec = sample_spec(rng, allow_heldout=True, kind_probs=probs)
            has_ho = any(o in HELDOUT for o in spec.objs)
            if has_ho == heldout:
                return spec

    for kind, n in (("single", n_single), ("pair", n_pair), ("count", n_count)):
        suite += [(draw(kind, False), "in-dist") for _ in range(n)]
    for i in range(n_heldout):
        suite.append((draw("single" if i < n_heldout // 3 else "pair", True), "held-out"))
    return [(spec, caption(spec, rng), split) for spec, split in suite]
