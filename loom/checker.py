"""Programmatic scorer for generated ShapeWorld images (a GenEval-style check).

detect(): palette-match each pixel, take 4-connected components per colour,
          classify each component's shape from (fill ratio, centroid offset) and,
          for circle vs square, the diagonal ratio of its anti-aliased coverage.
score():  compare detections with the prompt's symbolic Spec.

Edge pixels (blends with the background) are ignored by the palette distance
threshold, so components are built from confident "core" pixels only. At 8-11 px a
circle's core is a square missing its corner pixels, so circle vs square looks at
the edge pixels' partial coverage instead (coverage, diagonal_ratio).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .data import COLORS, OPPOSITE, Obj, Spec, relation_holds

_NAMES = list(COLORS)
_PALETTE = np.array([COLORS[c] for c in _NAMES], dtype=np.float32)


@dataclass
class Det:
    color: str
    shape: str
    cx: float
    cy: float
    area: int

    def as_obj(self):
        return Obj(self.color, self.shape, 0.0, self.cx, self.cy)


def _components(mask):
    h, w = mask.shape
    seen = np.zeros_like(mask)
    comps = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        q = deque([(y0, x0)])
        seen[y0, x0] = True
        pts = []
        while q:
            y, x = q.popleft()
            pts.append((y, x))
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    q.append((ny, nx))
        comps.append(np.array(pts))
    return comps


def shape_features(pts):
    """fill ratio of the bbox, aspect h/w, vertical centroid offset."""
    ys, xs = pts[:, 0], pts[:, 1]
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    h, w = y1 - y0 + 1, x1 - x0 + 1
    fill = len(pts) / float(h * w)
    aspect = h / float(w)
    off = (ys.mean() - (y0 + y1) / 2.0) / h
    return fill, aspect, off


def coverage(px, pts, color, bg, tau=70.0):
    """Anti-aliased coverage (alpha) of one component over its bbox plus a 1 px ring: the projection
    of (pixel - bg) onto (colour - bg), scaled so the component's interior is 1. Pixels off that
    line (another colour) count as 0."""
    h, w = px.shape[:2]
    y0, x0 = max(pts[:, 0].min() - 1, 0), max(pts[:, 1].min() - 1, 0)
    y1, x1 = min(pts[:, 0].max() + 2, h), min(pts[:, 1].max() + 2, w)
    core = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    core[pts[:, 0] - y0, pts[:, 1] - x0] = True
    p = np.pad(core, 1)
    near = np.zeros_like(core)
    for dy in range(3):
        for dx in range(3):
            near |= p[dy:dy + core.shape[0], dx:dx + core.shape[1]]
    inner = core & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    v = np.asarray(COLORS[color], dtype=np.float32) - bg
    q = px[y0:y1, x0:x1] - bg
    a = q @ v / float(v @ v)
    resid = np.linalg.norm(q - a[..., None] * v, axis=-1)
    level = float(np.median(a[inner])) if inner.any() else 1.0
    return np.where(near & (resid < tau), np.clip(a / max(level, 1e-3), 0.0, 1.0), 0.0)


def diagonal_ratio(a):
    """Width along the two diagonals over width along the axes, each width = sum over lines of the
    line's max alpha. A disc scores sqrt(2), an axis-aligned square 2. Measured: rendered circles
    1.38-1.45, squares 1.79-1.89; generated circles 1.31-1.58 (some bulge towards a rounded square),
    squares 1.66-1.93 (some have pinched sides, which fill ratio confuses with circles; this does not)."""
    H, W = a.shape
    ys, xs = np.mgrid[0:H, 0:W]
    d1 = np.zeros(H + W - 1)
    d2 = np.zeros(H + W - 1)
    np.maximum.at(d1, (ys + xs).ravel(), a.ravel())
    np.maximum.at(d2, (xs - ys + H - 1).ravel(), a.ravel())
    return float((d1.sum() + d2.sum()) / max(a.max(0).sum() + a.max(1).sum(), 1e-6))


def classify_shape(pts, diag):
    """diag: diagonal_ratio() of the same component's coverage."""
    fill, aspect, off = shape_features(pts)
    if off > 0.07 or fill < 0.62:
        return "triangle"  # centroid sits low in the bbox: apex up, base down
    return "square" if diag > 1.62 else "circle"


def detect(img: np.ndarray, tau: float = 70.0, min_area: int = 10, return_pts: bool = False) -> list[Det]:
    """return_pts: also return each detection's core pixels, as (Det, (n, 2) array of y, x) pairs."""
    px = img.astype(np.float32)
    d = np.linalg.norm(px[:, :, None, :] - _PALETTE[None, None], axis=-1)
    nearest, dist = d.argmin(-1), d.min(-1)
    bg = np.median(px[dist >= tau], axis=0) if (dist >= tau).any() else np.zeros(3, dtype=np.float32)
    dets = []
    for k, name in enumerate(_NAMES):
        mask = (dist < tau) & (nearest == k)
        if not mask.any():
            continue
        for pts in _components(mask):
            if len(pts) < min_area:
                continue
            shape = classify_shape(pts, diagonal_ratio(coverage(px, pts, name, bg, tau)))
            det = Det(name, shape, float(pts[:, 1].mean()) + 0.5, float(pts[:, 0].mean()) + 0.5, len(pts))
            dets.append((det, pts) if return_pts else det)
    return dets


def score(spec: Spec, dets: list[Det]) -> dict:
    """correct: image fully satisfies the prompt.
    objects: right objects present (pairs: ignoring their arrangement).
    swap:    pairs only, colours present but bound to the wrong shapes."""
    found = sorted((d.color, d.shape) for d in dets)
    out = {"correct": False, "objects": False, "swap": False}
    if spec.kind == "single":
        out["objects"] = out["correct"] = found == [spec.objs[0]]
    elif spec.kind == "count":
        out["objects"] = out["correct"] = found == [spec.objs[0]] * spec.count
    else:
        (ca, sa), (cb, sb) = spec.objs
        out["objects"] = found == sorted(spec.objs)
        swapped = sorted([(cb, sa), (ca, sb)])
        out["swap"] = (ca != cb and sa != sb) and found == swapped
        if out["objects"]:
            a = next(d for d in dets if (d.color, d.shape) == spec.objs[0])
            b = next(d for d in dets if (d.color, d.shape) == spec.objs[1])
            out["correct"] = relation_holds(a.as_obj(), b.as_obj(), spec.rel)
    return out


def evaluate(images: np.ndarray, suite) -> dict:
    """images: (N, H, W, 3) uint8 aligned with suite entries (spec, caption, split)."""
    rows = []
    for img, (spec, _, split) in zip(images, suite):
        s = score(spec, detect(img))
        rows.append((spec.kind, split, s))

    def acc(pred, key="correct"):
        sel = [s[key] for k, sp, s in rows if pred(k, sp)]
        return (sum(sel) / len(sel)) if sel else float("nan")

    return {
        "overall": acc(lambda k, sp: True),
        "single": acc(lambda k, sp: k == "single" and sp == "in-dist"),
        "pair_objects": acc(lambda k, sp: k == "pair" and sp == "in-dist", "objects"),
        "pair_relation": acc(lambda k, sp: k == "pair" and sp == "in-dist"),
        "pair_swap_rate": acc(lambda k, sp: k == "pair" and sp == "in-dist", "swap"),
        "count": acc(lambda k, sp: k == "count" and sp == "in-dist"),
        "heldout": acc(lambda k, sp: sp == "held-out"),
    }
