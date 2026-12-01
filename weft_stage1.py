"""Combine Weft stage-1 jobs (<root>/<model>_s<seed>/eval.json) into one report: per-model means and seed spread,
bootstrap 95% intervals over prompts, Weft's routing accuracy, and the stage-1 decision rule of PAPER_PLAN.md.

    python weft_stage1.py --root /content/drive/MyDrive/weft_stage1      # prints and writes <root>/STAGE1_RESULTS.md
    python weft_stage1.py --root runs/weft_stage1 --unzip ~/Downloads/session*_results.zip   # on the Mac

Each of the 15 Colab sessions downloads session<NN>_results.zip. --unzip
extracts them all into --root (each zip holds only its own <model>_s<seed>/ folders) before combining.
Works on whatever jobs have finished so far and lists the missing ones.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import zipfile

import numpy as np

MODELS = ("loom", "units", "weft", "compose")
EXPECTED = [(m, s) for m in ("loom", "units", "weft") for s in range(8)] + [("compose", s) for s in range(6)]
SPLITS = ("n1", "n2", "n3", "n4", "n5", "n6", "heldout")
LABEL = {"heldout": "held-out pairs (2-3 obj.)", **{f"n{k}": f"{k} object{'s' if k > 1 else ''}" for k in range(1, 7)}}


def load(root):
    runs = {}
    for path in glob.glob(os.path.join(root, "*_s*", "eval.json")):
        m = re.fullmatch(r"(\w+)_s(\d+)", os.path.basename(os.path.dirname(path)))
        if m and m.group(1) in MODELS:
            with open(path) as f:
                runs[(m.group(1), int(m.group(2)))] = json.load(f)
    return runs


def correct_by_split(run, w):
    """split -> array of per-prompt correctness (0/1) at guidance w."""
    rows = np.array([r[0] for r in run[f"per_prompt_w={w:g}"]], dtype=float)
    splits = np.array(run["splits"])
    return {sp: rows[splits == sp] for sp in SPLITS if (splits == sp).any()}


def bootstrap_ci(per_seed, reps=2000, seed=0):
    """95% interval for the mean over seeds, resampling prompts within each seed."""
    rng = np.random.default_rng(seed)
    means = np.mean([rng.choice(v, (reps, len(v))).mean(1) for v in per_seed], axis=0)
    return np.percentile(means, [2.5, 97.5])


def report(runs, w):
    lines = [f"### Prompt-level accuracy, guidance {w:g} (mean over seeds, ±SD across seeds, [95% bootstrap interval])", "",
             "| Prompt | " + " | ".join(MODELS) + " |", "|---" * (len(MODELS) + 1) + "|"]
    acc = {}  # (model, split) -> {seed: accuracy}
    for model in MODELS:
        for (m, s), run in runs.items():
            if m == model:
                for sp, v in correct_by_split(run, w).items():
                    acc.setdefault((model, sp), {})[s] = v
    for sp in SPLITS:
        cells = []
        for model in MODELS:
            per = acc.get((model, sp), {})
            if not per:
                cells.append("n/a")
                continue
            vals = [100 * v.mean() for v in per.values()]
            lo, hi = 100 * bootstrap_ci(list(per.values()))
            sd = f" ±{np.std(vals, ddof=1):.1f}" if len(vals) > 1 else ""
            cells.append(f"{np.mean(vals):.1f}%{sd} [{lo:.0f}-{hi:.0f}] (n={len(vals)})")
        lines.append(f"| {LABEL[sp]} | " + " | ".join(cells) + " |")
    weft_routes = [r[f"routing_w={w:g}"] for (m, _), r in runs.items() if m == "weft" and f"routing_w={w:g}" in r]
    if weft_routes:
        def route_cell(sp):
            v = [r[sp] for r in weft_routes if sp in r and r[sp] == r[sp]]  # r[sp] == r[sp] drops nan
            return f"{LABEL[sp]} {100 * np.mean(v):.0f}%" if v else f"{LABEL[sp]} n/a"
        lines += ["", f"Weft routing accuracy (share of each found object's tokens routed to its own unit, t ≈ 0.6), "
                      f"mean over {len(weft_routes)} seed(s): " + ", ".join(route_cell(sp) for sp in SPLITS)]
    return lines, acc


def noise_report(root, runs, w=3):
    """Held-out accuracy: spread across training seeds vs sampling noise (the same checkpoint scored twice with
    different noise, eval_resample.json). Sampling SD = sqrt(mean(difference^2) / 2)."""
    lines = []
    for model in MODELS:
        seeds = [100 * correct_by_split(r, w)["heldout"].mean() for (m, _), r in runs.items() if m == model]
        diffs = []
        for (m, s), run in runs.items():
            path = os.path.join(root, f"{m}_s{s}", "eval_resample.json")
            if m == model and os.path.exists(path):
                with open(path) as f:
                    again = json.load(f)
                diffs.append(100 * (correct_by_split(run, w)["heldout"].mean() - correct_by_split(again, w)["heldout"].mean()))
        if len(seeds) >= 2 and diffs:
            lines.append(f"- {model}: seed-to-seed SD {np.std(seeds, ddof=1):.1f} points over {len(seeds)} seeds; "
                         f"sampling-noise SD {np.sqrt(np.mean(np.square(diffs)) / 2):.1f} points "
                         f"({len(diffs)} checkpoint(s) scored twice)")
    return lines


def decision(acc):
    """PAPER_PLAN.md stage 1, at guidance 3 on held-out pairs."""
    def per_seed(model):
        return {s: 100 * v.mean() for s, v in acc.get((model, "heldout"), {}).items()}
    weft, units, loom = per_seed("weft"), per_seed("units"), per_seed("loom")
    common = sorted(set(weft) & set(units) & set(loom))
    if len(common) < 3:
        return [f"**Decision: not yet.** The rule needs at least 3 seeds with loom, units and weft all finished; "
                f"have {len(common)} ({common})."]
    d_wu = np.array([weft[s] - units[s] for s in common])
    d_wl = np.array([weft[s] - loom[s] for s in common])
    gap, sd = d_wu.mean(), d_wu.std(ddof=1)
    lines = [f"Over seeds {common}: Weft minus units on held-out pairs = {gap:+.1f} points (seed SD {sd:.1f}); "
             f"Weft minus Loom = {d_wl.mean():+.1f} points."]
    if d_wl.mean() < 20:
        verdict = "**Stop.** Weft's held-out gain over Loom is below 20 points."
    elif gap >= 10 and gap > 2 * sd:
        verdict = "**Main claim survives:** routing beats separate encoding alone by at least 10 points, beyond 2 SD."
    else:
        verdict = "**Analysis claim:** units is within the margin of Weft, so routing is not shown to be the cause."
    return lines + [verdict]


def unzip(paths, root):
    """Extract session result zips into root. Only <model>_s<seed>/<file> entries are accepted."""
    os.makedirs(root, exist_ok=True)
    seen = {}
    for path in paths:
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if not n.endswith("/")]
            bad = [n for n in names if not re.fullmatch(r"\w+_s\d+/[\w.\-]+", n)]
            if bad:
                raise SystemExit(f"{path}: unexpected entries {bad[:3]}; not extracting it")
            jobs = sorted({n.split("/")[0] for n in names})
            for j in jobs:
                if j in seen:
                    print(f"note: {j} is in both {seen[j]} and {path}; keeping the copy from {path}")
                seen[j] = path
            z.extractall(root, members=names)
            print(f"{os.path.basename(path)}: {', '.join(jobs)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--unzip", nargs="*", default=[], help="session result zips to extract into --root first")
    args = ap.parse_args()
    if args.unzip:
        unzip(args.unzip, args.root)
    runs = load(args.root)
    missing = [f"{m}_s{s}" for m, s in EXPECTED if (m, s) not in runs]
    out = ["# Weft stage 1 results", "",
           f"{len(runs)} of {len(EXPECTED)} jobs finished." + (f" Missing: {', '.join(missing)}." if missing else ""), ""]
    acc3 = None
    for w in (3, 1):
        lines, acc = report(runs, w)
        out += lines + [""]
        if w == 3:
            acc3 = acc
    noise = noise_report(args.root, runs)
    if noise:
        out += ["### Held-out pairs, guidance 3: seed spread vs sampling noise", ""] + noise + [""]
    out += ["## Decision (PAPER_PLAN.md, stage 1, guidance 3)", ""] + decision(acc3)
    text = "\n".join(out)
    print(text)
    with open(os.path.join(args.root, "STAGE1_RESULTS.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
