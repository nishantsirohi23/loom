"""Stage 1b analysis, exactly as pre-registered in PAPER_PLAN.md (2026-10-25): collapse-rate test on fresh seeds.

    .venv/bin/python weft_stage1b.py --root runs/weft_stage1b      # prints and writes <root>/STAGE1B_RESULTS.md

Definitions (fixed): pair accuracy = share of the held-out prompts containing that held-out pair that are fully
correct, at guidance 3; collapse = pair accuracy below 50%; collapsed run = a run with at least one collapsed pair.
Runs counted: Loom, units and Weft, seeds 8-19, evaluated on ms.test_suite(300, 1000) with 50 Euler steps and
sampling seed = training seed. Primary: one-sided Fisher exact test on collapsed runs, Weft against Loom,
alpha 0.05. Secondary: Weft against units; per-model collapse rate over run-pair cells with Wilson 95% intervals;
each run's lowest pair accuracy. Decision: confirmed if the primary p < 0.05 and Weft has at most 1 collapsed run
of 12. Every run is reported; missing runs are listed, never replaced. Do not change this file after any stage 1b
result has been seen (its SHA-256 is recorded in PAPER_PLAN.md).
"""
from __future__ import annotations

import argparse
import json
import math
import os

import numpy as np
from scipy.stats import fisher_exact

from weft import multishape as ms

MODELS = ("loom", "units", "weft")
SEEDS = range(8, 20)
W = "w=3"
THRESHOLD = 50.0
PAIRS = sorted(ms.HELDOUT)  # (cyan, square), (purple, triangle), (yellow, circle)


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def pair_accuracy(run, model, seed):
    """{pair: accuracy %} for one run; checks the evaluation protocol first."""
    problems = [f"{k}={run.get(k)} (want {v})" for k, v in
                (("model", model), ("n_per_count", 300), ("n_heldout", 1000), ("sample_steps", 50), ("seed", seed))
                if run.get(k) != v]
    if problems:
        raise SystemExit(f"{model}_s{seed}: evaluated off-protocol: {', '.join(problems)}")
    suite = ms.test_suite(300, 1000)
    if run["splits"] != [sp for _, sp in suite]:
        raise SystemExit(f"{model}_s{seed}: prompt order differs from ms.test_suite(300, 1000)")
    correct = [r[0] for r in run[f"per_prompt_{W}"]]
    out = {}
    for pair in PAIRS:
        sel = [c for c, (objs, sp) in zip(correct, suite) if sp == "heldout" and pair in objs]
        out[pair] = 100.0 * sum(sel) / len(sel)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    args = ap.parse_args()
    acc, missing = {}, []
    for model in MODELS:
        for seed in SEEDS:
            path = os.path.join(args.root, f"{model}_s{seed}", "eval.json")
            done = os.path.exists(os.path.join(args.root, f"{model}_s{seed}", "DONE"))
            if not (done and os.path.exists(path)):
                missing.append(f"{model}_s{seed}")
                continue
            with open(path) as f:
                acc[(model, seed)] = pair_accuracy(json.load(f), model, seed)

    names = [f"{c} {s}" for c, s in PAIRS]
    out = ["# Stage 1b: collapse-rate test (pre-registered in PAPER_PLAN.md)", "",
           f"{len(acc)} of {len(MODELS) * len(SEEDS)} runs finished." + (f" Missing: {', '.join(missing)}." if missing else ""),
           "", f"## Pair accuracy per run (guidance 3; collapse = below {THRESHOLD:.0f}%, in bold)", "",
           "| Run | " + " | ".join(names) + " | lowest | collapsed |", "|---" * (len(names) + 3) + "|"]
    collapsed, cells = {m: [] for m in MODELS}, {m: [0, 0] for m in MODELS}
    for model in MODELS:
        for seed in SEEDS:
            if (model, seed) not in acc:
                continue
            a = acc[(model, seed)]
            flags = [v < THRESHOLD for v in a.values()]
            collapsed[model].append(any(flags))
            cells[model][0] += sum(flags)
            cells[model][1] += len(flags)
            vals = [f"**{v:.1f}%**" if v < THRESHOLD else f"{v:.1f}%" for v in a.values()]
            out.append(f"| {model} seed {seed} | " + " | ".join(vals) + f" | {min(a.values()):.1f}% | {'yes' if any(flags) else 'no'} |")

    out += ["", "## Summary", "", "| Model | Runs | Collapsed runs | Collapsed pairs (cells) | 95% Wilson interval | Lowest pair accuracy, median (range) |",
            "|---|---|---|---|---|---|"]
    for model in MODELS:
        k, n = cells[model]
        lows = [min(acc[(model, s)].values()) for s in SEEDS if (model, s) in acc]
        lo, hi = wilson(k, n)
        low_txt = f"{np.median(lows):.1f}% ({min(lows):.1f}-{max(lows):.1f}%)" if lows else "n/a"
        out.append(f"| {model} | {len(collapsed[model])} | {sum(collapsed[model])} | {k} of {n} | "
                   f"{lo:.1f}-{hi:.1f}% | {low_txt} |")

    def fisher(a, b):
        ra, rb = collapsed[a], collapsed[b]
        if not ra or not rb:
            return float("nan")
        table = [[sum(rb), len(rb) - sum(rb)], [sum(ra), len(ra) - sum(ra)]]  # rows: the other model, Weft
        return fisher_exact(table, alternative="greater")[1]

    p1, p2 = fisher("weft", "loom"), fisher("weft", "units")
    out += ["", "## Tests (one-sided Fisher exact on collapsed runs)", "",
            f"- Primary, Weft vs Loom: p = {p1:.4f}", f"- Secondary, Weft vs units: p = {p2:.4f}", "", "## Decision", ""]
    weft_collapsed = sum(collapsed["weft"])
    complete = not missing
    if p1 == p1 and p1 < 0.05 and weft_collapsed <= 1:
        verdict = "**Reliability claim confirmed**"
        verdict += (" and credited to routing (secondary test p < 0.05)." if p2 < 0.05 else
                    ", but not credited to routing: Weft vs units is not significant, so separate phrase encoding may explain it.")
    else:
        verdict = "**Not confirmed**: " + ("primary p is not below 0.05" if not (p1 == p1 and p1 < 0.05)
                                           else f"Weft has {weft_collapsed} collapsed runs (at most 1 allowed)") + "."
    out.append(verdict + ("" if complete else " Provisional: some runs are missing (listed above)."))
    text = "\n".join(out)
    print(text)
    os.makedirs(args.root, exist_ok=True)
    with open(os.path.join(args.root, "STAGE1B_RESULTS.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
