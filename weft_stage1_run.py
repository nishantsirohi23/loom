"""Run one Weft stage-1 job (PAPER_PLAN.md): optionally reuse an earlier checkpoint, train (resumable), then
evaluate on the larger prompt set. Safe to rerun: a finished job is skipped, a stopped one resumes.

    python weft_stage1_run.py --root /content/drive/MyDrive/weft_stage1 --model weft --seed 1
    python weft_stage1_run.py --root ... --model weft --seed 0 --reuse /content/drive/MyDrive/weft_test/weft/ckpt.pt
    python weft_stage1_run.py --root ... --model weft --seed 1 --resample    # after DONE: score again, new noise

Everything goes to <root>/<model>_s<seed>/: checkpoint, eval.json, samples, job.log, and DONE when finished.
--resample scores the finished checkpoint once more with different sampling noise (eval_resample.json), which
separates sampling noise from seed-to-seed variation.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import torch


def log(msg):
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--model", choices=("loom", "units", "weft", "compose"), required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--reuse", default="", help="earlier checkpoint of the same model and seed to start from")
    ap.add_argument("--local", default="/content", help="fast local disk for checkpoints")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--n_per_count", type=int, default=300)
    ap.add_argument("--n_heldout", type=int, default=1000)
    ap.add_argument("--resample", action="store_true", help="score the finished checkpoint again with new noise")
    ap.add_argument("--extra_train", default="", help="extra flags for weft_exp.py train (local tests)")
    ap.add_argument("--extra_eval", default="", help="extra flags for weft_exp.py eval (local tests)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    run = os.path.join(args.root, f"{args.model}_s{args.seed}")
    os.makedirs(run, exist_ok=True)
    if args.resample:
        if not os.path.exists(os.path.join(run, "DONE")):
            sys.exit(f"{run} has not finished; nothing to re-score")
        if os.path.exists(os.path.join(run, "eval_resample.json")):
            log(f"{run} already re-scored")
            return
        with open(os.path.join(run, "job.log"), "a") as out:
            cmd = [sys.executable, "weft_exp.py", "eval", "--run_dir", run, "--seed", str(1000 + args.seed),
                   "--n_per_count", str(args.n_per_count), "--n_heldout", str(args.n_heldout),
                   "--eval_name", "eval_resample.json"] + args.extra_eval.split()
            log("running: " + " ".join(cmd[1:]))
            rc = subprocess.call(cmd, cwd=here, stdout=out, stderr=subprocess.STDOUT)
        if rc:
            sys.exit(f"re-scoring failed (exit {rc}); see {run}/job.log")
        log(f"re-scored: {run}")
        return
    if os.path.exists(os.path.join(run, "DONE")):
        log(f"{run} already finished")
        return
    ckpt = os.path.join(run, "ckpt.pt")
    if args.reuse and not os.path.exists(ckpt):
        if os.path.exists(args.reuse):
            prev = torch.load(args.reuse, map_location="cpu", weights_only=False)
            if prev["cfg"]["model"] != args.model:
                sys.exit(f"{args.reuse} is a {prev['cfg']['model']} checkpoint, not {args.model}")
            shutil.copyfile(args.reuse, ckpt + ".tmp")
            os.replace(ckpt + ".tmp", ckpt)
            log(f"reusing {args.reuse} (step {prev['step']:,})")
        else:
            log(f"no checkpoint at {args.reuse}; training from scratch")

    with open(os.path.join(run, "job.log"), "a") as out:
        def call(cmd):
            log("running: " + " ".join(cmd[1:]))
            return subprocess.call(cmd, cwd=here, stdout=out, stderr=subprocess.STDOUT)

        rc = call([sys.executable, "weft_exp.py", "train", "--model", args.model, "--run_dir", run,
                   "--local_dir", os.path.join(args.local, f"local_{args.model}_s{args.seed}"), "--workers", "2",
                   "--seed", str(args.seed), "--steps", str(args.steps)] + args.extra_train.split())
        step = torch.load(ckpt, map_location="cpu", weights_only=False)["step"] if os.path.exists(ckpt) else 0
        if rc or step < args.steps:
            sys.exit(f"training stopped at step {step:,} of {args.steps:,} (exit {rc}); rerun to resume")
        log(f"training finished at step {step:,}; evaluating")
        rc = call([sys.executable, "weft_exp.py", "eval", "--run_dir", run, "--seed", str(args.seed),
                   "--n_per_count", str(args.n_per_count), "--n_heldout", str(args.n_heldout)] + args.extra_eval.split())
        if rc:
            sys.exit(f"evaluation failed (exit {rc}); see {run}/job.log")
    with open(os.path.join(run, "DONE"), "w") as f:
        json.dump({"model": args.model, "seed": args.seed, "step": step, "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
    log(f"done: {run}")


if __name__ == "__main__":
    main()
