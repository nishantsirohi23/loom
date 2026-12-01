"""Build colab/weft_t4.ipynb: the Weft kill test (WEFT.md section 4) on a Colab T4, plain fp32.

    .venv/bin/python colab/make_weft_notebook.py
    .venv/bin/python colab/make_weft_notebook.py --seed 2 --ablation   # colab/weft_t4_seed2.ipynb

Self-contained like the CelebA notebook: it writes the exact source files tested on the Mac onto
the Colab machine. The data (MultiShape) is generated on the fly, so nothing is downloaded.
A non-zero --seed is a replicate: training and sampling use that seed, the prompts stay the same
fixed test suite, and everything goes to its own Drive folder (MyDrive/weft_test_seed<N>).
"""
import argparse
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0, help="training and sampling seed")
ap.add_argument("--ablation", action="store_true", help="start with RUN_ABLATION = True (also trains units)")
args = ap.parse_args()
SUFFIX = f"_seed{args.seed}" if args.seed else ""
SEED_FLAG = f" --seed {args.seed}" if args.seed else ""

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = "/content/weft"
EMBED = [
    "loom/__init__.py", "loom/model.py", "loom/flow.py", "loom/data.py", "loom/checker.py",
    "weft/__init__.py", "weft/multishape.py", "weft/model.py", "weft_exp.py",
]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md(f"""
# Weft kill test: can routed entity conditioning draw more objects than it was trained on?

Trains two models of the same size (about 9M parameters) on the same synthetic scenes of
**1-3 coloured shapes** described by captions such as *"a red circle and a blue square"*:

* **Loom** (baseline): every image patch reads the whole caption.
* **Weft**: each object phrase is encoded on its own, and image patches compete for the phrases
  (see WEFT.md).

Then asks both for **1-6 objects** and for colour-shape pairs never seen in training, and grades
every image with a program that finds each shape and its colour.

**Decision rule, fixed in advance:** Weft continues if it is within 2 points of Loom on 1-3 objects
and at least 15 points better at 5 objects. It is killed if its routing collapses or it gives no
gain beyond 3 objects.

**Runtime:** Runtime > Change runtime type > **T4 GPU**. Plain fp32. About 45-75 minutes per model
(step 3 measures the real speed), so about **1.5-2.5 h** for both plus about 10 minutes of
evaluation. The optional ablation in step 4 adds one more model.

**Sessions:** each model saves a checkpoint every 5 minutes to Google Drive (`MyDrive/weft_test{SUFFIX}`).
If the session ends, reconnect and run steps 1, 2 and 4 again: it resumes where it stopped and skips
finished parts. Keep the monitor (step 5) running so Colab sees the session as active.
""")
if args.seed:
    md(f"""
**Seed {args.seed} replicate.** Training (initialisation and data order) and sampling use seed {args.seed}
instead of 0; the 1-6 object test prompts are the same fixed suite. Results go to
`MyDrive/weft_test{SUFFIX}`, so the seed 0 run in `MyDrive/weft_test` is untouched.
""")

md("## Step 1. GPU check and Google Drive")
code(f"""
import os, subprocess
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/weft_test{SUFFIX}'
PROJECT = '{PROJECT}'
os.makedirs(DRIVE_DIR, exist_ok=True)
for d in ('loom', 'weft'):
    os.makedirs(f'{{PROJECT}}/{{d}}', exist_ok=True)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)
""")

md("""
## Step 2. Write the code

These cells write the source files onto this machine (the same files tested on the Mac).
Just run them.
""")
for rel in EMBED:
    with open(os.path.join(ROOT, rel)) as f:
        body = f.read()
    code(f"%%writefile {PROJECT}/{rel}\n" + body)

code(f"""
%%writefile {PROJECT}/run_all.sh
#!/bin/bash
# Train each model (resuming if a checkpoint exists), then evaluate and compare. Stops if a
# training run was interrupted, so a stopped run is never skipped.
cd {PROJECT}
D=$1; shift
LOCAL=${{LOCAL:-/content}}   # EXTRA_TRAIN / EXTRA_EVAL: optional extra flags (used for local tests)
MODELS="$@"
for m in $MODELS; do
  python weft_exp.py train --model $m --run_dir $D/$m --local_dir $LOCAL/local{SUFFIX}_$m --workers 2{SEED_FLAG} $EXTRA_TRAIN >> $D/train_$m.log 2>&1
  python -c "import json,sys; sys.exit(0 if json.load(open('$D/$m/status.json'))['state'] == 'finished' else 1)" || exit 1
done
for m in $MODELS; do
  [ -f $D/$m/eval.json ] || python weft_exp.py eval --run_dir $D/$m{SEED_FLAG} $EXTRA_EVAL >> $D/eval_$m.log 2>&1
done
DIRS=""; for m in $MODELS; do DIRS="$DIRS $D/$m"; done
python weft_exp.py compare --run_dirs $DIRS --w 3 --out $D/compare_w3.md > /dev/null
python weft_exp.py compare --run_dirs $DIRS --w 1 --out $D/compare_w1.md > /dev/null
echo done > $D/ALL_DONE
""")

md("""
## Step 3. Quick check (about 1 minute)

Trains Weft for 30 steps into a scratch folder and reports the speed. If this fails, stop here and
send me the error.
""")
code(f"""
import os
os.chdir(PROJECT)
!rm -rf /content/smoke && python weft_exp.py train --model weft --run_dir /content/smoke --steps 30 --log_every 10 --workers 2 2>&1 | grep -v -i warn
""")

md("""
## Step 4. Start (or resume) the experiment

Runs in the background: Loom, then Weft, then evaluation of both and the comparison table.
Set `RUN_ABLATION = True` to also train the ablation (separate phrases and pointers, but **no
routing**). Recommended: Loom has never seen text positions beyond 3 objects, so without the
ablation a Weft win could come from its shared phrase positions rather than from routing. It adds
one more model (45-75 minutes).
""")
code(f"""
import subprocess, time
RUN_ABLATION = {args.ablation}
MODELS = 'loom weft' + (' units' if RUN_ABLATION else '')

def chain_running():
    return subprocess.run(['pgrep', '-f', 'run_all.sh'], capture_output=True).stdout.strip() != b''

if os.path.exists(DRIVE_DIR + '/ALL_DONE'):
    print('Everything has finished. Go to step 6 for the results.')
elif chain_running():
    print('Already running. Go to step 5 to watch it.')
else:
    subprocess.Popen(f'nohup bash {{PROJECT}}/run_all.sh {{DRIVE_DIR}} {{MODELS}} > /content/run_all.out 2>&1 &', shell=True)
    time.sleep(3)
    print('Started:', MODELS, '(each resumes from its last checkpoint if there is one)')
""")

md("""
## Step 5. Watch progress

Refreshes every minute: step, loss, speed and time left for each model, plus a preview of the
model in training (top row: 1 to 6 objects; with Weft, the coloured map under each image shows which
object each image patch is routed to). Stopping this cell does not stop training.
""")
code("""
import json, glob
from IPython.display import clear_output, display, Image as IPImage

def show_status():
    for m in MODELS.split():
        p = f'{DRIVE_DIR}/{m}/status.json'
        if os.path.exists(p):
            s = json.load(open(p))
            print(f"{m:6s} {s['state']:9s} step {s['step']:,}/{s['total_steps']:,} ({s['percent']}%)  "
                  f"loss {s['loss']:.4f}  {s['sec_per_step']:.3f} s/step  about {s['eta_minutes']:.0f} min left  ({s['time']})")
        else:
            print(f'{m:6s} not started')
    for m in MODELS.split():
        log = f'{DRIVE_DIR}/train_{m}.log'
        if os.path.exists(log):
            lines = open(log).read().strip().splitlines()
            if lines:
                print(f'  last {m} log line:', lines[-1][:120])

for _ in range(600):
    clear_output(wait=True)
    show_status()
    print('chain running:', chain_running(), '| finished:', os.path.exists(DRIVE_DIR + '/ALL_DONE'))
    previews = sorted(glob.glob(f'{DRIVE_DIR}/*/preview.png'), key=os.path.getmtime)
    if previews:
        print('latest preview:', previews[-1]); display(IPImage(previews[-1]))
    if os.path.exists(DRIVE_DIR + '/ALL_DONE'):
        break
    time.sleep(60)
""")

md("""
## Step 6. Results

The comparison table (prompt-level accuracy: every requested object present with the right colour and
shape, nothing extra), then sample images. Paste the tables back to me.
""")
code("""
for w in ('3', '1'):
    p = f'{DRIVE_DIR}/compare_w{w}.md'
    if os.path.exists(p):
        print(open(p).read()); print()
for m in MODELS.split():
    for p in sorted(glob.glob(f'{DRIVE_DIR}/{m}/eval_samples_w*.png'))[-1:]:
        print(p); display(IPImage(p))
""")

md("""
## Stop early (optional)

Stops the chain, then asks the training process to save a final checkpoint and exit. Run step 4
later to resume.
""")
code("""
import signal
subprocess.run(['pkill', '-f', 'run_all.sh'])
out = subprocess.run(['pgrep', '-o', '-f', 'weft_exp.py train'], capture_output=True, text=True).stdout.strip()
if out:
    os.kill(int(out), signal.SIGTERM)
    print('asked training process', out, 'to save and stop')
else:
    print('no training process running')
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(ROOT, "colab", f"weft_t4{SUFFIX}.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "with", len(cells), "cells")
