"""Build colab/loom_v2_celeba.ipynb from the project's source files.

    .venv/bin/python colab/make_notebook.py

The notebook is self-contained: it writes the same source files we tested on the Mac into the
Colab machine, so nothing needs uploading except what the notebook downloads itself.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = "/content/loom_v2"
EMBED = [  # (source in this repo, destination on Colab)
    ("loom/__init__.py", "loom/__init__.py"),
    ("loom/model.py", "loom/model.py"),
    ("loom/flow.py", "loom/flow.py"),
    ("loom/data.py", "loom/data.py"),
    ("loom/checker.py", "loom/checker.py"),
    ("loom/celeba.py", "loom/celeba.py"),
    ("train.py", "train.py"),
    ("evaluate.py", "evaluate.py"),
    ("eval_celeba.py", "eval_celeba.py"),
    ("fid_celeba.py", "fid_celeba.py"),
    ("prompted_eval.py", "prompted_eval.py"),
    ("colab/train_cloud.py", "train_cloud.py"),
]

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)})


def code(text, hidden=False):
    meta = {"cellView": "form"} if hidden else {}
    cells.append({"cell_type": "code", "metadata": meta, "execution_count": None, "outputs": [],
                  "source": text.strip("\n").splitlines(keepends=True)})


md("""
# Loom v2 on CelebA 64x64, at the published budget

Trains Loom v2 (clean-image flow matching, single-stream transformer, caption-first data sampling)
with the training budget of the published CelebA 64x64 results: **500K steps at batch 128, about 46M
parameters**, then measures **FID-50K** the way those papers do (same face crop, 50,000-image
reference statistics), so the number can sit next to U-ViT-S/4 (2.87), Min-SNR ViT-S (2.14) and the
U-Nets (1.60-3.26).

**Cost:** about 15-20 A100-hours of training, plus about 1-2 hours of evaluation.

**How sessions work.** Training runs in the background and saves a checkpoint **every 5 minutes** to
Google Drive (`MyDrive/loom_v2/run`). If the Colab session ends, reconnect, run **steps 1-5 again**
and training resumes from the last checkpoint by itself, so a lost session costs at most 5 minutes.

**Each session:** Runtime > Change runtime type > **A100 GPU**, then run steps 1 to 5 in order.
Step 5 (the monitor) shows progress, speed, time left and a preview of generated faces that
refreshes every 30 seconds. Closing the monitor does not stop training.
""")

md("## Step 1. GPU check and Google Drive")
code(f"""
import os, subprocess
from google.colab import drive
drive.mount('/content/drive')
DRIVE_DIR = '/content/drive/MyDrive/loom_v2'   # checkpoints, previews, data cache
PROJECT = '{PROJECT}'
os.makedirs(DRIVE_DIR, exist_ok=True)
os.makedirs(PROJECT + '/loom', exist_ok=True)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)
""")

md("""
## Step 2. Write the code

The cells below write the Loom source files onto this machine (they are the exact files tested on
the Mac). Just run them; no need to read or edit them.
""")
for src, dst in EMBED:
    with open(os.path.join(ROOT, src)) as f:
        body = f.read()
    code(f"%%writefile {PROJECT}/{dst}\n" + body)

md("## Step 3. Install packages")
code("""
!pip -q install pyarrow pytorch-fid
""")

md("""
## Step 4. Data (first session: download and prepare, about 5-10 min; later sessions: about 1 min)

CelebA (about 1.4 GB, no login needed) is cut with the same 128x128 face crop as DDIM / U-ViT /
Min-SNR, resized to 64x64, and cached in your Drive so later sessions only copy it.
""")
code(f"""
import os, shutil, glob
os.chdir('{PROJECT}')
CACHE = DRIVE_DIR + '/celeba_paper_crop'
os.makedirs('data/celeba', exist_ok=True)
if os.path.exists(CACHE + '/train_images.npy'):
    for f in glob.glob(CACHE + '/*'):
        shutil.copy(f, 'data/celeba/')
    print('copied cached data from Drive')
else:
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id='tpremoli/CelebA-attrs', repo_type='dataset', local_dir='data/celeba/raw')
    from loom.celeba import preprocess, PAPER_CROP
    preprocess(raw_dir='data/celeba/raw/data', out_dir='data/celeba', workers=os.cpu_count(),
               crop=PAPER_CROP, resample='bilinear')
    os.makedirs(CACHE, exist_ok=True)
    for f in glob.glob('data/celeba/*.npy'):
        shutil.copy(f, CACHE)
    print('prepared and cached in Drive')
print(sorted(os.listdir('data/celeba')))
""")

md("""
## Step 5. Start (or resume) training, then watch it

Starts training in the background if it is not already running, then shows live progress.
Run this cell again any time to reattach the monitor. Settings: 500K steps, batch 128, width 512,
12 layers, 8 heads, 4x4 patches, caption-first sampling, checkpoint every 5 minutes.
""")
code(f"""
import json, time, subprocess, os
from IPython.display import clear_output, display, Image as IPImage

RUN_DIR = DRIVE_DIR + '/run'
STDOUT = '/content/train_stdout.txt'

def is_running():
    return subprocess.run(['pgrep', '-f', 'train_cloud.py'], capture_output=True).stdout.strip() != b''

if not is_running():
    subprocess.Popen(f'cd {PROJECT} && nohup python train_cloud.py --run_dir {{RUN_DIR}} --ckpt_minutes 5 '
                     f'> {{STDOUT}} 2>&1 &', shell=True)
    print('training started (resumes automatically from the last checkpoint if there is one)')
    time.sleep(5)

def monitor(minutes=600, every=30):
    end = time.time() + minutes * 60
    while time.time() < end:
        clear_output(wait=True)
        status = {{}}
        if os.path.exists(RUN_DIR + '/status.json'):
            status = json.load(open(RUN_DIR + '/status.json'))
        lines = open(STDOUT).read().splitlines() if os.path.exists(STDOUT) else []
        steps = [l for l in lines if l.startswith('step ')]
        print(time.strftime('%H:%M:%S'), '| training process:', 'running' if is_running() else 'NOT running')
        if steps:
            print(steps[-1])
        if status:
            pct = status['percent']
            bar = '#' * int(pct / 2.5) + '.' * (40 - int(pct / 2.5))
            print(f"[{{bar}}] {{pct:.1f}}%  step {{status['step']:,}} / {{status['total_steps']:,}}")
            print(f"time left about {{status['eta_hours']:.1f}} h | last checkpoint {{status['last_checkpoint']}} | model {{status['params_millions']:.1f}}M params")
        problems = [l for l in lines if 'Error' in l or 'Traceback' in l]
        if problems:
            print('\\nPROBLEM in the training log:')
            print('\\n'.join(lines[-15:]))
        if os.path.exists(RUN_DIR + '/preview.png'):
            display(IPImage(RUN_DIR + '/preview.png'))
        if status.get('state') == 'finished':
            print('Training finished. Run the evaluation cells below.')
            return
        if not is_running():
            print('Training is not running. If the session restarted, run steps 1-5 again to resume.')
            print('\\n'.join(lines[-10:]))
            return
        time.sleep(every)

monitor()
""")

md("""
### Stop training early (optional)
First stop the monitor (the stop button on the step 5 cell, or Runtime > Interrupt execution; training
keeps running). Then run this cell: it signals only the main training process, which saves a final
checkpoint and exits. Running step 5 again resumes it (add `--steps N` there to change the total).
""")
code("""
!pkill -o -f train_cloud.py; sleep 30; tail -3 /content/train_stdout.txt
""")

md("""
## Step 6. Evaluation (after training has finished)

1. **FID-50K**, the papers' metric: 50,000 random faces (no prompt, no guidance), reference
   statistics from 50,000 training images, standard Inception weights.
2. **Prompt-following**: an attribute judge is trained on the photos (a few minutes), then every
   stated attribute is checked on 500 held-out prompts, at guidance w = 1, 2, 3.
3. **Rare combinations** and a showcase grid.
""")
code(f"""
import os, shutil
os.chdir('{PROJECT}')
CKPT = DRIVE_DIR + '/run/ckpt.pt'
!python fid_celeba.py --ckpts {{CKPT}} --n 50000 --ref_n 50000 2>&1 | grep -v -i warn
shutil.copy('runs/fid_celeba.json', DRIVE_DIR + '/run/fid_celeba.json')
""")
code(f"""
import os, shutil
os.chdir('{PROJECT}')
JUDGE_CACHE = DRIVE_DIR + '/celeba_paper_crop/judge.pt'
if os.path.exists(JUDGE_CACHE):
    shutil.copy(JUDGE_CACHE, 'data/celeba/judge.pt')
else:
    !python eval_celeba.py judge 2>&1 | grep -v -i warn
    shutil.copy('data/celeba/judge.pt', JUDGE_CACHE)
!python eval_celeba.py eval --ckpt {{CKPT}} --settings "no guidance" "cfg w=2" "cfg w=3" 2>&1 | grep -v -i warn
!python eval_celeba.py rare --ckpt {{CKPT}} 2>&1 | grep -v -i warn
""")
code("""
from IPython.display import display, Image as IPImage
import glob
for f in [DRIVE_DIR + '/run/eval/showcase.png'] + sorted(glob.glob(DRIVE_DIR + '/run/eval/rare_step*.png')):
    print(f); display(IPImage(f))
""")

md("""
## Step 7. Prompted FID and copy check (after step 6, which trains the attribute judge)

**Prompted FID**: every held-out test photo gets its own caption; the model generates one face per
caption at guidance 1, 2 and 3; FID compares them with those exact photos (realism and variety under
prompts, the COCO-FID-30K procedure). The same faces are scored for prompt-following.
**Copy check**: distance from generated faces to their closest training photo, compared with real
held-out photos; about 1% or less flagged means no memorisation. About 40-50 minutes in total.
""")
code(f"""
import os
os.chdir('{PROJECT}')
!python prompted_eval.py --ckpt {{CKPT}} --out {{DRIVE_DIR}}/run/eval 2>&1 | grep -v -i warn
from IPython.display import display, Image as IPImage
display(IPImage(DRIVE_DIR + '/run/eval/copy_check_closest.png'))
""")

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "A100"},
                                   "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 0}
out = os.path.join(ROOT, "colab", "loom_v2_celeba.ipynb")
with open(out, "w") as f:
    json.dump(nb, f, indent=1)
print("wrote", out, "with", len(cells), "cells")
