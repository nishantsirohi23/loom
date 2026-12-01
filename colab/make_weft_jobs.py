"""Build colab/stage1/session01_*.ipynb ... session15_*.ipynb: Weft stage 1 (PAPER_PLAN.md) as 15 independent Colab
sessions, all run at the same time, each finishing its main work within 5 hours on a T4.

    .venv/bin/python colab/make_weft_jobs.py

Each session trains and evaluates 2 models (a third does not fit: on the seed 0 Colab run each model took
94-98 minutes including checkpoint saves). Sessions 1-8: weft + units for seeds 0-7 (paired per seed);
sessions 9-14: compose (Composable Diffusion baseline) + loom for seeds 0-5; session 15: loom seeds 6-7.
After both main jobs, each session scores its two models once more with different sampling noise
(eval_resample.json); that extra uses the remaining time and is the only part that may not finish in 5 hours.
The 15 sessions are independent: each notebook carries all its code, trains from scratch, and saves to its own
Drive folder
(MyDrive/weft_stage1/<model>_s<seed>/, which is also what lets it resume after a disconnect). When it finishes,
step 5 packs its results (scores, sample grids, logs; no checkpoints) into session<NN>_results.zip and downloads
it. Bring the 15 zips to the Mac and combine them there:

    .venv/bin/python weft_stage1.py --root runs/weft_stage1 --unzip ~/Downloads/session*_results.zip
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROJECT = "/content/weft"
DRIVE = "/content/drive/MyDrive"
EMBED = [
    "loom/__init__.py", "loom/model.py", "loom/flow.py", "loom/data.py", "loom/checker.py",
    "weft/__init__.py", "weft/multishape.py", "weft/model.py", "weft_exp.py", "weft_stage1_run.py", "weft_stage1.py",
]
# Cautious T4 hours per job: training 12k steps (94-98 min per model on the seed 0 Colab run, including checkpoint
# saves; compose is Loom's network) plus evaluation on 2,800 prompts (300 per object count 1-6, 1,000 held-out
# pairs) at w = 1 and 3. Evaluation time is scaled from the Mac and rounded up; compose needs one pass per
# object plus one, about 3x a Loom evaluation.
HOURS = {"loom": 1.9, "units": 2.0, "weft": 1.95, "compose": 2.5}
SESSIONS = ([[("weft", s), ("units", s)] for s in range(8)]
            + [[("compose", s), ("loom", s)] for s in range(6)]
            + [[("loom", 6), ("loom", 7)]])


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def notebook(k, jobs):
    hours = sum(HOURS[m] for m, _ in jobs)
    names = ", ".join(f"`{m}` seed {s}" for m, s in jobs)
    subst = {"__JOBS__": repr([[m, s] for m, s in jobs]), "__PROJECT__": PROJECT, "__ROOT__": f"{DRIVE}/weft_stage1",
             "__SESSION__": f"session{k:02d}"}

    def fill(text):
        for a, b in subst.items():
            text = text.replace(a, b)
        return text

    cells = [cell("markdown", f"""
# Weft stage 1, session {k} of {len(SESSIONS)}: {names}

Part of PAPER_PLAN.md stage 1: Loom, units (Weft without routing), Weft and the Composable Diffusion baseline
(`compose`) over many seeds, each trained 12,000 steps and scored with the improved checker on 2,800 prompts
(300 per object count 1-6, plus 1,000 with held-out colour-shape pairs) at guidance 1 and 3.

**This session runs {len(jobs)} jobs one after another:** {names}. Main results should be done within about
{hours:.1f} hours on a T4 (a cautious estimate). Then, with the time left, it scores both models once more with
different sampling noise; if the 5 hours run out during that extra step, nothing else is lost.

**How to run:** Runtime > Change runtime type > **T4 GPU**, then run steps 1 to 4 in order and leave step 4 running.
If the session ends, reconnect and run steps 1 to 4 again: finished jobs are skipped
and the current one resumes from its last checkpoint on Drive (saved every 5 minutes). Results go
to `MyDrive/weft_stage1/<model>_s<seed>/`; this notebook writes nowhere else.

**When it finishes:** run step 5. It packs this session's results into `session{k:02d}_results.zip` (a few MB) and
downloads it. This session does not need any other session; collect all 15 zips on the Mac and combine them
there (see step 5).
"""),
             cell("markdown", "## Step 1. GPU check and Google Drive"),
             cell("code", fill("""
import os, subprocess
from google.colab import drive
drive.mount('/content/drive')
JOBS = __JOBS__   # [model, seed], run in this order
ROOT, PROJECT, SESSION = '__ROOT__', '__PROJECT__', '__SESSION__'
os.makedirs(ROOT, exist_ok=True)
for d in ('loom', 'weft'):
    os.makedirs(f'{PROJECT}/{d}', exist_ok=True)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv'], capture_output=True, text=True).stdout)
for m, s in JOBS:
    print(f'{m} seed {s}:', 'finished' if os.path.exists(f'{ROOT}/{m}_s{s}/DONE') else 'to do')
""")),
             cell("markdown", "## Step 2. Write the code\n\nThese cells write the source files onto this machine (the same files tested on the Mac). Just run them.")]
    for rel in EMBED:
        with open(os.path.join(ROOT, rel)) as f:
            cells.append(cell("code", f"%%writefile {PROJECT}/{rel}\n" + f.read()))
    cells += [
        cell("markdown", "## Step 3. Start (or resume) this session's jobs\n\nRuns them one after another in the background: both main jobs first (a job that stops halts the queue so it resumes in order), then the extra scoring of both."),
        cell("code", """
import time
os.chdir(PROJECT)
with open('session.sh', 'w') as f:
    f.write('cd ' + PROJECT + '\\n')
    for m, s in JOBS:
        f.write(f'python weft_stage1_run.py --root {ROOT} --model {m} --seed {s} || exit 1\\n')
    f.write('echo MAIN JOBS FINISHED\\n')
    for m, s in JOBS:  # optional extra: score again with different sampling noise
        f.write(f'python weft_stage1_run.py --root {ROOT} --model {m} --seed {s} --resample\\n')
    f.write('echo SESSION FINISHED\\n')

def session_running():
    return subprocess.run(['pgrep', '-f', 'weft_stage1_run.py|session.sh'], capture_output=True).stdout.strip() != b''

def all_done():
    return all(os.path.exists(f'{ROOT}/{m}_s{s}/DONE') and os.path.exists(f'{ROOT}/{m}_s{s}/eval_resample.json')
               for m, s in JOBS)

if all_done():
    print('All jobs in this session have finished, including the extra scoring. Go to step 5.')
elif session_running():
    print('Already running. Go to step 4.')
else:
    subprocess.Popen('nohup bash session.sh > /content/session.out 2>&1 &', shell=True)
    time.sleep(3)
    print('Started:', ', '.join(f'{m} seed {s}' for m, s in JOBS))
"""),
        cell("markdown", "## Step 4. Watch progress\n\nRefreshes every minute. Keep it running so Colab sees the session as active; stopping this cell does not stop the jobs."),
        cell("code", """
import json
from IPython.display import clear_output, display, Image as IPImage

for _ in range(1000):
    clear_output(wait=True)
    print(time.strftime('%H:%M:%S'))
    for m, s in JOBS:
        run = f'{ROOT}/{m}_s{s}'
        if os.path.exists(run + '/DONE'):
            extra = 'extra scoring done' if os.path.exists(run + '/eval_resample.json') else 'extra scoring pending'
            print(f'{m:8s} seed {s:2d}: finished ({extra})')
        elif os.path.exists(run + '/status.json'):
            st = json.load(open(run + '/status.json'))
            print(f"{m:8s} seed {s:2d}: {st['state']}, step {st['step']:,}/{st['total_steps']:,} ({st['percent']}%), "
                  f"loss {st['loss']:.4f}, {st['sec_per_step']:.3f} s/step, about {st['eta_minutes']:.0f} min left in training")
        elif os.path.exists(run + '/job.log'):
            print(f'{m:8s} seed {s:2d}: starting')
        else:
            print(f'{m:8s} seed {s:2d}: waiting')
    if os.path.exists('/content/session.out'):
        lines = [l for l in open('/content/session.out').read().splitlines() if l.strip() and 'Warning' not in l]
        print('--- session log:', *lines[-4:], sep='\\n  ')
    if all_done():
        print('\\nSESSION FINISHED. Run step 5 to download the results zip.')
        break
    if not session_running():
        if all(os.path.exists(f'{ROOT}/{m}_s{s}/DONE') for m, s in JOBS):
            print('\\nMain jobs finished; the extra scoring did not complete. Run step 3 again to finish it (optional).')
        else:
            print('\\nThe jobs are not running and have not all finished. Read the log above, then run step 3 again to resume.')
        break
    time.sleep(60)
for m, s in JOBS:
    p = f'{ROOT}/{m}_s{s}/eval_samples_w3.png'
    if os.path.exists(p):
        print(p); display(IPImage(p))
"""),
        cell("markdown", """
## Step 5. Download this session's results

Packs everything needed to combine the sessions (scores, per-prompt results, sample grids, logs; no checkpoints)
into one zip, keeps a copy on Drive, and downloads it. Allow the download if the browser asks.
Bring all 15 zips to one folder on the Mac and run:

```
.venv/bin/python weft_stage1.py --root runs/weft_stage1 --unzip ~/Downloads/session*_results.zip
```
"""),
        cell("code", """
import zipfile
from google.colab import files

zip_path = f'/content/{SESSION}_results.zip'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
    for m, s in JOBS:
        name = f'{m}_s{s}'
        if not os.path.exists(f'{ROOT}/{name}/DONE'):
            print(f'warning: {name} has not finished; its partial files are included')
        for fn in sorted(os.listdir(f'{ROOT}/{name}')):
            if not fn.endswith(('.pt', '.tmp')):
                z.write(f'{ROOT}/{name}/{fn}', f'{name}/{fn}')
print(zip_path, f'{os.path.getsize(zip_path) / 1e6:.1f} MB')
subprocess.run(['cp', zip_path, f'{ROOT}/'])   # a copy stays on Drive
files.download(zip_path)
"""),
        cell("markdown", "## Step 6 (optional). This session's numbers\n\nA quick look at the two models from this session only. The full comparison needs all 15 zips combined on the Mac."),
        cell("code", "os.chdir(PROJECT)\n!python weft_stage1.py --root {ROOT}"),
    ]
    return {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                         "kernelspec": {"display_name": "Python 3", "name": "python3"},
                                         "language_info": {"name": "python"}},
            "nbformat": 4, "nbformat_minor": 0}


def main():
    out_dir = os.path.join(ROOT, "colab", "stage1")
    os.makedirs(out_dir, exist_ok=True)
    for old in os.listdir(out_dir):  # notebooks from an earlier layout of this generator
        if old.endswith(".ipynb") and old.startswith(("job", "session")):
            os.remove(os.path.join(out_dir, old))
    for k, jobs in enumerate(SESSIONS, 1):
        seeds = sorted({s for _, s in jobs})
        tag = ("-".join(m for m, _ in jobs) + f"_s{seeds[0]}") if len(seeds) == 1 else f"{jobs[0][0]}_s{seeds[0]}-{seeds[-1]}"
        path = os.path.join(out_dir, f"session{k:02d}_{tag}.ipynb")
        with open(path, "w") as f:
            json.dump(notebook(k, jobs), f, indent=1)
        print(f"wrote {os.path.relpath(path, ROOT)}  ({sum(HOURS[m] for m, _ in jobs):.1f} h: "
              + ", ".join(f"{m} s{s}" for m, s in jobs) + ")")


if __name__ == "__main__":
    main()
