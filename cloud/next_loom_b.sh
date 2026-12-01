#!/bin/bash
# Queued after the S-size benchmark: Loom-B/2, 400K steps, same protocol, scored against the
# published SiT-B/2 (FID 33.0) and SiT-B/2 + REPA (24.4) at 400K steps.
# Starts as soon as both S trainings have finished (overlapping their sampling / scoring).
#   nohup bash ~/imagegeneration/cloud/next_loom_b.sh > /dev/null 2>&1 &
# Progress: ~/next_job.log   Results: ~/results_b.txt
set -u
cd ~/imagegeneration
LOG=~/next_job.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

log "waiting for the S-size trainings to finish"
until grep -q "^done: step 400000" ~/train_sit.log 2>/dev/null && grep -q "^done: step 400000" ~/train_loom.log 2>/dev/null; do
  if grep -q ERROR ~/pipeline.log 2>/dev/null; then log "ERROR in the S pipeline; Loom-B not started"; exit 1; fi
  sleep 120
done

log "Loom-B training started"
ok=1
for attempt in 1 2 3 4; do
  ~/venv/bin/python cloud/train.py --arch loom --size B --data ~/latents --out ~/runs/loom_b2 >> ~/train_loom_b.log 2>&1
  if grep -q "^done: step 400000" ~/train_loom_b.log; then ok=0; break; fi
  log "Loom-B exited early (attempt $attempt), resuming from checkpoint"
  sleep 30
done
[ $ok -eq 0 ] || { log "ERROR: Loom-B failed 4 times"; exit 1; }
log "Loom-B training finished"

# Wait for the S pipeline to be completely done so the two never compete for the evaluator.
until grep -q "ALL DONE" ~/pipeline.log 2>/dev/null; do sleep 60; done

for spec in "loom_b_sde250 sde 250" "loom_b_ode50 ode 50"; do
  set -- $spec
  ~/venv/bin/python cloud/sample.py --ckpt ~/runs/loom_b2/ckpt.pt --out ~/samples/$1.npz --sampler $2 --steps $3 >> ~/sample_b.log 2>&1 \
    && log "sampled $1" || log "ERROR: sampling $1 failed"
done
cd ~/fid
for name in loom_b_sde250 loom_b_ode50; do
  [ -f ~/samples/$name.npz ] || continue
  TF_FORCE_GPU_ALLOW_GROWTH=true ~/tfgpu/bin/python evaluator.py VIRTUAL_imagenet256_labeled.npz ~/samples/$name.npz > ~/fid_$name.txt 2>&1
  log "scored $name: $(grep -E '^(Inception Score|FID|sFID|Precision|Recall):' ~/fid_$name.txt | tr '\n' ' ')"
done
{
  echo "ImageNet 256, class-conditional, B size, 400K steps, batch 256, no guidance, FID-50K (ADM evaluator)"
  echo "Published at 400K steps: SiT-B/2 33.0 ; SiT-B/2 + REPA 24.4"
  for name in loom_b_sde250 loom_b_ode50; do
    echo "$name: $(grep -E '^(FID|sFID|Inception Score|Precision|Recall):' ~/fid_$name.txt 2>/dev/null | tr '\n' ' ')"
  done
} > ~/results_b.txt
log "LOOM-B DONE"
