#!/bin/bash
# ImageNet-256 S-size benchmark, end to end, unattended. Run on the GPU machine with:
#   nohup bash ~/imagegeneration/cloud/pipeline.sh > /dev/null 2>&1 &
# Progress: ~/pipeline.log   Results: ~/results.txt
# Stages: wait for latent preparation -> train SiT-S/2 and Loom-S side by side (400K steps,
# auto-resume on crash) -> 50K samples each -> official ADM FID evaluator (GPU TensorFlow).
set -u
cd ~/imagegeneration
LOG=~/pipeline.log
RUNS=~/runs
SAMPLES=~/samples
mkdir -p "$RUNS" "$SAMPLES"
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

# ---- 1. latents
until grep -q "^done:" ~/prepare.log 2>/dev/null; do
  if ! pgrep -f "[p]repare_imagenet.py" > /dev/null; then log "ERROR: preparation stopped without finishing"; exit 1; fi
  sleep 60
done
log "preparation done: $(cat ~/latents/meta.json)"

# ---- 2. training, both models at once, each retried from its checkpoint up to 3 times
train() {
  local arch=$1
  for attempt in 1 2 3 4; do
    ~/venv/bin/python cloud/train.py --arch "$arch" --size S --data ~/latents --out "$RUNS/${arch}_s2" >> ~/train_${arch}.log 2>&1
    if grep -q "^done: step 400000" ~/train_${arch}.log; then log "$arch: training finished"; return 0; fi
    log "$arch: training exited early (attempt $attempt), resuming from checkpoint"
    sleep 30
  done
  log "ERROR: $arch failed 4 times"; return 1
}
log "training started (SiT-S/2 and Loom-S, 400K steps each)"
train sit & PID_SIT=$!
train loom & PID_LOOM=$!
wait $PID_SIT; OK_SIT=$?
wait $PID_LOOM; OK_LOOM=$?
[ $OK_SIT -eq 0 ] && [ $OK_LOOM -eq 0 ] || { log "ERROR: training did not finish"; exit 1; }

# ---- 3. samples (EMA weights, no guidance, 50K, uniform labels)
sample() {  # name ckpt sampler steps
  ~/venv/bin/python cloud/sample.py --ckpt "$2" --out "$SAMPLES/$1.npz" --sampler "$3" --steps "$4" >> ~/sample.log 2>&1 \
    && log "sampled $1" || log "ERROR: sampling $1 failed"
}
sample sit_sde250 "$RUNS/sit_s2/ckpt.pt" sde 250
sample loom_sde250 "$RUNS/loom_s2/ckpt.pt" sde 250
sample loom_ode50 "$RUNS/loom_s2/ckpt.pt" ode 50

# ---- 4. official FID (ADM evaluator, reference batch VIRTUAL_imagenet256_labeled.npz)
cd ~/fid
for name in sit_sde250 loom_sde250 loom_ode50; do
  [ -f "$SAMPLES/$name.npz" ] || continue
  TF_FORCE_GPU_ALLOW_GROWTH=true ~/tfgpu/bin/python evaluator.py VIRTUAL_imagenet256_labeled.npz "$SAMPLES/$name.npz" > ~/fid_$name.txt 2>&1
  log "scored $name: $(grep -E '^(Inception Score|FID|sFID|Precision|Recall):' ~/fid_$name.txt | tr '\n' ' ')"
done
{
  echo "ImageNet 256, class-conditional, 400K steps, batch 256, no guidance, FID-50K (ADM evaluator)"
  echo "Published reference: SiT-S/2 at 400K, SDE 250 steps: FID 57.6"
  for name in sit_sde250 loom_sde250 loom_ode50; do
    echo "$name: $(grep -E '^(FID|sFID|Inception Score|Precision|Recall):' ~/fid_$name.txt 2>/dev/null | tr '\n' ' ')"
  done
} > ~/results.txt
log "ALL DONE"
