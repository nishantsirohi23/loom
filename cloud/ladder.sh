#!/bin/bash
# S-size ablation ladder: SiT-S/2 (FID 58.85) -> Loom-S (49.85), one Loom component added per rung,
# cumulative. Same protocol as the benchmark (400K steps, batch 256, SDE 250, FID-50K, no guidance).
#   r1 + logit-normal t        r2 + x-prediction        r3 + time embedding x1000
#   r4 + RMSNorm, QK-norm      r5 + SwiGLU              r6 + 2D RoPE
#   r7 + adaLN-single          (Loom-S = r7 + class token in the attention sequence)
# Run order puts the coarse split first: r3 (all objective changes), r7 (all but the class token).
# Strictly one job at a time. Resumable: rungs already scored are skipped.
#   nohup bash ~/imagegeneration/cloud/ladder.sh > /dev/null 2>&1 &
# Progress: ~/ladder.log   Results: ~/results_ladder.txt
set -u
cd ~/imagegeneration
LOG=~/ladder.log
log() { echo "[$(date '+%F %T')] $*" >> "$LOG"; }

R1="--tsample logitnormal"
R2="$R1 --pred x"
R3="$R2 --t_scale 1000"
R4="$R3 --norm rms --qk_norm"
R5="$R4 --mlp swiglu"
R6="$R5 --pos_enc rope"
R7="$R6 --cond adaln_single"
ORDER=(r3 r7 r1 r2 r4 r5 r6)
declare -A FLAGS=([r1]="$R1" [r2]="$R2" [r3]="$R3" [r4]="$R4" [r5]="$R5" [r6]="$R6" [r7]="$R7")
mkdir -p ~/runs/ladder ~/samples

log "ladder started: ${ORDER[*]}"
for r in "${ORDER[@]}"; do
  fid=~/fid_ladder_$r.txt
  if grep -q "^FID:" "$fid" 2>/dev/null; then log "$r: already scored, skipping"; continue; fi
  out=~/runs/ladder/$r
  tlog=~/train_ladder_$r.log
  log "$r: training (${FLAGS[$r]})"
  ok=1
  for attempt in 1 2 3 4; do
    ~/venv/bin/python cloud/train.py --arch sit --size S --data ~/latents --out "$out" --keep_every 200000 ${FLAGS[$r]} >> "$tlog" 2>&1
    if grep -q "^done: step 400000" "$tlog"; then ok=0; break; fi
    log "$r: training exited early (attempt $attempt), resuming from checkpoint"
    sleep 30
  done
  [ $ok -eq 0 ] || { log "ERROR: $r failed 4 times, moving on"; continue; }
  log "$r: training finished"
  npz=~/samples/ladder_$r.npz
  if ~/venv/bin/python cloud/sample.py --ckpt "$out/ckpt.pt" --out "$npz" --sampler sde --steps 250 >> ~/sample_ladder.log 2>&1; then
    log "$r: sampled"
  else
    log "ERROR: $r sampling failed"; continue
  fi
  (cd ~/fid && TF_FORCE_GPU_ALLOW_GROWTH=true ~/tfgpu/bin/python evaluator.py VIRTUAL_imagenet256_labeled.npz "$npz" > "$fid" 2>&1)
  if grep -q "^FID:" "$fid"; then
    log "$r: scored $(grep -E '^(Inception Score|FID|sFID|Precision|Recall):' "$fid" | tr '\n' ' ')"
    rm -f "$npz"  # 9 GB each; only needed for the score, reproducible from the checkpoint
  else
    log "ERROR: $r scoring failed (samples kept at $npz)"
  fi
done

{
  echo "S-size ablation ladder, 400K steps, batch 256, SDE 250, no guidance, FID-50K (ADM evaluator)"
  echo "sit_s2 (baseline): $(grep -E '^(FID|sFID|Inception Score|Precision|Recall):' ~/fid_sit_sde250.txt | tr '\n' ' ')"
  for r in r1 r2 r3 r4 r5 r6 r7; do
    echo "$r (${FLAGS[$r]}): $(grep -E '^(FID|sFID|Inception Score|Precision|Recall):' ~/fid_ladder_$r.txt 2>/dev/null | tr '\n' ' ')"
  done
  echo "loom_s2 (r7 + class token): $(grep -E '^(FID|sFID|Inception Score|Precision|Recall):' ~/fid_loom_sde250.txt | tr '\n' ' ')"
} > ~/results_ladder.txt
log "LADDER DONE"
