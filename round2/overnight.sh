#!/usr/bin/env bash
# Overnight chain for Cup Stacking (run inside tmux, from the repo root):
#   bash round2/overnight.sh
# 1) switch the recording config to the widened Round 2 ranges
# 2) collect Round 2 (350 attempts) and upload it
# 3) train ACT-v1 on Round 1 (baseline) and ACT-v2 on Round 2
# Every step writes a log to logs/; the chain stops at the first error.
set -euo pipefail

: "${HF_USER:?run: export HF_USER=<your HF username> first}"
REPO="$(pwd)"
mkdir -p logs
TASK=HCIS-CupStacking-SingleArm-v0
CFG=packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py
stamp() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a logs/overnight.log; }

# ---------- 1. Round 2 recording config ----------
if ! grep -q "round 2" "$CFG"; then
  cp "$CFG" logs/cup_stacking_env_cfg.round1.py   # keep the default for the report
  cp round2/cup_stacking_env_cfg.py "$CFG"
fi
stamp "round 2 config in place"

# ---------- 2. Collect Round 2 ----------
if [ ! -d "datasets/$HF_USER/cup_r2" ]; then
  stamp "collecting cup_r2 (350 attempts)"
  (
    source scripts/sim_env.sh
    python scripts/datagen/generate.py \
      --task "$TASK" --num_demos 350 --seed 200 \
      --device cuda --enable_cameras --headless \
      --record --use_lerobot_recorder \
      --lerobot_dataset_repo_id "$HF_USER/cup_r2"
  ) > logs/collect_r2.log 2>&1
fi
stamp "cup_r2 collected: $(grep -c 'success' logs/collect_r2.log || true) success lines"
.venv/bin/hf upload "$HF_USER/cup_r2" "datasets/$HF_USER/cup_r2" --repo-type dataset > logs/upload_r2.log 2>&1
stamp "cup_r2 uploaded"

# ---------- 3. Train ----------
train() {  # train <dataset> <job> <steps>
  local ds=$1 job=$2 steps=$3
  if [ -d "outputs/train/$job" ]; then stamp "skip $job (exists)"; return; fi
  stamp "training $job on $ds ($steps steps)"
  .venv/bin/lerobot-train \
    --dataset.repo_id="$HF_USER/$ds" \
    --dataset.root="datasets/$HF_USER/$ds" \
    --policy.type=act \
    --policy.device=cuda \
    --policy.chunk_size=100 \
    --policy.n_action_steps=100 \
    --steps="$steps" --save_freq=20000 \
    --output_dir="outputs/train/$job" \
    --job_name="$job" \
    --wandb.enable=true \
    --policy.repo_id="$HF_USER/$job" > "logs/train_$job.log" 2>&1
  stamp "$job done"
}
train cup_r1 act_cup_r1 20000
train cup_r2 act_cup_r2 60000

stamp "ALL DONE"
