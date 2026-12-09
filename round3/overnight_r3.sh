#!/usr/bin/env bash
# Round 3: targeted collection for the uncovered blue_cup cells (upper-left of the area),
# appended to a copy of cup_r2 as cup_r3, then ACT-v3 training. Run in tmux from the repo root:
#   bash round3/overnight_r3.sh
set -euo pipefail
: "${HF_USER:?export HF_USER first}"
mkdir -p logs
TASK=HCIS-CupStacking-SingleArm-v0
CFG=packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py
NEW_ATTEMPTS=${NEW_ATTEMPTS:-150}
stamp() { echo "[$(date '+%m-%d %H:%M')] $*" | tee -a logs/overnight_r3.log; }

cp round3/cup_stacking_env_cfg.py "$CFG"
stamp "round 3 config in place"

if [ ! -d "datasets/$HF_USER/cup_r3" ]; then
  cp -r "datasets/$HF_USER/cup_r2" "datasets/$HF_USER/cup_r3"
fi
BASE=$(python3 -c "import json;print(json.load(open('datasets/$HF_USER/cup_r3/meta/info.json'))['total_episodes'])")
stamp "cup_r3 starts from $BASE episodes; +$NEW_ATTEMPTS attempts"
(
  source scripts/sim_env.sh
  python scripts/datagen/generate.py \
    --task "$TASK" --num_demos $((BASE + NEW_ATTEMPTS)) --seed 300 \
    --device cuda --enable_cameras --headless \
    --record --use_lerobot_recorder --resume \
    --lerobot_dataset_repo_id "$HF_USER/cup_r3"
) > logs/collect_r3.log 2>&1
stamp "cup_r3 now $(python3 -c "import json;print(json.load(open('datasets/$HF_USER/cup_r3/meta/info.json'))['total_episodes'])") episodes"
.venv/bin/hf upload "$HF_USER/cup_r3" "datasets/$HF_USER/cup_r3" --repo-type dataset > logs/upload_r3.log 2>&1
stamp "cup_r3 uploaded"

JOB=act_cup_r3
if [ ! -d "outputs/train/$JOB" ]; then
  stamp "training $JOB"
  .venv/bin/lerobot-train \
    --dataset.repo_id="$HF_USER/cup_r3" --dataset.root="datasets/$HF_USER/cup_r3" \
    --policy.type=act --policy.device=cuda \
    --policy.chunk_size=100 --policy.n_action_steps=100 \
    --steps=60000 --save_freq=20000 \
    --output_dir="outputs/train/$JOB" --job_name="$JOB" \
    --wandb.enable=true --policy.repo_id="$HF_USER/$JOB" > "logs/train_$JOB.log" 2>&1
fi
stamp "ALL DONE"
