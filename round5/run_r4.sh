#!/usr/bin/env bash
# Round 4: fix the "hover and never release" failure at its source in the data.
# The state machine waits on fixed timers, so the arm sits still above the pink cup for ~100 frames
# before it lowers. Identical frames followed by "stay" most of the time teach the policy to stay.
# This round shortens the idle phases, recollects with the widened Round 2 ranges, retrains ACT,
# and evaluates it (h=25 and temporal ensembling).
# Run from the repo root:  bash round5/run_r4.sh   (returns at once; work runs in tmux session "r4")
cd "$(dirname "$0")/.."
cat > logs/r4.sh <<'EOF'
export HF_USER=JHC1226
cd ~/physical-ai26-course-project
export PATH="$HOME/.local/bin:$PATH"
note() { echo "[$(date '+%m-%d %H:%M')] $*" >> logs/r4.log; }
SM=packages/simulator/src/simulator/datagen/state_machine/cup_stacking.py
CFG=packages/simulator/src/simulator/tasks/cup_stacking/cup_stacking_env_cfg.py

# 1. shorter idle phases (backup kept for the report)
[ -f logs/cup_stacking_sm.orig.py ] || cp "$SM" logs/cup_stacking_sm.orig.py
python3 - "$SM" <<'PY'
import sys, re
p = sys.argv[1]; s = open(p).read()
new = {1: 50, 3: 40, 4: 50, 5: 30, 6: 40}   # phase: steps (was 80, 100, 120, 40, 80)
for ph, n in new.items():
    s, k = re.subn(rf"(\n\s*)\d+(,\s*# Phase {ph}:)", rf"\g<1>{n}\2", s)
    assert k == 1, ph
open(p, "w").write(s)
PY
cp round2/cup_stacking_env_cfg.py "$CFG"
note "state machine shortened, round 2 ranges in place"

# 2. collect
if [ ! -d datasets/$HF_USER/cup_r4 ]; then
  note "collecting cup_r4 (400 attempts)"
  ( source scripts/sim_env.sh
    python -u scripts/datagen/generate.py --task HCIS-CupStacking-SingleArm-v0 --num_demos 400 --seed 400 \
      --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
      --lerobot_dataset_repo_id $HF_USER/cup_r4 ) > logs/collect_r4.log 2>&1
fi
note "cup_r4 episodes: $(python3 -c "import json;print(json.load(open('datasets/$HF_USER/cup_r4/meta/info.json'))['total_episodes'])")"
.venv/bin/hf upload $HF_USER/cup_r4 datasets/$HF_USER/cup_r4 --repo-type dataset > logs/upload_r4.log 2>&1
S="my_specs/object_pose.ttl my_specs/image_augmentation.ttl"
uv run python scripts/store.py ingest --dataset datasets/$HF_USER/cup_r4 >> logs/r4.log 2>&1
uv run python scripts/store.py verify --store stores/cup_r4 --spec $S --format text > logs/verify_r4.txt 2>&1
uv run python check_demos.py datasets/$HF_USER/cup_r4 > logs/check_demos_r4.txt 2>&1
note "uploaded, verified"

# 3. train
if [ ! -d outputs/train/act_cup_r4 ]; then
  note "training act_cup_r4"
  .venv/bin/lerobot-train --dataset.repo_id=$HF_USER/cup_r4 --dataset.root=datasets/$HF_USER/cup_r4 \
    --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
    --steps=60000 --save_freq=20000 --output_dir=outputs/train/act_cup_r4 --job_name=act_cup_r4 \
    --wandb.enable=true --policy.repo_id=$HF_USER/act_cup_r4 > logs/train_act_cup_r4.log 2>&1
fi
mkdir -p outputs/te
[ -d outputs/te/act_cup_r4 ] || { cp -r outputs/train/act_cup_r4/checkpoints/last/pretrained_model outputs/te/act_cup_r4
  python3 -c "import json;p='outputs/te/act_cup_r4/config.json';c=json.load(open(p));c['temporal_ensemble_coeff']=0.01;c['n_action_steps']=1;json.dump(c,open(p,'w'),indent=2)"; }
note "trained"

# 4. evaluate
source scripts/sim_env.sh
run() {
  local label=$1 ckpt=$2 h=$3
  python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-act \
    --policy_checkpoint_path=$ckpt --device=cuda --enable_cameras --headless \
    --eval_rounds=50 --policy_action_horizon=$h > logs/eval_$label.log 2>&1
  echo "$label | $(grep cumulative logs/eval_$label.log | tail -1 | sed 's/.*cumulative //') | $(ls -t outputs/rollout/*.jsonl | head -1)" >> logs/evals_summary.txt
}
run v4_te outputs/te/act_cup_r4 1
run v4_h25 outputs/train/act_cup_r4/checkpoints/last/pretrained_model 25
deactivate
for l in v4_te v4_h25; do
  log=$(grep "^$l |" logs/evals_summary.txt | tail -1 | sed 's/.*| //')
  uv run python scripts/store.py compare --store stores/cup_r4 --spec $S --rollout-log "$log" --format text > logs/compare_$l.txt 2>&1
done
note "ALL DONE"
EOF
tmux kill-session -t r4 2>/dev/null
tmux new -d -s r4 "bash logs/r4.sh"
echo "started (tmux session: r4). Check with: cat logs/r4.log"
