#!/usr/bin/env bash
# 12/10: evaluation chain + Diffusion Policy training. Run from the repo root:
#   bash round4/today.sh
# Starts two background tmux sessions and returns immediately:
#   dp    : Diffusion Policy training on cup_r3 (about 3-5 h)
#   evals : rollouts, one after another (about 2 h); results in logs/evals_summary.txt
set -euo pipefail
: "${HF_USER:?export HF_USER first}"
cd "$(dirname "$0")/.."
mkdir -p logs

# ---------- 1. ACT-v3 with temporal ensembling (no retraining: edit a copy of the config) ----------
if [ ! -d outputs/te/act_cup_r3 ]; then
  mkdir -p outputs/te
  cp -r outputs/train/act_cup_r3/checkpoints/last/pretrained_model outputs/te/act_cup_r3
  python3 - <<'EOF'
import json
p = "outputs/te/act_cup_r3/config.json"
c = json.load(open(p))
c["temporal_ensemble_coeff"] = 0.01
c["n_action_steps"] = 1
json.dump(c, open(p, "w"), indent=2)
print("temporal ensembling config written:", p)
EOF
fi

# ---------- 2. Diffusion Policy training (background) ----------
if [ ! -d outputs/train/dp_cup_r3 ] && ! tmux has-session -t dp 2>/dev/null; then
  tmux new -d -s dp ".venv/bin/lerobot-train \
    --dataset.repo_id=$HF_USER/cup_r3 --dataset.root=datasets/$HF_USER/cup_r3 \
    --policy.type=diffusion --policy.device=cuda \
    --policy.resize_shape='[240, 320]' --policy.crop_ratio=0.95 \
    --batch_size=32 --steps=60000 --save_freq=20000 \
    --output_dir=outputs/train/dp_cup_r3 --job_name=dp_cup_r3 \
    --wandb.enable=true --policy.repo_id=$HF_USER/dp_cup_r3 > logs/train_dp_cup_r3.log 2>&1"
  echo "started Diffusion Policy training (tmux session: dp)"
fi

# ---------- 3. Rollout chain (background) ----------
cat > logs/evals.sh <<'EOF'

source scripts/sim_env.sh
run() {  # run <label> <type> <ckpt> <horizon> <rounds> [extra flags]
  local label=$1 type=$2 ckpt=$3 h=$4 n=$5; shift 5
  python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=$type \
    --policy_checkpoint_path=$ckpt --device=cuda --enable_cameras --headless \
    --eval_rounds=$n --policy_action_horizon=$h "$@" > logs/eval_$label.log 2>&1
  echo "$label | $(grep cumulative logs/eval_$label.log | tail -1 | sed 's/.*cumulative //') | $(ls -t outputs/rollout/*.jsonl | head -1)" >> logs/evals_summary.txt
}
A=outputs/train
run v3_h25  lerobot-act $A/act_cup_r3/checkpoints/last/pretrained_model 25 50
run v3_te   lerobot-act outputs/te/act_cup_r3                            1 50
run v2_h25  lerobot-act $A/act_cup_r2/checkpoints/last/pretrained_model 25 50
run v1_h25  lerobot-act $A/act_cup_r1/checkpoints/last/pretrained_model 25 50
run v3_h25_40s lerobot-act $A/act_cup_r3/checkpoints/last/pretrained_model 25 20 --episode_length_s=40
echo "EVALS DONE" >> logs/evals_summary.txt
EOF
if ! tmux has-session -t evals 2>/dev/null; then
  tmux new -d -s evals "bash logs/evals.sh"
  echo "started rollout chain (tmux session: evals)"
fi
echo "check progress with:  cat logs/evals_summary.txt"
