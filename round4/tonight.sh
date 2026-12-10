#!/usr/bin/env bash
# 12/10 night: compare analysis (CPU) -> Diffusion Policy training -> DP rollout.
# Run from the repo root:  bash round4/tonight.sh
# Everything runs in tmux session "night"; this command returns immediately.
cd "$(dirname "$0")/.."
cat > logs/night.sh <<'EOF'
cd ~/physical-ai26-course-project
export PATH="$HOME/.local/bin:$PATH"
S="my_specs/object_pose.ttl my_specs/image_augmentation.ttl"
note() { echo "[$(date '+%m-%d %H:%M')] $*" >> logs/night.log; }

# 1. store for cup_r3 + compare for every evaluated model
[ -d stores/cup_r3 ] || uv run python scripts/store.py ingest --dataset datasets/$HF_USER/cup_r3 >> logs/night.log 2>&1
uv run python scripts/store.py verify --store stores/cup_r3 --spec $S --format text > logs/verify_r3.txt 2>&1
for pair in "v1_h25 cup_r1" "v2_h25 cup_r2" "v3_h25 cup_r3" "v3_te cup_r3"; do
  set -- $pair
  log=$(grep "^$1 |" logs/evals_summary.txt | sed 's/.*| //')
  uv run python scripts/store.py compare --store stores/$2 --spec $S --rollout-log "$log" --format text > logs/compare_$1.txt 2>&1
done
note "compare done"

# 2. Diffusion Policy training (alone on the machine)
if [ ! -d outputs/train/dp_cup_r3 ]; then
  note "DP training start"
  .venv/bin/lerobot-train \
    --dataset.repo_id=$HF_USER/cup_r3 --dataset.root=datasets/$HF_USER/cup_r3 \
    --policy.type=diffusion --policy.device=cuda \
    --policy.resize_shape='[240, 320]' --policy.crop_ratio=0.95 \
    --batch_size=32 --num_workers=4 --steps=40000 --save_freq=20000 \
    --output_dir=outputs/train/dp_cup_r3 --job_name=dp_cup_r3 \
    --wandb.enable=true --policy.repo_id=$HF_USER/dp_cup_r3 > logs/train_dp_cup_r3.log 2>&1
  note "DP training end (exit $?)"
fi

# 3. DP rollout, 50 rounds, default action horizon (n_action_steps=8)
source scripts/sim_env.sh
python -u scripts/rollout.py --task=eval/cup_stacking_eval.py --policy_type=lerobot-diffusion \
  --policy_checkpoint_path=outputs/train/dp_cup_r3/checkpoints/last/pretrained_model \
  --device=cuda --enable_cameras --headless --eval_rounds=50 > logs/eval_dp.log 2>&1
echo "dp | $(grep cumulative logs/eval_dp.log | tail -1 | sed 's/.*cumulative //') | $(ls -t outputs/rollout/*.jsonl | head -1)" >> logs/evals_summary.txt
note "ALL DONE"
EOF
tmux new -d -s night "bash logs/night.sh"
echo "started (tmux session: night). Check with: cat logs/night.log; tail -2 logs/evals_summary.txt"
