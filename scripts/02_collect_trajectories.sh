#!/bin/bash
# Collect reasoning trajectories
# Usage: bash scripts/02_collect_trajectories.sh

echo "Collecting reasoning trajectories from Qwen2.5-Math-1.5B..."
echo "This may take a while (15-30 minutes for 100 problems)..."
echo ""

python -m dataset.trajectory_collector \
  --base_model "Qwen/Qwen2.5-Math-1.5B" \
  --data_file dataset/gsm8k_train.jsonl \
  --output_file dataset/trajectories_gsm8k.jsonl \
  --num_trajectories_per_problem 4 \
  --max_problems 100 \
  --generation_method sample \
  --temperature 0.7 \
  --batch_size 1

echo ""
echo "Trajectory collection complete!"
echo "Saved to: dataset/trajectories_gsm8k.jsonl"
