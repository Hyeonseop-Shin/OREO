#!/bin/bash
# Evaluate OREO model
# Usage: bash scripts/05_evaluate.sh
# With checkpoint: bash scripts/05_evaluate.sh --ckpt oreo_policy_e10

# Default values
CKPT_NAME="oreo_policy_e10"

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --ckpt)
      CKPT_NAME="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

echo "Evaluating OREO model on test set..."
echo "Checkpoint: $CKPT_NAME"
echo ""

python main.py \
  --mode test \
  --base_model "Qwen/Qwen2.5-Math-1.5B" \
  --ckpt_name $CKPT_NAME \
  --reasoning_dataset gsm8k \
  --metric accuracy \
  --generation_method sample \
  --temperature 0.7 \
  --device cuda

echo ""
echo "Evaluation complete!"
