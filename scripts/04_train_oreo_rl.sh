#!/bin/bash
# OREO Offline RL Training
# Usage: bash scripts/04_train_oreo_rl.sh
# For multi-GPU: bash scripts/04_train_oreo_rl.sh --gpus 4

# Default values
GPUS=1
BATCH_SIZE=4
EPOCHS=10
TRAJECTORY_FILE="dataset/trajectories_gsm8k.jsonl"

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --batch_size)
      BATCH_SIZE="$2"
      shift 2
      ;;
    --epochs)
      EPOCHS="$2"
      shift 2
      ;;
    --trajectory_file)
      TRAJECTORY_FILE="$2"
      shift 2
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

echo "Starting OREO RL training..."
echo "GPUs: $GPUS"
echo "Batch size: $BATCH_SIZE"
echo "Epochs: $EPOCHS"
echo "Trajectory file: $TRAJECTORY_FILE"
echo ""

# Check if trajectory file exists
if [ ! -f "$TRAJECTORY_FILE" ]; then
  echo "Error: Trajectory file not found: $TRAJECTORY_FILE"
  echo "Please run: bash scripts/02_collect_trajectories.sh"
  exit 1
fi

if [ $GPUS -gt 1 ]; then
  # Multi-GPU training with DDP
  echo "Using multi-GPU training with DDP..."
  torchrun --nproc_per_node=$GPUS main.py \
    --distributed true \
    --mode oreo_rl \
    --base_model "Qwen/Qwen2.5-Math-1.5B" \
    --trajectory_file $TRAJECTORY_FILE \
    --reasoning_dataset gsm8k \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --policy_lr 3e-6 \
    --value_lr 1e-5 \
    --temperature 0.1 \
    --gamma 0.99 \
    --value_loss_coef 0.5 \
    --use_gradient_checkpointing true \
    --device cuda \
    --root_path . \
    --verbose true
else
  # Single GPU training
  echo "Using single GPU training..."
  python main.py \
    --mode oreo_rl \
    --base_model "Qwen/Qwen2.5-Math-1.5B" \
    --trajectory_file $TRAJECTORY_FILE \
    --reasoning_dataset gsm8k \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --policy_lr 3e-6 \
    --value_lr 1e-5 \
    --temperature 0.1 \
    --gamma 0.99 \
    --value_loss_coef 0.5 \
    --use_gradient_checkpointing true \
    --distributed false \
    --device cuda \
    --root_path . \
    --verbose true
fi

echo ""
echo "OREO RL training complete!"
echo "Checkpoints saved to: checkpoints/"
