#!/bin/bash
# OREO Supervised Fine-Tuning
# Usage: bash scripts/03_train_sft.sh
# For multi-GPU: bash scripts/03_train_sft.sh --gpus 4

# Default values
GPUS=1
BATCH_SIZE=4
EPOCHS=3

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
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

echo "Starting OREO SFT training..."
echo "GPUs: $GPUS"
echo "Batch size: $BATCH_SIZE"
echo "Epochs: $EPOCHS"
echo ""

if [ $GPUS -gt 1 ]; then
  # Multi-GPU training with DDP
  echo "Using multi-GPU training with DDP..."
  torchrun --nproc_per_node=$GPUS main.py \
    --distributed true \
    --mode oreo_sft \
    --base_model "Qwen/Qwen2.5-Math-1.5B" \
    --reasoning_dataset gsm8k \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr 1e-5 \
    --use_gradient_checkpointing true \
    --device cuda \
    --root_path . \
    --verbose true
else
  # Single GPU training
  echo "Using single GPU training..."
  python main.py \
    --mode oreo_sft \
    --base_model "Qwen/Qwen2.5-Math-1.5B" \
    --reasoning_dataset gsm8k \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --lr 1e-5 \
    --use_gradient_checkpointing true \
    --distributed false \
    --device cuda \
    --root_path . \
    --verbose true
fi

echo ""
echo "SFT training complete!"
echo "Checkpoints saved to: checkpoints/"
