#!/bin/bash
# Complete OREO training pipeline
# Usage: bash scripts/run_all.sh [--gpus N]

# Default values
GPUS=1
SKIP_DATA=false
SKIP_TRAJECTORIES=false

# Parse arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    --gpus)
      GPUS="$2"
      shift 2
      ;;
    --skip-data)
      SKIP_DATA=true
      shift
      ;;
    --skip-trajectories)
      SKIP_TRAJECTORIES=true
      shift
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

echo "=========================================="
echo "OREO Complete Training Pipeline"
echo "=========================================="
echo "GPUs: $GPUS"
echo ""

# Step 1: Download data
if [ "$SKIP_DATA" = false ]; then
  echo "[Step 1/5] Downloading GSM8K dataset..."
  bash scripts/01_download_data.sh
  if [ $? -ne 0 ]; then
    echo "Error in data download"
    exit 1
  fi
else
  echo "[Step 1/5] Skipping data download..."
fi

# Step 2: Collect trajectories
if [ "$SKIP_TRAJECTORIES" = false ]; then
  echo ""
  echo "[Step 2/5] Collecting reasoning trajectories..."
  bash scripts/02_collect_trajectories.sh
  if [ $? -ne 0 ]; then
    echo "Error in trajectory collection"
    exit 1
  fi
else
  echo ""
  echo "[Step 2/5] Skipping trajectory collection..."
fi

# Step 3: SFT training
echo ""
echo "[Step 3/5] Running SFT training..."
bash scripts/03_train_sft.sh --gpus $GPUS
if [ $? -ne 0 ]; then
  echo "Error in SFT training"
  exit 1
fi

# Step 4: OREO RL training
echo ""
echo "[Step 4/5] Running OREO RL training..."
bash scripts/04_train_oreo_rl.sh --gpus $GPUS
if [ $? -ne 0 ]; then
  echo "Error in OREO RL training"
  exit 1
fi

# Step 5: Evaluation
echo ""
echo "[Step 5/5] Evaluating trained model..."
bash scripts/05_evaluate.sh
if [ $? -ne 0 ]; then
  echo "Error in evaluation"
  exit 1
fi

echo ""
echo "=========================================="
echo "OREO Training Pipeline Complete!"
echo "=========================================="
echo ""
echo "Checkpoints saved to: checkpoints/"
echo ""
echo "Results:"
ls -lh checkpoints/oreo_*.pth 2>/dev/null || echo "No checkpoints found"
