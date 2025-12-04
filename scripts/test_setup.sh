#!/bin/bash
# Test OREO setup on server
# Usage: bash scripts/test_setup.sh

echo "=========================================="
echo "OREO Server Setup Test"
echo "=========================================="
echo ""

# Test 1: Python version
echo "[1/8] Checking Python version..."
python --version
if [ $? -ne 0 ]; then
  echo "Error: Python not found"
  exit 1
fi

# Test 2: PyTorch
echo ""
echo "[2/8] Checking PyTorch..."
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'CUDA version: {torch.version.cuda if torch.cuda.is_available() else \"N/A\"}')"
if [ $? -ne 0 ]; then
  echo "Error: PyTorch not installed"
  exit 1
fi

# Test 3: Transformers
echo ""
echo "[3/8] Checking Transformers..."
python -c "import transformers; print(f'Transformers version: {transformers.__version__}')"
if [ $? -ne 0 ]; then
  echo "Error: Transformers not installed"
  echo "Install with: pip install transformers>=4.36.0"
  exit 1
fi

# Test 4: GPU count
echo ""
echo "[4/8] Checking GPUs..."
python -c "import torch; print(f'Number of GPUs: {torch.cuda.device_count()}'); [print(f'  GPU {i}: {torch.cuda.get_device_name(i)}') for i in range(torch.cuda.device_count())]"

# Test 5: OREO imports
echo ""
echo "[5/8] Testing OREO imports..."
python -c "from models.OREO import PolicyModel, ValueModel; from learning.oreo_task import OREOTask; print('All OREO modules imported successfully')"
if [ $? -ne 0 ]; then
  echo "Error: OREO modules not found"
  exit 1
fi

# Test 6: Check data directory
echo ""
echo "[6/8] Checking data directory..."
if [ -d "dataset" ]; then
  echo "Dataset directory exists"
  ls -lh dataset/*.jsonl 2>/dev/null || echo "No data files found"
else
  echo "Dataset directory not found - will create during training"
  mkdir -p dataset
fi

# Test 7: Check checkpoint directory
echo ""
echo "[7/8] Checking checkpoint directory..."
if [ -d "checkpoints" ]; then
  echo "Checkpoint directory exists"
  ls -lh checkpoints/*.pth 2>/dev/null || echo "No checkpoints found"
else
  echo "Checkpoint directory not found - will create during training"
  mkdir -p checkpoints
fi

# Test 8: Quick minimal test
echo ""
echo "[8/8] Running minimal functionality test..."
if [ -f "test_oreo_minimal.py" ]; then
  python test_oreo_minimal.py
  if [ $? -ne 0 ]; then
    echo "Warning: Minimal test failed (may be due to missing data)"
  fi
else
  echo "Minimal test script not found - skipping"
fi

echo ""
echo "=========================================="
echo "Setup Test Complete!"
echo "=========================================="
echo ""
echo "Next steps:"
echo "1. Download data: bash scripts/01_download_data.sh"
echo "2. Train model: bash scripts/03_train_sft.sh"
echo ""
echo "For multi-GPU training:"
echo "  bash scripts/03_train_sft.sh --gpus 4"
echo "  bash scripts/04_train_oreo_rl.sh --gpus 4"
