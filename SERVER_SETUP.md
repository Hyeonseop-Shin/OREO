# OREO Server Setup Guide

Quick guide for deploying OREO on Linux servers.

## 🚀 Quick Start (Linux Server)

### 1. Clone and Setup

```bash
# Clone your repository
cd /path/to/OREO

# Make scripts executable
chmod +x scripts/*.sh

# Test setup
bash scripts/test_setup.sh
```

### 2. Install Dependencies

```bash
# Install OREO dependencies
pip install -r requirements_oreo.txt

# Or install manually:
pip install transformers>=4.36.0 datasets>=2.14.0 accelerate>=0.25.0
```

### 3. Run Complete Pipeline

**Option A: Automatic (All Steps)**
```bash
# Single GPU
bash scripts/run_all.sh

# Multi-GPU (4 GPUs)
bash scripts/run_all.sh --gpus 4
```

**Option B: Manual (Step by Step)**
```bash
# Step 1: Download data
bash scripts/01_download_data.sh

# Step 2: Collect trajectories
bash scripts/02_collect_trajectories.sh

# Step 3: SFT training
bash scripts/03_train_sft.sh --gpus 4

# Step 4: OREO RL training
bash scripts/04_train_oreo_rl.sh --gpus 4

# Step 5: Evaluate
bash scripts/05_evaluate.sh
```

---

## 📋 Script Reference

### test_setup.sh
Tests your server environment.

```bash
bash scripts/test_setup.sh
```

Checks:
- Python version
- PyTorch & CUDA
- Transformers library
- GPU count and names
- OREO imports
- Directory structure

### 01_download_data.sh
Downloads GSM8K dataset.

```bash
bash scripts/01_download_data.sh
```

Output: `dataset/gsm8k_train.jsonl`, `dataset/gsm8k_test.jsonl`

### 02_collect_trajectories.sh
Collects reasoning trajectories.

```bash
bash scripts/02_collect_trajectories.sh
```

Time: ~15-30 minutes for 100 problems
Output: `dataset/trajectories_gsm8k.jsonl`

### 03_train_sft.sh
Supervised fine-tuning phase.

```bash
# Single GPU
bash scripts/03_train_sft.sh

# Multi-GPU
bash scripts/03_train_sft.sh --gpus 4 --batch_size 8 --epochs 5
```

Arguments:
- `--gpus N`: Number of GPUs (default: 1)
- `--batch_size N`: Batch size per GPU (default: 4)
- `--epochs N`: Number of epochs (default: 3)

Output: `checkpoints/sft_policy_e*.pth`, `checkpoints/sft_value_e*.pth`

### 04_train_oreo_rl.sh
OREO offline RL training.

```bash
# Single GPU
bash scripts/04_train_oreo_rl.sh

# Multi-GPU
bash scripts/04_train_oreo_rl.sh --gpus 4 --batch_size 8 --epochs 20
```

Arguments:
- `--gpus N`: Number of GPUs (default: 1)
- `--batch_size N`: Batch size per GPU (default: 4)
- `--epochs N`: Number of epochs (default: 10)
- `--trajectory_file PATH`: Custom trajectory file

Output: `checkpoints/oreo_policy_e*.pth`, `checkpoints/oreo_value_e*.pth`

### 05_evaluate.sh
Evaluate trained model.

```bash
bash scripts/05_evaluate.sh --ckpt oreo_policy_e10
```

Arguments:
- `--ckpt NAME`: Checkpoint name (default: oreo_policy_e10)

### run_all.sh
Complete training pipeline.

```bash
# Run everything (single GPU)
bash scripts/run_all.sh

# Run everything (multi-GPU)
bash scripts/run_all.sh --gpus 4

# Skip data download (if already done)
bash scripts/run_all.sh --skip-data --gpus 4

# Skip trajectory collection (if already done)
bash scripts/run_all.sh --skip-trajectories --gpus 4
```

Arguments:
- `--gpus N`: Number of GPUs
- `--skip-data`: Skip data download
- `--skip-trajectories`: Skip trajectory collection

---

## 🖥️ Multi-GPU Training

### Using torchrun (Recommended)

Scripts automatically use `torchrun` when `--gpus > 1`:

```bash
# 4 GPUs, batch size 8 per GPU = effective batch size 32
bash scripts/03_train_sft.sh --gpus 4 --batch_size 8
```

### Manual torchrun

```bash
torchrun --nproc_per_node=4 main.py \
  --distributed true \
  --mode oreo_sft \
  --base_model "Qwen/Qwen2.5-Math-1.5B" \
  --batch_size 8 \
  --epochs 5
```

### SLURM Cluster

Example SLURM script:

```bash
#!/bin/bash
#SBATCH --job-name=oreo
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --time=24:00:00

# Activate environment
source activate oreo_env

# Run training
bash scripts/run_all.sh --gpus 4
```

---

## 💾 Memory Optimization

### For Small GPUs (6-8GB)

```bash
# Use smaller batch size
bash scripts/03_train_sft.sh --batch_size 1

# Or edit scripts to add:
#   --max_seq_length 256
#   --precision float16  # If supported
```

### For Medium GPUs (12-16GB)

```bash
bash scripts/03_train_sft.sh --batch_size 4
```

### For Large GPUs (24GB+)

```bash
bash scripts/03_train_sft.sh --batch_size 8
```

---

## 📊 Monitoring Training

### Using tmux

```bash
# Start tmux session
tmux new -s oreo

# Run training
bash scripts/run_all.sh --gpus 4

# Detach: Ctrl+B, then D
# Reattach: tmux attach -t oreo
```

### Using screen

```bash
# Start screen session
screen -S oreo

# Run training
bash scripts/run_all.sh --gpus 4

# Detach: Ctrl+A, then D
# Reattach: screen -r oreo
```

### Using nohup

```bash
# Run in background
nohup bash scripts/run_all.sh --gpus 4 > training.log 2>&1 &

# Monitor progress
tail -f training.log
```

---

## 🔧 Troubleshooting

### "Command not found"

```bash
# Make scripts executable
chmod +x scripts/*.sh
```

### "No module named 'transformers'"

```bash
pip install -r requirements_oreo.txt
```

### "CUDA out of memory"

```bash
# Reduce batch size
bash scripts/03_train_sft.sh --batch_size 1

# Or add to script:
#   --max_seq_length 256
#   --use_gradient_checkpointing true
```

### "torchrun not found"

```bash
# Update PyTorch
pip install --upgrade torch

# Or use python -m torch.distributed.run
# (edit scripts to replace torchrun with this)
```

---

## 📈 Expected Performance

### Single GPU (RTX 3090, 24GB)
- SFT: ~2 hours (3 epochs, 100 problems)
- OREO RL: ~4 hours (10 epochs, 100 problems)
- Batch size: 8

### 4 GPUs (4x RTX 3090)
- SFT: ~30 minutes
- OREO RL: ~1 hour
- Batch size: 8 per GPU (effective 32)

### Small GPU (GTX 1060, 6GB)
- SFT: ~4 hours (batch_size=1)
- OREO RL: ~8 hours (batch_size=1)
- Batch size: 1-2

---

## 📝 Environment Variables

Useful environment variables:

```bash
# CUDA device selection
export CUDA_VISIBLE_DEVICES=0,1,2,3

# Disable TF32 (for precise numerics)
export TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0

# Increase shared memory (for large models)
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512
```

---

## ✅ Verification Checklist

Before running on server:

- [ ] Python >= 3.8 installed
- [ ] PyTorch >= 2.0 with CUDA
- [ ] Transformers >= 4.36.0
- [ ] Scripts are executable (`chmod +x scripts/*.sh`)
- [ ] Sufficient disk space (>20GB for models + data)
- [ ] GPU memory >= 6GB (24GB+ recommended)

---

## 🚀 Production Deployment

### Complete Example

```bash
# 1. Setup
git clone https://github.com/yourusername/OREO.git
cd OREO
chmod +x scripts/*.sh
pip install -r requirements_oreo.txt

# 2. Test
bash scripts/test_setup.sh

# 3. Create small test data
python create_test_data.py

# 4. Quick test run (1 epoch, small data)
python main.py --mode oreo_sft --reasoning_dataset test --epochs 1 --batch_size 2

# 5. Full training (4 GPUs)
bash scripts/run_all.sh --gpus 4

# 6. Check results
ls -lh checkpoints/
```

---

## 📚 Additional Resources

- Full documentation: `OREO_README.md`
- Implementation plan: `OREO_IMPLEMENTATION_PLAN.md`
- Windows scripts: `scripts/*.bat`
- Paper: https://arxiv.org/abs/2412.16145

---

**Ready for server deployment! 🚀**

All scripts are configured for:
- Single GPU: Automatic
- Multi-GPU: `--gpus N`
- Batch size: `--batch_size N`
- Epochs: `--epochs N`
