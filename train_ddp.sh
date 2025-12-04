#!/bin/bash
# Distributed training launch script for Linux/Unix

# Number of GPUs to use
NUM_GPUS=${1:-4}

# Training arguments
MODEL=${2:-mymodel}
DATASET=${3:-weather}
EPOCHS=${4:-50}
BATCH_SIZE=${5:-32}

echo "Launching DDP training with $NUM_GPUS GPUs"
echo "Model: $MODEL, Dataset: $DATASET, Epochs: $EPOCHS, Batch Size: $BATCH_SIZE"

# Launch with torchrun (recommended for PyTorch >= 1.10)
torchrun \
    --nproc_per_node=$NUM_GPUS \
    --nnodes=1 \
    --node_rank=0 \
    main.py \
    --distributed true \
    --mode train \
    --model $MODEL \
    --dataset $DATASET \
    --epochs $EPOCHS \
    --batch_size $BATCH_SIZE \
    --val true \
    --criterion mse \
    --metric rmse

# Alternative: Use torch.distributed.launch (for older PyTorch versions)
# python -m torch.distributed.launch \
#     --nproc_per_node=$NUM_GPUS \
#     --use_env \
#     main.py \
#     --distributed true \
#     --mode train \
#     --model $MODEL \
#     --dataset $DATASET \
#     --epochs $EPOCHS \
#     --batch_size $BATCH_SIZE
