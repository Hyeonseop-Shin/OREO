#!/bin/bash
# Download GSM8K dataset
# Usage: bash scripts/01_download_data.sh

echo "Downloading GSM8K dataset..."
python dataset/download_data.py --dataset gsm8k --output_dir dataset

echo ""
echo "Download complete!"
echo "Training data: dataset/gsm8k_train.jsonl"
echo "Test data: dataset/gsm8k_test.jsonl"
