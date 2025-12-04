import torch
import numpy as np
import random


def count_parameters(model):
    """Count trainable parameters in a model"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def set_seed(seed):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device_name='cuda', gpu_num=0):
    """Get torch device"""
    if device_name.lower() == 'cuda' and torch.cuda.is_available():
        device = torch.device(f'cuda:{gpu_num}')
    else:
        device = torch.device('cpu')
    return device


def print_model_summary(model, input_size=None):
    """Print model summary"""
    print("=" * 80)
    print("Model Architecture:")
    print("=" * 80)
    print(model)
    print("=" * 80)
    print(f"Total Parameters: {count_parameters(model):,}")
    print("=" * 80)
