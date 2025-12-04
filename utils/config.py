import torch
import argparse


def str2bool(s):
    """Convert string to boolean"""
    if isinstance(s, bool):
        return s
    if s.lower() in ('yes', 'true', 't', '1'):
        return True
    elif s.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def str2dtype(s):
    """Convert string to PyTorch dtype"""
    s = s.lower()
    if s == 'float16':
        return torch.float16
    elif s == 'float32':
        return torch.float32
    elif s == 'float64':
        return torch.float64
    else:
        raise ValueError(f"Unknown dtype {s}")


def str_lower(s):
    """Convert string to lowercase"""
    return s.lower()


def add_training_args(parser):
    """Add training-related arguments"""
    group = parser.add_argument_group('Training Configuration')
    group.add_argument('--seed', type=int, default=0,
                       help='Random seed for reproducibility')
    group.add_argument('--precision', type=str2dtype, default=torch.float32,
                       help='Model data precision (float16, float32, float64)')
    group.add_argument('--batch_size', default=32, type=int,
                       help='Batch size per GPU')
    group.add_argument('--val_batch_size', default=None, type=int,
                       help='Validation batch size (defaults to batch_size)')
    group.add_argument('--start_epoch', type=int, default=0,
                       help='Starting epoch')
    group.add_argument('--epochs', type=int, default=5,
                       help='Total training epochs')
    group.add_argument('--accum_iter', type=int, default=1,
                       help='Gradient accumulation iterations')
    group.add_argument('--print_iter', type=int, default=10,
                       help='Log printing frequency (iterations)')
    group.add_argument('--val', type=str2bool, default=True,
                       help='Enable validation during training')
    group.add_argument('--compute_metrics', type=str2bool, default=True,
                       help='Compute evaluation metrics during training (can be disabled for speed)')
    group.add_argument('--use_tqdm', type=str2bool, default=True,
                       help='Use tqdm progress bars for training visualization')

    # Early stopping arguments
    group.add_argument('--early_stopping', type=str2bool, default=False,
                       help='Enable early stopping')
    group.add_argument('--patience', type=int, default=10,
                       help='Early stopping patience (epochs to wait for improvement)')
    group.add_argument('--min_delta', type=float, default=0.0,
                       help='Minimum change to qualify as improvement')

    return parser


def add_device_args(parser):
    """Add device and distributed training arguments"""
    group = parser.add_argument_group('Device & Distributed')
    group.add_argument('--device', default='cuda',
                       help='Device to use (cuda or cpu)')
    group.add_argument('--gpu_num', type=int, default=0,
                       help='GPU number for single GPU mode')
    group.add_argument('--distributed', type=str2bool, default=False,
                       help='Use DistributedDataParallel for multi-GPU')
    group.add_argument('--local_rank', type=int, default=-1,
                       help='Local rank (auto-set by launcher)')
    return parser


def add_model_args(parser):
    """Add model-related arguments"""
    group = parser.add_argument_group('Model Configuration')
    group.add_argument('--model', type=str_lower, default='mymodel',
                       help='Model name (lowercase)')
    group.add_argument('--criterion', type=str_lower, default='mse',
                       help='Loss criterion (mse, mae, crossentropy, bce, huber)')
    group.add_argument('--metric', type=str_lower, default='mse',
                       help='Evaluation metric (mse, mae, rmse, accuracy)')
    return parser


def add_optimizer_args(parser):
    """Add optimizer and scheduler arguments"""
    group = parser.add_argument_group('Optimizer & Scheduler')
    group.add_argument('--optimizer', type=str_lower, default='adamw',
                       help='Optimizer (sgd, adam, adamw)')
    group.add_argument('--lr', type=float, default=None, metavar='LR',
                       help='Learning rate (auto-scaled if None)')
    group.add_argument('--blr', type=float, default=1.5e-4, metavar='LR',
                       help='Base learning rate for scaling')
    group.add_argument('--min_lr', type=float, default=None, metavar='LR',
                       help='Minimum learning rate for schedulers')
    group.add_argument('--betas', type=float, nargs=2, default=[0.9, 0.95],
                       help='Betas for Adam/AdamW optimizer')
    group.add_argument('--lr_scheduler', type=str_lower, default='constant',
                       help='Learning rate scheduler (constant, cosine)')
    group.add_argument('--warmup_epochs', type=int, default=5, metavar='N',
                       help='Warmup epochs for LR scheduler')
    return parser


def add_path_args(parser):
    """Add file path arguments"""
    group = parser.add_argument_group('Paths & Storage')
    group.add_argument('--root_path', default="./",
                       help="Root directory path")
    group.add_argument('--result_path', default="results",
                       help="Results saving directory")
    group.add_argument('--ckpt_path', default="checkpoints",
                       help="Checkpoint saving directory")
    group.add_argument('--ckpt_name', default="ckpt_name",
                       help="Checkpoint filename for loading")
    return parser


def add_dataset_args(parser):
    """Add dataset-related arguments"""
    group = parser.add_argument_group('Dataset Configuration')
    group.add_argument('--dataset_path', default="dataset",
                       help="Dataset directory path")
    group.add_argument('--dataset', type=str_lower, default='weather',
                       help='Dataset name')
    group.add_argument('--train_ratio', type=float, default=0.8,
                       help='Train/validation split ratio')
    group.add_argument('--drop_last', type=str2bool, default=False,
                       help='Drop last incomplete batch')
    group.add_argument('--scale', type=str2bool, default=True,
                       help='Scale input features')
    return parser


def add_oreo_args(parser):
    """Add OREO-specific arguments"""
    group = parser.add_argument_group('OREO Configuration')

    # Model arguments
    group.add_argument('--base_model', type=str, default='Qwen/Qwen2.5-Math-1.5B',
                       help='HuggingFace base model name')
    group.add_argument('--max_seq_length', type=int, default=512,
                       help='Maximum sequence length')
    group.add_argument('--share_backbone', type=str2bool, default=True,
                       help='Share transformer backbone between policy and value models')
    group.add_argument('--use_gradient_checkpointing', type=str2bool, default=True,
                       help='Enable gradient checkpointing to reduce memory')
    group.add_argument('--value_head_hidden_dim', type=int, default=256,
                       help='Hidden dimension for value MLP head')

    # Training arguments
    group.add_argument('--policy_lr', type=float, default=3e-6,
                       help='Learning rate for policy model')
    group.add_argument('--value_lr', type=float, default=1e-5,
                       help='Learning rate for value model')
    group.add_argument('--temperature', type=float, default=0.1,
                       help='Temperature parameter for soft Bellman equation')
    group.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor for RL')
    group.add_argument('--value_loss_coef', type=float, default=0.5,
                       help='Coefficient for value loss in combined loss')

    # Data arguments
    group.add_argument('--reasoning_dataset', type=str_lower, default='gsm8k',
                       choices=['gsm8k', 'math', 'test'],
                       help='Reasoning dataset name')
    group.add_argument('--trajectory_file', type=str, default=None,
                       help='Path to collected trajectory file (JSONL)')
    group.add_argument('--num_trajectories_per_problem', type=int, default=4,
                       help='Number of trajectories to collect per problem')

    # Generation arguments
    group.add_argument('--max_new_tokens', type=int, default=512,
                       help='Maximum tokens to generate during inference')
    group.add_argument('--generation_method', type=str, default='sample',
                       choices=['sample', 'beam', 'nucleus'],
                       help='Text generation method')
    group.add_argument('--top_p', type=float, default=0.9,
                       help='Nucleus sampling top-p parameter')
    group.add_argument('--top_k', type=int, default=50,
                       help='Top-k sampling parameter')
    group.add_argument('--num_beams', type=int, default=4,
                       help='Number of beams for beam search')

    return parser


def add_misc_args(parser):
    """Add miscellaneous arguments"""
    group = parser.add_argument_group('Miscellaneous')
    group.add_argument('--num_workers', type=int, default=0,
                       help='Number of data loading workers')
    group.add_argument('--verbose', type=str2bool, default=False,
                       help='Verbose output')
    group.add_argument('--mode', type=str, default='train',
                       choices=['train', 'test', 'oreo_sft', 'oreo_rl'],
                       help='Execution mode')
    return parser


def get_argument_parser():
    """Create and configure argument parser with all argument groups"""
    parser = argparse.ArgumentParser(
        'PyTorch DL Training Framework',
        description='Modular deep learning training with DDP support',
        add_help=True
    )

    # Add all argument groups
    parser = add_training_args(parser)
    parser = add_device_args(parser)
    parser = add_model_args(parser)
    parser = add_optimizer_args(parser)
    parser = add_path_args(parser)
    parser = add_dataset_args(parser)
    parser = add_oreo_args(parser)  # OREO-specific arguments
    parser = add_misc_args(parser)

    return parser
