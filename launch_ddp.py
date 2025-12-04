"""
Distributed training launcher script

Usage:
    python launch_ddp.py --nproc_per_node 4 --model mymodel --epochs 50
"""

import subprocess
import sys
import argparse


def main():
    parser = argparse.ArgumentParser('DDP Training Launcher')

    # DDP configuration
    parser.add_argument('--nproc_per_node', type=int, default=4,
                        help='Number of GPUs to use')
    parser.add_argument('--nnodes', type=int, default=1,
                        help='Number of nodes')
    parser.add_argument('--node_rank', type=int, default=0,
                        help='Rank of current node')
    parser.add_argument('--master_addr', type=str, default='localhost',
                        help='Master node address')
    parser.add_argument('--master_port', type=str, default='29500',
                        help='Master node port')

    # Training configuration (pass-through to main.py)
    parser.add_argument('--model', type=str, default='mymodel')
    parser.add_argument('--dataset', type=str, default='weather')
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--criterion', type=str, default='mse')
    parser.add_argument('--metric', type=str, default='rmse')

    args, unknown = parser.parse_known_args()

    # Build torchrun command
    cmd = [
        'torchrun',
        f'--nproc_per_node={args.nproc_per_node}',
        f'--nnodes={args.nnodes}',
        f'--node_rank={args.node_rank}',
        f'--master_addr={args.master_addr}',
        f'--master_port={args.master_port}',
        'main.py',
        '--distributed', 'true',
        '--mode', 'train',
        '--model', args.model,
        '--dataset', args.dataset,
        '--epochs', str(args.epochs),
        '--batch_size', str(args.batch_size),
        '--lr', str(args.lr),
        '--criterion', args.criterion,
        '--metric', args.metric,
        '--val', 'true',
    ]

    # Add any additional arguments
    cmd.extend(unknown)

    print(f"Launching DDP training with {args.nproc_per_node} GPUs")
    print(f"Command: {' '.join(cmd)}")
    print("=" * 80)

    # Execute command
    subprocess.run(cmd)


if __name__ == '__main__':
    main()
