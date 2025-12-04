import os
import torch
import torch.distributed as dist


def is_distributed():
    """Check if distributed training is initialized"""
    return dist.is_available() and dist.is_initialized()


def get_rank():
    """Get current process rank"""
    if not is_distributed():
        return 0
    return dist.get_rank()


def get_world_size():
    """Get total number of processes"""
    if not is_distributed():
        return 1
    return dist.get_world_size()


def is_main_process():
    """Check if current process is rank 0"""
    return get_rank() == 0


def setup_distributed(args):
    """
    Initialize distributed training

    Args:
        args: Arguments containing distributed configuration

    Returns:
        rank, world_size, device
    """
    if not args.distributed:
        # Single GPU or CPU mode
        if args.device == 'cuda' and torch.cuda.is_available():
            device = torch.device(f'cuda:{args.gpu_num}')
            torch.cuda.set_device(device)
        else:
            device = torch.device('cpu')
        return 0, 1, device

    # DDP mode - initialize process group
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        # torchrun sets these environment variables
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    elif args.local_rank != -1:
        # torch.distributed.launch sets local_rank
        rank = args.local_rank
        local_rank = args.local_rank
        world_size = torch.cuda.device_count()
    else:
        raise RuntimeError(
            "Distributed training requires either:\n"
            "1. Launch with: torchrun --nproc_per_node=N main.py --distributed true\n"
            "2. Launch with: python -m torch.distributed.launch --nproc_per_node=N main.py --distributed true"
        )

    # Set device
    torch.cuda.set_device(local_rank)
    device = torch.device(f'cuda:{local_rank}')

    # Initialize process group
    dist.init_process_group(
        backend='nccl',  # Use NCCL for GPU training
        init_method='env://',
    )

    # Update args with distributed info
    args.rank = rank
    args.world_size = world_size
    args.local_rank = local_rank

    return rank, world_size, device


def cleanup_distributed():
    """Cleanup distributed training"""
    if is_distributed():
        dist.destroy_process_group()


def reduce_tensor(tensor, world_size):
    """
    Reduce tensor across all processes (average)

    Args:
        tensor: Tensor to reduce
        world_size: Number of processes

    Returns:
        Averaged tensor
    """
    if not is_distributed():
        return tensor

    rt = tensor.clone()
    dist.all_reduce(rt, op=dist.ReduceOp.SUM)
    rt /= world_size
    return rt


def gather_tensors(tensor):
    """
    Gather tensors from all processes to rank 0

    Args:
        tensor: Tensor to gather

    Returns:
        List of tensors (only on rank 0, None on other ranks)
    """
    if not is_distributed():
        return [tensor]

    world_size = get_world_size()

    if get_rank() == 0:
        gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
        dist.gather(tensor, gather_list=gathered, dst=0)
        return gathered
    else:
        dist.gather(tensor, dst=0)
        return None


def barrier():
    """Synchronize all processes"""
    if is_distributed():
        dist.barrier()
