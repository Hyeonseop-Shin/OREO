import math
import sys
from tqdm import tqdm
from contextlib import nullcontext

import torch
import torch.nn as nn


def to_device(x, device, dtype, non_blocking=True):
    return x.to(device, dtype=dtype, non_blocking=non_blocking)


def prepare_batch(batch_x, batch_y, device, precision):
    batch_x = to_device(batch_x, device=device, dtype=precision)
    batch_y = to_device(batch_y, device=device, dtype=precision)

    return (batch_x, batch_y)


def train_one_epoch(
        model: nn.Module,
        data_loader: torch.utils.data.DataLoader,
        optimizer: torch.optim,
        criterion: nn.Module,
        device: torch.device,
        args=None
    ) -> float:
    
    model.train()
    total_loss = .0
    optimizer.zero_grad()

    accum_iter = args.accum_iter
    precision = args.precision
    device_type = args.device

    use_amp = (device_type == 'cuda') and (precision != torch.float32)
    autocast_ctx = (
        torch.amp.autocast(device_type=device_type, dtype=precision)
        if use_amp else nullcontext()
    )

    for data_iter, (batch_x, batch_y) in enumerate(data_loader):
        batch_x, batch_y = prepare_batch(
            batch_x=batch_x, batch_y=batch_y, 
            device=device, precision=precision
        )

        with autocast_ctx:
            output = model(batch_x)
            loss = criterion(output, batch_y)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss = {loss_value}, stopping training")
            sys.exit(1)

        loss = loss / accum_iter
        loss.backward()
        if (data_iter + 1) % accum_iter == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        total_loss += loss_value
    
    avg_train_loss = total_loss / len(data_loader)
    return avg_train_loss


@torch.no_grad()
def evaluate(
        model: nn.Module,
        criterion: nn.Module,
        data_loader: torch.utils.data.DataLoader,
        device: torch.device,
        args,
        metric_fn=None,
        compute_metrics=True
    ):
    """
    Evaluate model on validation/test data

    Args:
        model: Model to evaluate
        criterion: Loss function
        data_loader: Data loader
        device: Device to use
        args: Arguments
        metric_fn: Metric computation function (optional)
        compute_metrics: Whether to compute metrics (can disable for speed)

    Returns:
        avg_val_loss (float): Average loss
        avg_metric (float): Average metric value (if metric_fn provided and compute_metrics=True)
    """
    model.eval()
    val_loss = 0.0
    val_metric = 0.0
    precision = args.precision
    device_type = args.device

    use_amp = (device_type == 'cuda') and (precision != torch.float32)
    autocast_ctx = (
        torch.amp.autocast(device_type=device_type, dtype=precision)
        if use_amp else nullcontext()
    )

    output_list = list()
    label_list = list()

    for (batch_x, batch_y) in data_loader:
        batch_x, batch_y = prepare_batch(
            batch_x, batch_y, device=device, precision=precision
        )

        with autocast_ctx:
            output = model(batch_x)
            loss = criterion(output, batch_y)

            output_list.append(output)
            label_list.append(batch_y)

        loss_value = loss.item()
        val_loss += loss_value

    avg_val_loss = val_loss / len(data_loader)

    # Calculate metric if requested and function provided
    if compute_metrics and metric_fn is not None:
        output_list = torch.cat(output_list, dim=0)
        label_list = torch.cat(label_list, dim=0)
        avg_metric = metric_fn(output_list, label_list)
        return avg_val_loss, avg_metric

    return avg_val_loss
