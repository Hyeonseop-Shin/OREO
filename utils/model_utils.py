import torch
import torch.nn as nn


def unwrap_model(model):
    """
    Unwrap model from DDP wrapper if necessary

    Args:
        model: Model (potentially wrapped with DDP)

    Returns:
        Unwrapped model
    """
    if isinstance(model, nn.parallel.DistributedDataParallel):
        return model.module
    return model


def is_ddp_model(model):
    """Check if model is wrapped with DDP"""
    return isinstance(model, nn.parallel.DistributedDataParallel)


def get_model_device(model):
    """Get device of model parameters"""
    return next(model.parameters()).device


def count_parameters(model):
    """
    Count trainable parameters in model

    Args:
        model: PyTorch model

    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def print_model_info(model, logger=None):
    """
    Print model information

    Args:
        model: PyTorch model
        logger: Logger instance (optional)
    """
    num_params = count_parameters(model)
    device = get_model_device(model)
    is_ddp = is_ddp_model(model)

    info = [
        "=" * 80,
        "Model Information:",
        "=" * 80,
        f"Total Parameters: {num_params:,}",
        f"Device: {device}",
        f"Distributed (DDP): {is_ddp}",
        "=" * 80
    ]

    msg = "\n".join(info)
    if logger:
        logger.info(msg)
    else:
        print(msg)


def freeze_model(model):
    """Freeze all parameters in model"""
    for param in model.parameters():
        param.requires_grad = False


def unfreeze_model(model):
    """Unfreeze all parameters in model"""
    for param in model.parameters():
        param.requires_grad = True


def freeze_layers(model, layer_names):
    """
    Freeze specific layers by name

    Args:
        model: PyTorch model
        layer_names: List of layer names to freeze
    """
    for name, param in model.named_parameters():
        if any(layer_name in name for layer_name in layer_names):
            param.requires_grad = False
