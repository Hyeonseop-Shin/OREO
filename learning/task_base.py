import torch
import torch.nn as nn
import torch.optim as optim
import os
import numpy as np
from typing import Union

from utils.distributed import setup_distributed, is_main_process, get_rank, get_world_size, cleanup_distributed
from utils.logger import get_logger

class TaskBase():
    def __init__(self, args):
        self.args = args

        # Setup distributed training
        self.rank, self.world_size, self.device = setup_distributed(args)
        self.is_main_process = is_main_process()

        # Initialize logger
        self.logger = get_logger('Base', rank=self.rank)

        self.model = None

        if hasattr(args, "root_path"):
            self.root_path = args.root_path
            self.data_path = os.path.join(self.root_path, getattr(args, "data_path", "dataset"))
            self.result_path = os.path.join(self.root_path, getattr(args, "result_path", "results"))
            self.ckpt_path = os.path.join(self.root_path, getattr(args, "ckpt_path", "checkpoints"))

            # Only create directories on main process
            if self.is_main_process:
                os.makedirs(self.data_path, exist_ok=True)
                os.makedirs(self.result_path, exist_ok=True)
                os.makedirs(self.ckpt_path, exist_ok=True)
        
        self._init_lr()
        self.seed_fix()
        
    def count_parameters(self):
        """Count and print number of trainable parameters"""
        assert self.model is not None, "Model is not defined"
        params = [p.numel() for p in self.model.parameters() if p.requires_grad]
        self.logger.info(f"Number of Trainable Params: {sum(params):,}")
        return sum(params)

    def print_model(self):
        """Print model architecture"""
        assert self.model is not None, "Model is not defined"
        if self.is_main_process:
            print(str(self.model))

    def seed_fix(self):
        seed = self.args.seed
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    def _init_lr(self):
        if self.args.lr is None:
            # Scale learning rate by world size for DDP
            eff_batch_size = self.args.batch_size * getattr(self.args, "accum_iter", 1) * self.world_size
            self.args.lr = self.args.blr * eff_batch_size / 256
        if not hasattr(self.args, "lr_min") or self.args.lr_min is None:
            self.args.lr_min = self.args.lr * 0.01
    
    def _select_optimizer(self):
        assert self.model is not None, "Model is not defined"

        if self.args.optimizer == "sgd":
            optimizer = optim.SGD(self.model.parameters(), lr=self.args.lr, momentum=0.9)
        elif self.args.optimizer == "adam":
            optimizer = optim.Adam(self.model.parameters(), lr=self.args.lr, betas=tuple(self.args.betas))
        elif self.args.optimizer == "adamw":
            optimizer = optim.AdamW(self.model.parameters(), lr=self.args.lr, betas=tuple(self.args.betas))
        return optimizer
    
    def _select_criterion(self):
        criterion_name = getattr(self.args, 'criterion', 'mse').lower()

        if criterion_name == 'mse':
            criterion = nn.MSELoss()
        elif criterion_name == 'mae' or criterion_name == 'l1':
            criterion = nn.L1Loss()
        elif criterion_name == 'crossentropy' or criterion_name == 'ce':
            criterion = nn.CrossEntropyLoss()
        elif criterion_name == 'bce':
            criterion = nn.BCEWithLogitsLoss()
        elif criterion_name == 'huber':
            criterion = nn.HuberLoss()
        else:
            raise ValueError(f"Unknown criterion: {criterion_name}")

        return criterion

    def _calculate_metric(self, output: torch.Tensor, target: torch.Tensor) -> float:
        """Calculate evaluation metric based on args.metric"""
        metric_name = getattr(self.args, 'metric', 'mse').lower()

        with torch.no_grad():
            if metric_name == 'mse':
                metric = nn.functional.mse_loss(output, target).item()
            elif metric_name == 'mae' or metric_name == 'l1':
                metric = nn.functional.l1_loss(output, target).item()
            elif metric_name == 'rmse':
                metric = torch.sqrt(nn.functional.mse_loss(output, target)).item()
            elif metric_name == 'accuracy':
                # For classification: assumes output is logits, target is class indices
                pred = output.argmax(dim=-1)
                if target.dim() > 1 and target.size(-1) > 1:
                    # If target is one-hot encoded
                    target = target.argmax(dim=-1)
                metric = (pred == target).float().mean().item()
            else:
                # Default to MSE
                metric = nn.functional.mse_loss(output, target).item()

        return metric
    
    def _save_checkpoint(self,
                         model: nn.Module,
                         optimizer: optim.Optimizer,
                         epoch: int,
                         scaler=None,
                         verbose=False):
        # Only save on rank 0 in distributed training
        if not self.is_main_process:
            return

        ckpt_name = f"{self.args.model.lower()}_e{epoch}.pth"
        save_path = os.path.join(self.ckpt_path, ckpt_name)

        checkpoint = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "args": vars(self.args)
        }

        if scaler is not None:
            checkpoint["scaler"] = scaler.state_dict()

        torch.save(checkpoint, save_path)
        if verbose:
            self.logger.info(f"Checkpoint saved at {save_path}")

    def _load_checkpoint(self, 
                         ckpt_name: str, 
                         model: nn.Module, 
                         optimizer: Union[optim.Optimizer, None]=None, 
                         scaler=None, 
                         verbose=True):
        ckpt_name_only = os.path.splitext(ckpt_name)[0]
        candidates = [
            f for f in os.listdir(self.ckpt_path)
            if os.path.splitext(f)[0] == ckpt_name_only and os.path.splitext(f)[1] in (".pth", ".pt")
        ]
        if len(candidates) == 0:
            raise FileNotFoundError(
                f"No checkpoint named '{ckpt_name}' (base='{ckpt_name_only}') found in {self.ckpt_path}"
            )
        assert len(candidates) == 1, f"Multiple checkpoints found with the same name {ckpt_name_only}."

        load_path = os.path.join(self.ckpt_path, candidates[0])
        checkpoint = torch.load(load_path, map_location="cpu")
        model.load_state_dict(checkpoint["model"])

        if optimizer is not None:
            optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler is not None and "scaler" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler"])
        self.args.ckpt_args = checkpoint.get("args", None)

        if verbose:
            self.logger.info(f"Loaded checkpoint from {load_path}")
        return checkpoint.get("epoch", 0)
    
    def _build_model(self):
        pass

    def _get_data_loader(self):
        pass

    def train(self, val: bool=True):
        pass

    def val(self):
        pass

    def test(self):
        pass