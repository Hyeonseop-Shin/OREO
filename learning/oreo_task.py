"""
OREO Task
Implements OREO training and evaluation for multi-step reasoning
"""

import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np
from tqdm import tqdm

from models.OREO import OREOConfig, PolicyModel, ValueModel
from dataset.oreo_data_provider import oreo_data_provider
from learning.task_base import TaskBase
from learning.oreo_engine import train_sft_epoch, train_oreo_epoch, evaluate_reasoning
from utils.lr_scheduler import adjust_learning_rate
from utils.distributed import barrier
from utils.logger import get_logger
from utils.model_utils import unwrap_model
from utils.early_stopping import EarlyStopping


class OREOTask(TaskBase):
    """OREO Task for offline RL reasoning training"""

    def __init__(self, args):
        super().__init__(args)

        # Initialize logger
        self.logger = get_logger('OREO', rank=self.rank)

        # Build policy and value models
        self.logger.info("Building OREO models...")
        self.policy_model, self.value_model = self._build_model()

        # Move to device
        self.policy_model = self.policy_model.to(self.device)
        self.value_model = self.value_model.to(self.device)

        # Wrap in DDP if distributed
        if args.distributed:
            self.logger.info(f"Using DistributedDataParallel with {self.world_size} GPUs")
            self.policy_model = nn.parallel.DistributedDataParallel(
                self.policy_model,
                device_ids=[self.rank],
                output_device=self.rank,
                find_unused_parameters=False
            )
            self.value_model = nn.parallel.DistributedDataParallel(
                self.value_model,
                device_ids=[self.rank],
                output_device=self.rank,
                find_unused_parameters=False
            )
        elif torch.cuda.is_available():
            self.logger.info(f"Using single GPU: {self.device}")
        else:
            self.logger.info("Using CPU")

        # Get tokenizer from policy model
        self.tokenizer = unwrap_model(self.policy_model).tokenizer

    def _build_model(self):
        """Build policy and value models"""
        base_model = getattr(self.args, 'base_model', 'Qwen/Qwen2.5-Math-1.5B')

        # Create config
        config = OREOConfig.from_pretrained(base_model)
        config.max_seq_length = getattr(self.args, 'max_seq_length', 512)
        config.share_backbone = getattr(self.args, 'share_backbone', True)
        config.use_gradient_checkpointing = getattr(self.args, 'use_gradient_checkpointing', True)
        config.value_head_hidden_dim = getattr(self.args, 'value_head_hidden_dim', 256)

        # Build models
        self.logger.info(f"Loading base model: {base_model}")
        policy = PolicyModel(config)
        value = ValueModel(config, policy_model=policy if config.share_backbone else None)

        self.logger.info(f"Policy model parameters: {sum(p.numel() for p in policy.parameters()):,}")
        self.logger.info(f"Value model parameters: {sum(p.numel() for p in value.parameters()):,}")

        return policy, value

    def _get_data_loader(self, flag='train', trajectory_file=None):
        """Get data loader for OREO training/evaluation"""
        reasoning_dataset = getattr(self.args, 'reasoning_dataset', 'gsm8k')

        # Determine batch size
        if flag == 'train':
            batch_size = self.args.batch_size
        else:
            batch_size = getattr(self.args, 'val_batch_size', None) or self.args.batch_size

        dataset, dataloader = oreo_data_provider(
            dataset_path=getattr(self.args, 'dataset_path', 'dataset'),
            dataset_name=reasoning_dataset,
            train_ratio=getattr(self.args, 'train_ratio', 0.8),
            batch_size=batch_size,
            num_workers=getattr(self.args, 'num_workers', 4),
            drop_last=getattr(self.args, 'drop_last', False),
            flag=flag,
            distributed=self.args.distributed,
            world_size=self.world_size,
            rank=self.rank,
            tokenizer_name=getattr(self.args, 'base_model', 'Qwen/Qwen2.5-Math-1.5B'),
            max_seq_length=getattr(self.args, 'max_seq_length', 512),
            trajectory_file=trajectory_file,
        )

        return dataset, dataloader

    def train_sft(self):
        """Supervised Fine-Tuning phase"""
        self.logger.info("Starting SFT training...")

        # Get data loaders
        _, train_loader = self._get_data_loader(flag='train')
        _, val_loader = self._get_data_loader(flag='val')

        # Optimizer (only for policy model in SFT)
        policy_optimizer = optim.AdamW(
            self.policy_model.parameters(),
            lr=self.args.lr,
            betas=tuple(getattr(self.args, 'betas', [0.9, 0.999])),
        )

        # Training configuration
        start_epoch = getattr(self.args, 'start_epoch', 0)
        last_epoch = start_epoch + self.args.epochs
        best_loss = np.inf

        # Early stopping
        early_stopping = None
        if getattr(self.args, 'early_stopping', False):
            early_stopping = EarlyStopping(
                patience=getattr(self.args, 'patience', 10),
                min_delta=getattr(self.args, 'min_delta', 0.0),
                mode='min',
                verbose=self.is_main_process and getattr(self.args, 'verbose', False)
            )

        # Training loop
        for epoch in range(start_epoch, last_epoch):
            start_time = time.perf_counter()

            # Adjust learning rate
            adjust_learning_rate(
                optimizer=policy_optimizer,
                epoch=epoch - start_epoch,
                total_epoch=self.args.epochs,
                lr_scheduler=getattr(self.args, 'lr_scheduler', 'constant'),
                lr_init=self.args.lr,
                lr_min=getattr(self.args, 'lr_min', self.args.lr * 0.01),
                verbose=getattr(self.args, 'verbose', False)
            )

            # Train one epoch
            train_loss = train_sft_epoch(
                policy_model=self.policy_model,
                data_loader=train_loader,
                optimizer=policy_optimizer,
                device=self.device,
                args=self.args
            )

            train_time = time.perf_counter() - start_time

            # Validation
            val_loss = 0.0
            if val_loader:
                val_start = time.perf_counter()
                self.policy_model.eval()
                val_total_loss = 0.0

                with torch.no_grad():
                    for batch in val_loader:
                        input_ids = batch['input_ids'].to(self.device)
                        attention_mask = batch['attention_mask'].to(self.device)
                        labels = batch['labels'].to(self.device)

                        loss, _ = self.policy_model(input_ids, attention_mask, labels)
                        val_total_loss += loss.item()

                val_loss = val_total_loss / len(val_loader)
                val_time = time.perf_counter() - val_start
            else:
                val_time = 0.0

            # Log
            if self.is_main_process:
                log_msg = (
                    f"[SFT] Epoch [{epoch:3d}/{last_epoch:3d}]  "
                    f"Train Loss: {train_loss:.5f}  "
                    f"Train Time: {train_time:.2f}s"
                )
                if val_loader:
                    log_msg += f"  Val Loss: {val_loss:.5f}  Val Time: {val_time:.2f}s"

                self.logger.info(log_msg)

            # Save checkpoint if improved
            current_loss = val_loss if val_loader else train_loss
            if current_loss < best_loss:
                best_loss = current_loss
                if self.is_main_process:
                    self._save_checkpoint_oreo(
                        policy_model=unwrap_model(self.policy_model),
                        value_model=unwrap_model(self.value_model),
                        epoch=epoch,
                        prefix="sft"
                    )

            # Early stopping
            if early_stopping and self.is_main_process:
                if early_stopping(current_loss, epoch):
                    self.logger.info(f"Early stopping triggered at epoch {epoch}")
                    break

        self.logger.info("SFT training complete!")

    def train_oreo(self):
        """OREO Offline RL training phase"""
        self.logger.info("Starting OREO RL training...")

        # Get data loaders (with trajectories)
        trajectory_file = getattr(self.args, 'trajectory_file', None)
        _, train_loader = self._get_data_loader(flag='train', trajectory_file=trajectory_file)

        # Optimizers for both policy and value
        policy_optimizer = optim.AdamW(
            self.policy_model.parameters(),
            lr=getattr(self.args, 'policy_lr', 3e-6),
            betas=tuple(getattr(self.args, 'betas', [0.9, 0.999])),
        )

        value_optimizer = optim.AdamW(
            self.value_model.parameters(),
            lr=getattr(self.args, 'value_lr', 1e-5),
            betas=tuple(getattr(self.args, 'betas', [0.9, 0.999])),
        )

        # Training configuration
        start_epoch = getattr(self.args, 'start_epoch', 0)
        last_epoch = start_epoch + self.args.epochs

        # Training loop
        for epoch in range(start_epoch, last_epoch):
            start_time = time.perf_counter()

            # Train one epoch
            policy_loss, value_loss, metrics = train_oreo_epoch(
                policy_model=self.policy_model,
                value_model=self.value_model,
                data_loader=train_loader,
                policy_optimizer=policy_optimizer,
                value_optimizer=value_optimizer,
                device=self.device,
                args=self.args
            )

            train_time = time.perf_counter() - start_time

            # Log
            if self.is_main_process:
                log_msg = (
                    f"[OREO] Epoch [{epoch:3d}/{last_epoch:3d}]  "
                    f"Policy Loss: {policy_loss:.5f}  "
                    f"Value Loss: {value_loss:.5f}  "
                    f"Advantage: {metrics['mean_advantage']:.5f}  "
                    f"Q-Value: {metrics['mean_q_value']:.5f}  "
                    f"Time: {train_time:.2f}s"
                )
                self.logger.info(log_msg)

            # Save checkpoint periodically
            if (epoch + 1) % 10 == 0 and self.is_main_process:
                self._save_checkpoint_oreo(
                    policy_model=unwrap_model(self.policy_model),
                    value_model=unwrap_model(self.value_model),
                    epoch=epoch,
                    prefix="oreo"
                )

        self.logger.info("OREO RL training complete!")

    def test(self):
        """Evaluate OREO model on test set"""
        self.logger.info("Starting evaluation...")

        # Load checkpoint if specified
        if hasattr(self.args, 'ckpt_name') and self.args.ckpt_name:
            self._load_checkpoint_oreo(
                ckpt_name=self.args.ckpt_name,
                policy_model=unwrap_model(self.policy_model),
                value_model=unwrap_model(self.value_model),
            )

        # Synchronize all processes
        barrier()

        # Get test loader
        _, test_loader = self._get_data_loader(flag='test')

        # Evaluate
        metrics = evaluate_reasoning(
            policy_model=self.policy_model,
            tokenizer=self.tokenizer,
            test_loader=test_loader,
            device=self.device,
            args=self.args,
            max_new_tokens=getattr(self.args, 'max_new_tokens', 512),
        )

        # Log results
        if self.is_main_process:
            self.logger.info("\n" + "="*60)
            self.logger.info("EVALUATION RESULTS")
            self.logger.info("="*60)
            for key, value in metrics.items():
                if isinstance(value, float):
                    self.logger.info(f"  {key}: {value:.4f}")
                else:
                    self.logger.info(f"  {key}: {value}")
            self.logger.info("="*60)

    def _save_checkpoint_oreo(self, policy_model, value_model, epoch, prefix="oreo"):
        """Save both policy and value model checkpoints"""
        if not self.is_main_process:
            return

        # Save policy
        policy_name = f"{prefix}_policy_e{epoch}.pth"
        policy_path = os.path.join(self.ckpt_path, policy_name)
        torch.save(policy_model.state_dict(), policy_path)

        # Save value
        value_name = f"{prefix}_value_e{epoch}.pth"
        value_path = os.path.join(self.ckpt_path, value_name)
        torch.save(value_model.state_dict(), value_path)

        self.logger.info(f"Saved checkpoints: {policy_name}, {value_name}")

    def _load_checkpoint_oreo(self, ckpt_name, policy_model, value_model):
        """Load both policy and value model checkpoints"""
        import os

        # Construct paths
        policy_ckpt = ckpt_name.replace('_value_', '_policy_')
        value_ckpt = ckpt_name.replace('_policy_', '_value_')

        policy_path = os.path.join(self.ckpt_path, policy_ckpt if policy_ckpt.endswith('.pth') else f"{policy_ckpt}.pth")
        value_path = os.path.join(self.ckpt_path, value_ckpt if value_ckpt.endswith('.pth') else f"{value_ckpt}.pth")

        # Load policy
        if os.path.exists(policy_path):
            state_dict = torch.load(policy_path, map_location='cpu')
            policy_model.load_state_dict(state_dict)
            self.logger.info(f"Loaded policy from: {policy_path}")
        else:
            self.logger.warning(f"Policy checkpoint not found: {policy_path}")

        # Load value
        if os.path.exists(value_path):
            state_dict = torch.load(value_path, map_location='cpu')
            value_model.load_state_dict(state_dict)
            self.logger.info(f"Loaded value from: {value_path}")
        else:
            self.logger.warning(f"Value checkpoint not found: {value_path}")


import os
