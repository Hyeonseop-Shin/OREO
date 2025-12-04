import torch
import torch.nn as nn
import time
import numpy as np
from tqdm import tqdm

from models import *
from dataset.data_provider import data_provider
from learning.task_base import TaskBase
from learning.task_engine import train_one_epoch, evaluate
from utils.lr_scheduler import adjust_learning_rate
from utils.distributed import barrier
from utils.logger import get_logger
from utils.model_utils import unwrap_model, is_ddp_model
from utils.early_stopping import EarlyStopping


class Task(TaskBase):
    def __init__(self, args):
        super().__init__(args)

        # Initialize logger
        self.logger = get_logger('Task', rank=self.rank)

        # Build and move model to device
        self.model = self._build_model().to(self.device)

        # Wrap model with DDP if distributed training
        if args.distributed:
            self.logger.info(f"Using DistributedDataParallel with {self.world_size} GPUs")
            self.model = nn.parallel.DistributedDataParallel(
                self.model,
                device_ids=[self.rank],
                output_device=self.rank,
                find_unused_parameters=False
            )
        elif torch.cuda.is_available():
            self.logger.info(f"Using single GPU: {self.device}")
        else:
            self.logger.info("Using CPU")
    
    def _build_model(self) -> nn.Module:
        model_name = self.args.model

        if model_name == 'mymodel':
            model = MyModel()
        else:
            raise NotImplementedError(f"Model {model_name} is not implemented.")
        
        return model

    def _get_data_loader(self, flag='train'):
        # Determine batch size
        if flag == 'train':
            batch_size = self.args.batch_size
        else:
            # Use val_batch_size if specified, otherwise use batch_size
            batch_size = getattr(self.args, 'val_batch_size', None) or self.args.batch_size

        dataset, dataloader = data_provider(
            dataset_path=self.args.dataset_path,
            dataset_name=self.args.dataset,
            train_ratio=self.args.train_ratio,
            batch_size=batch_size,
            num_workers=self.args.num_workers,
            drop_last=self.args.drop_last,
            scale=self.args.scale,
            flag=flag,
            distributed=self.args.distributed,
            world_size=self.world_size,
            rank=self.rank
        )
        return dataset, dataloader

    def _setup_training(self, val=True):
        """Setup data loaders, optimizer, and criterion for training"""
        _, train_loader = self._get_data_loader(flag='train')
        val_loader = None
        if val:
            _, val_loader = self._get_data_loader(flag='val')

        optimizer = self._select_optimizer()
        criterion = self._select_criterion()

        return train_loader, val_loader, optimizer, criterion

    def _log_epoch(self, epoch, last_epoch, train_loss, train_time, val_loss=None, val_metric=None, val_time=None, pbar=None):
        """Log epoch training information"""
        metric_name = getattr(self.args, 'metric', 'mse').upper()

        # Build log message
        log = (
            f"Epoch: [{epoch:3d}/{last_epoch:3d}]  "
            f"Train Loss: {train_loss:.5f}\t"
            f"Train Time: {train_time:.3f}s\t"
        )

        if val_loss is not None:
            log += f"Val Loss: {val_loss:.5f}"
            if val_metric is not None:
                log += f"\t{metric_name}: {val_metric:.5f}"
            log += f"\tVal Time: {val_time:.3f}s"

        # Update tqdm or print
        if pbar is not None:
            # Update tqdm postfix
            postfix_dict = {
                'train_loss': f'{train_loss:.5f}',
                'train_time': f'{train_time:.1f}s'
            }
            if val_loss is not None:
                postfix_dict['val_loss'] = f'{val_loss:.5f}'
                if val_metric is not None:
                    postfix_dict[metric_name.lower()] = f'{val_metric:.5f}'
            pbar.set_postfix(postfix_dict)
        else:
            # Traditional logging
            self.logger.print_once(log)

    def _should_save_checkpoint(self, current_loss, best_loss):
        """Check if current checkpoint should be saved"""
        return current_loss < best_loss

    def train(self, val=True):
        """Main training loop"""
        self.logger.info("Start training...")

        # Setup training components
        train_loader, val_loader, optimizer, criterion = self._setup_training(val)

        # Training configuration
        start_epoch = self.args.start_epoch
        last_epoch = start_epoch + self.args.epochs
        best_loss = np.inf

        # Early stopping setup
        early_stopping = None
        if self.args.early_stopping:
            early_stopping = EarlyStopping(
                patience=self.args.patience,
                min_delta=self.args.min_delta,
                mode='min',  # Monitoring loss (lower is better)
                verbose=self.is_main_process and self.args.verbose
            )
            self.logger.info(f"Early stopping enabled: patience={self.args.patience}, min_delta={self.args.min_delta}")

        # Training history
        train_loss_list = []
        val_loss_list = []
        val_metric_list = []

        # Setup progress bar
        use_tqdm = self.args.use_tqdm and self.is_main_process
        pbar = None
        if use_tqdm:
            pbar = tqdm(
                range(start_epoch, last_epoch),
                desc='Training',
                ncols=120,
                bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}] {postfix}'
            )
            epoch_iter = pbar
        else:
            epoch_iter = range(start_epoch, last_epoch)

        # Training loop
        for epoch in epoch_iter:
            start_time = time.perf_counter()

            # Adjust learning rate
            adjust_learning_rate(
                optimizer=optimizer,
                epoch=epoch - start_epoch,
                total_epoch=self.args.epochs,
                lr_scheduler=self.args.lr_scheduler,
                lr_init=self.args.lr,
                lr_min=self.args.lr_min,
                verbose=self.args.verbose
            )

            # Train one epoch
            train_loss = train_one_epoch(
                model=self.model,
                data_loader=train_loader,
                optimizer=optimizer,
                criterion=criterion,
                device=self.device,
                args=self.args
            )
            train_loss_list.append(train_loss)
            train_time = time.perf_counter() - start_time

            # Validation
            val_loss, val_metric, val_time = None, None, None
            if val:
                # Determine if we should compute metrics
                compute_metrics = self.args.compute_metrics
                metric_fn = self._calculate_metric if compute_metrics else None

                val_result = evaluate(
                    model=self.model,
                    data_loader=val_loader,
                    criterion=criterion,
                    device=self.device,
                    args=self.args,
                    metric_fn=metric_fn,
                    compute_metrics=compute_metrics
                )

                # Handle result based on whether metrics were computed
                if compute_metrics and isinstance(val_result, tuple):
                    val_loss, val_metric = val_result
                    val_metric_list.append(val_metric)
                else:
                    val_loss = val_result

                val_time = time.perf_counter() - train_time - start_time
                val_loss_list.append(val_loss)

            # Log epoch results
            self._log_epoch(epoch, last_epoch, train_loss, train_time, val_loss, val_metric, val_time, pbar=pbar)

            # Save checkpoint if improved
            current_loss = val_loss if val else train_loss
            if self._should_save_checkpoint(current_loss, best_loss):
                best_loss = current_loss
                self._save_checkpoint(
                    model=unwrap_model(self.model),
                    optimizer=optimizer,
                    epoch=epoch,
                    verbose=self.args.verbose
                )

            # Early stopping check
            if early_stopping is not None and self.is_main_process:
                if early_stopping(current_loss, epoch):
                    if pbar:
                        pbar.close()
                    self.logger.info(f"Early stopping triggered at epoch {epoch}")
                    self.logger.info(f"Best metric: {early_stopping.best_score:.5f} at epoch {early_stopping.best_epoch}")
                    break

            if self.args.verbose and self.is_main_process and not use_tqdm:
                print()

        # Close progress bar
        if pbar is not None:
            pbar.close()

    def test(self):
        """Test the model on test dataset"""
        self.logger.info("Start testing...")

        # Load checkpoint
        self._load_checkpoint(
            ckpt_name=self.args.ckpt_name,
            model=unwrap_model(self.model)
        )

        # Synchronize all processes after loading checkpoint
        barrier()

        # Prepare test data
        _, test_loader = self._get_data_loader(flag='test')
        criterion = self._select_criterion()

        # Determine if we should compute metrics
        compute_metrics = self.args.compute_metrics
        metric_fn = self._calculate_metric if compute_metrics else None

        # Evaluate
        test_result = evaluate(
            model=self.model,
            criterion=criterion,
            data_loader=test_loader,
            device=self.device,
            args=self.args,
            metric_fn=metric_fn,
            compute_metrics=compute_metrics
        )

        # Log results
        metric_name = getattr(self.args, 'metric', 'mse').upper()

        if compute_metrics and isinstance(test_result, tuple):
            test_loss, test_metric = test_result
            self.logger.info(f"Test Loss: {test_loss:.5f}\tTest {metric_name}: {test_metric:.5f}")
        else:
            test_loss = test_result if not isinstance(test_result, tuple) else test_result[0]
            self.logger.info(f"Test Loss: {test_loss:.5f}")

    

