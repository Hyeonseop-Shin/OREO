import numpy as np


class EarlyStopping:
    """
    Early stopping to stop training when monitored metric doesn't improve

    Args:
        patience (int): Number of epochs to wait for improvement before stopping
        min_delta (float): Minimum change in monitored value to qualify as improvement
        mode (str): 'min' for metrics that should decrease (loss), 'max' for metrics that should increase (accuracy)
        verbose (bool): Whether to print early stopping messages
    """

    def __init__(self, patience=10, min_delta=0.0, mode='min', verbose=False):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.verbose = verbose

        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

        # Determine comparison function based on mode
        if mode == 'min':
            self.is_better = lambda current, best: current < best - min_delta
            self.best_score = np.inf
        elif mode == 'max':
            self.is_better = lambda current, best: current > best + min_delta
            self.best_score = -np.inf
        else:
            raise ValueError(f"Mode {mode} not supported. Use 'min' or 'max'.")

    def __call__(self, score, epoch):
        """
        Call early stopping check

        Args:
            score (float): Current metric value to monitor
            epoch (int): Current epoch number

        Returns:
            bool: True if training should stop, False otherwise
        """
        if self.is_better(score, self.best_score):
            # Improvement detected
            self.best_score = score
            self.best_epoch = epoch
            self.counter = 0
            return False
        else:
            # No improvement
            self.counter += 1
            if self.verbose:
                print(f"EarlyStopping counter: {self.counter}/{self.patience} (best: {self.best_score:.5f} at epoch {self.best_epoch})")

            if self.counter >= self.patience:
                self.early_stop = True
                if self.verbose:
                    print(f"Early stopping triggered! No improvement for {self.patience} epochs.")
                    print(f"Best score: {self.best_score:.5f} at epoch {self.best_epoch}")
                return True

        return False

    def reset(self):
        """Reset early stopping state"""
        self.counter = 0
        self.early_stop = False
        if self.mode == 'min':
            self.best_score = np.inf
        else:
            self.best_score = -np.inf
        self.best_epoch = 0

    def state_dict(self):
        """Return state dictionary for checkpointing"""
        return {
            'counter': self.counter,
            'best_score': self.best_score,
            'best_epoch': self.best_epoch,
            'early_stop': self.early_stop
        }

    def load_state_dict(self, state_dict):
        """Load state from dictionary"""
        self.counter = state_dict['counter']
        self.best_score = state_dict['best_score']
        self.best_epoch = state_dict['best_epoch']
        self.early_stop = state_dict['early_stop']

    def __repr__(self):
        return (f"EarlyStopping(patience={self.patience}, min_delta={self.min_delta}, "
                f"mode='{self.mode}', counter={self.counter}, best_score={self.best_score:.5f})")
