import sys
from utils.distributed import is_main_process, get_rank


class DistributedLogger:
    """Logger that only prints on main process in distributed training"""

    def __init__(self, name='Train', rank=None):
        self.name = name
        self.rank = rank if rank is not None else get_rank()
        self.is_main = is_main_process()

    def info(self, message):
        """Print info message (only on main process)"""
        if self.is_main:
            print(f"[{self.name}] {message}")

    def debug(self, message):
        """Print debug message with rank (all processes)"""
        print(f"[{self.name}] [Rank {self.rank}] {message}")

    def warning(self, message):
        """Print warning message (only on main process)"""
        if self.is_main:
            print(f"[{self.name}] WARNING: {message}", file=sys.stderr)

    def error(self, message):
        """Print error message (all processes)"""
        print(f"[{self.name}] [Rank {self.rank}] ERROR: {message}", file=sys.stderr)

    def print_once(self, message):
        """Print message only once (on main process)"""
        if self.is_main:
            print(message)

    def print_all(self, message):
        """Print message on all processes"""
        print(f"[Rank {self.rank}] {message}")


def get_logger(name='Train', rank=None):
    """Factory function to create a distributed logger"""
    return DistributedLogger(name=name, rank=rank)
