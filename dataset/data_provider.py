import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from sklearn.preprocessing import StandardScaler
import os
import numpy as np
import pandas as pd

class CustomDataset(Dataset):
    def __init__(self, 
                 dataset_path='dataset',
                 dataset_name=None,
                 scale: bool=True,
                 train_ratio=0.8,
                 flag='train'):
        self.flag = flag.lower()

        assert self.flag in ['train', 'val', 'test']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
        self.scale = scale

        self.root_path = os.path.join(dataset_path, dataset_name)
        self.train_ratio = train_ratio
        if scale:
            self.scaler = StandardScaler()

        self.__read_data__()

    def __read_data__(self):
        pass

    def __len__(self):
        pass

    def __getitem__(self, index):
        pass

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


def data_provider(dataset_path,
                  dataset_name,
                  train_ratio=0.8,
                  batch_size=16,
                  num_workers: int=2,
                  drop_last: bool=False,
                  scale: bool=True,
                  flag='train',
                  distributed=False,
                  world_size=1,
                  rank=0):
    """
    Create dataset and dataloader

    Args:
        dataset_path: Path to dataset directory
        dataset_name: Name of dataset
        train_ratio: Train/val split ratio
        batch_size: Batch size
        num_workers: Number of worker processes
        drop_last: Drop last incomplete batch
        scale: Whether to scale features
        flag: 'train', 'val', or 'test'
        distributed: Whether using distributed training
        world_size: Number of processes (for DDP)
        rank: Process rank (for DDP)

    Returns:
        dataset, dataloader
    """
    flag = flag.lower()
    assert flag in ['train', 'val', 'test'], f"Invalid flag {flag}"

    dataset = CustomDataset(
        dataset_path=dataset_path,
        dataset_name=dataset_name,
        scale=scale,
        train_ratio=train_ratio,
        flag=flag
    )

    # Setup sampler and shuffle
    if distributed:
        # Use DistributedSampler for DDP
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=(flag == 'train'),
            drop_last=drop_last
        )
        shuffle = False  # Shuffle handled by DistributedSampler
    else:
        sampler = None
        shuffle = (flag == 'train')

    dataloader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last if not distributed else False,  # DistributedSampler handles drop_last
        pin_memory=True if torch.cuda.is_available() else False
    )

    return dataset, dataloader

