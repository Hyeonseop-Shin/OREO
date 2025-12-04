"""
OREO Dataset Provider
Handles loading and processing reasoning trajectories for OREO training
"""

import os
import json
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer


class OREODataset(Dataset):
    """
    Dataset for OREO offline RL training
    Loads trajectories and provides state-action-reward-next_state tuples
    """

    def __init__(
        self,
        data_file,
        tokenizer,
        max_seq_length=512,
        mode='train',  # 'train', 'val', or 'test'
    ):
        """
        Args:
            data_file: Path to JSONL file with trajectories
            tokenizer: HuggingFace tokenizer
            max_seq_length: Maximum sequence length
            mode: Dataset split mode
        """
        self.data_file = data_file
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length
        self.mode = mode

        # Load trajectories
        self.trajectories = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                self.trajectories.append(data)

        print(f"Loaded {len(self.trajectories)} trajectories from {data_file}")

    def __len__(self):
        return len(self.trajectories)

    def __getitem__(self, idx):
        """
        Returns a single trajectory example

        For SFT mode: returns (problem, solution) for supervised learning
        For RL mode: returns state-action-reward tuples
        """
        traj = self.trajectories[idx]

        problem = traj['problem']
        solution = traj.get('solution', '')
        reward = traj.get('reward', 0.0)

        # Create full text
        full_text = f"Problem: {problem}\n\nSolution: {solution}"

        # Tokenize
        encoded = self.tokenizer(
            full_text,
            max_length=self.max_seq_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        input_ids = encoded['input_ids'].squeeze(0)  # [seq_len]
        attention_mask = encoded['attention_mask'].squeeze(0)  # [seq_len]

        # For language modeling, labels are input_ids shifted by 1
        labels = input_ids.clone()
        # Set padding tokens to -100 so they're ignored in loss
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
            'reward': torch.tensor(reward, dtype=torch.float32),
        }


class OREOReasoningDataset(Dataset):
    """
    Dataset for inference/evaluation
    Just provides problems (no solutions)
    """

    def __init__(
        self,
        data_file,
        tokenizer,
        max_seq_length=512,
    ):
        self.data_file = data_file
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

        # Load problems
        self.problems = []
        with open(data_file, 'r', encoding='utf-8') as f:
            for line in f:
                data = json.loads(line)
                self.problems.append(data)

        print(f"Loaded {len(self.problems)} problems from {data_file}")

    def __len__(self):
        return len(self.problems)

    def __getitem__(self, idx):
        problem_data = self.problems[idx]
        problem = problem_data['problem']
        answer = problem_data.get('answer', '')

        # Create prompt
        prompt = f"Problem: {problem}\n\nSolution: Let's solve this step by step.\n"

        # Tokenize
        encoded = self.tokenizer(
            prompt,
            max_length=self.max_seq_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoded['input_ids'].squeeze(0),
            'attention_mask': encoded['attention_mask'].squeeze(0),
            'problem': problem,
            'answer': answer,
        }


def oreo_data_provider(
    dataset_path="dataset",
    dataset_name="gsm8k",
    train_ratio=0.8,
    batch_size=32,
    num_workers=4,
    drop_last=False,
    flag='train',
    distributed=False,
    world_size=1,
    rank=0,
    tokenizer_name="Qwen/Qwen2.5-Math-1.5B",
    max_seq_length=512,
    trajectory_file=None,
):
    """
    Data provider for OREO training/evaluation

    Args:
        dataset_path: Path to dataset directory
        dataset_name: Dataset name ('gsm8k', 'math', 'test')
        train_ratio: Train/val split ratio
        batch_size: Batch size
        num_workers: Number of data loading workers
        drop_last: Drop last incomplete batch
        flag: 'train', 'val', or 'test'
        distributed: Use distributed sampler
        world_size: Number of processes for DDP
        rank: Process rank for DDP
        tokenizer_name: Tokenizer to use
        max_seq_length: Maximum sequence length
        trajectory_file: Path to collected trajectories (for RL training)

    Returns:
        dataset, dataloader
    """

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Determine data file
    if trajectory_file and os.path.exists(trajectory_file):
        # Use collected trajectories (for RL training)
        data_file = trajectory_file
    else:
        # Use original dataset (for SFT or evaluation)
        if dataset_name == 'gsm8k':
            if flag == 'test':
                data_file = os.path.join(dataset_path, "gsm8k_test.jsonl")
            else:
                data_file = os.path.join(dataset_path, "gsm8k_train.jsonl")
        elif dataset_name == 'math':
            if flag == 'test':
                data_file = os.path.join(dataset_path, "math_test.jsonl")
            else:
                data_file = os.path.join(dataset_path, "math_train.jsonl")
        elif dataset_name == 'test':
            data_file = os.path.join(dataset_path, "test_data_small.jsonl")
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")

    # Check if file exists
    if not os.path.exists(data_file):
        raise FileNotFoundError(
            f"Data file not found: {data_file}\n"
            f"Please run: python dataset/download_data.py --dataset {dataset_name}"
        )

    # Create dataset
    if flag == 'test':
        # For evaluation: just problems
        dataset = OREOReasoningDataset(
            data_file=data_file,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
        )
    else:
        # For training: full trajectories
        dataset = OREODataset(
            data_file=data_file,
            tokenizer=tokenizer,
            max_seq_length=max_seq_length,
            mode=flag,
        )

    # Train/val split
    if flag in ['train', 'val'] and not trajectory_file:
        total_size = len(dataset)
        train_size = int(total_size * train_ratio)

        if flag == 'train':
            indices = list(range(train_size))
        else:  # val
            indices = list(range(train_size, total_size))

        dataset = torch.utils.data.Subset(dataset, indices)

    # Create sampler
    if distributed and flag == 'train':
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True
        )
        shuffle = False
    else:
        sampler = None
        shuffle = (flag == 'train')

    # Create dataloader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        drop_last=drop_last,
        pin_memory=True,
    )

    return dataset, dataloader
