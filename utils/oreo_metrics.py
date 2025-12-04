"""
OREO Evaluation Metrics
Metrics for reasoning tasks
"""

import torch
import numpy as np
from typing import List, Dict


def accuracy(predictions, ground_truths):
    """
    Compute accuracy (exact match rate)

    Args:
        predictions: List of predicted answers
        ground_truths: List of ground truth answers

    Returns:
        accuracy: Float (0.0 to 1.0)
    """
    from .answer_extraction import check_answer_correctness

    if len(predictions) != len(ground_truths):
        raise ValueError(f"Length mismatch: {len(predictions)} vs {len(ground_truths)}")

    correct = sum(
        check_answer_correctness(pred, gt)
        for pred, gt in zip(predictions, ground_truths)
    )

    acc = correct / len(predictions) if predictions else 0.0
    return acc


def average_reward(rewards):
    """
    Compute average reward

    Args:
        rewards: List or tensor of rewards

    Returns:
        avg_reward: Float
    """
    if isinstance(rewards, torch.Tensor):
        return rewards.mean().item()
    elif isinstance(rewards, list):
        return np.mean(rewards) if rewards else 0.0
    else:
        return float(np.mean(rewards))


def trajectory_length(trajectories):
    """
    Compute average trajectory length (number of reasoning steps)

    Args:
        trajectories: List of trajectory texts

    Returns:
        avg_length: Float
    """
    lengths = []

    for traj in trajectories:
        # Count sentences or newlines as steps
        steps = traj.split('\n')
        steps = [s.strip() for s in steps if s.strip()]
        lengths.append(len(steps))

    return np.mean(lengths) if lengths else 0.0


def step_correctness(step_predictions, step_ground_truths):
    """
    Compute step-by-step accuracy (if step annotations available)

    Args:
        step_predictions: List of lists (steps per problem)
        step_ground_truths: List of lists (ground truth steps per problem)

    Returns:
        step_acc: Float
    """
    total_steps = 0
    correct_steps = 0

    for pred_steps, gt_steps in zip(step_predictions, step_ground_truths):
        for pred, gt in zip(pred_steps, gt_steps):
            total_steps += 1
            if pred.strip() == gt.strip():
                correct_steps += 1

    return correct_steps / total_steps if total_steps > 0 else 0.0


def compute_all_metrics(predictions, ground_truths, trajectories=None, rewards=None):
    """
    Compute all metrics at once

    Args:
        predictions: List of predicted answers
        ground_truths: List of ground truth answers
        trajectories: Optional list of trajectory texts
        rewards: Optional list/tensor of rewards

    Returns:
        metrics: Dict with all metrics
    """

    metrics = {}

    # Accuracy
    metrics['accuracy'] = accuracy(predictions, ground_truths)

    # Average reward
    if rewards is not None:
        metrics['avg_reward'] = average_reward(rewards)

    # Trajectory length
    if trajectories is not None:
        metrics['avg_trajectory_length'] = trajectory_length(trajectories)

    # Count predictions
    metrics['num_predictions'] = len(predictions)

    return metrics


def print_metrics(metrics: Dict, prefix=""):
    """
    Pretty print metrics

    Args:
        metrics: Dict of metrics
        prefix: Prefix string for logging
    """
    print(f"\n{prefix}Metrics:")
    print("=" * 50)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")

    print("=" * 50)
