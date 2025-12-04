"""
OREO Training Engine
Implements training loops for SFT and offline RL phases
"""

import math
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
from contextlib import nullcontext

from utils.generation_utils import batch_generate
from utils.answer_extraction import extract_answer_from_batch
from utils.oreo_metrics import compute_all_metrics


def train_sft_epoch(
    policy_model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args=None
):
    """
    Supervised fine-tuning epoch - standard language modeling

    Args:
        policy_model: Policy model (language model)
        data_loader: Training data loader
        optimizer: Optimizer
        device: Device
        args: Training arguments

    Returns:
        avg_loss: Average training loss
    """

    policy_model.train()
    total_loss = 0.0
    optimizer.zero_grad()

    accum_iter = getattr(args, 'accum_iter', 1)
    precision = getattr(args, 'precision', torch.float32)
    device_type = getattr(args, 'device', 'cuda')

    use_amp = (device_type == 'cuda') and (precision != torch.float32)
    autocast_ctx = (
        torch.amp.autocast(device_type=device_type, dtype=precision)
        if use_amp else nullcontext()
    )

    for data_iter, batch in enumerate(data_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        with autocast_ctx:
            # Forward pass
            loss, logits = policy_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss = {loss_value}, stopping training")
            sys.exit(1)

        # Gradient accumulation
        loss = loss / accum_iter
        loss.backward()

        if (data_iter + 1) % accum_iter == 0:
            optimizer.step()
            optimizer.zero_grad()

        total_loss += loss_value

    avg_loss = total_loss / len(data_loader)
    return avg_loss


def train_oreo_epoch(
    policy_model: nn.Module,
    value_model: nn.Module,
    data_loader: torch.utils.data.DataLoader,
    policy_optimizer: torch.optim.Optimizer,
    value_optimizer: torch.optim.Optimizer,
    device: torch.device,
    args=None
):
    """
    OREO offline RL training epoch

    Trains both policy and value models using collected trajectories

    Args:
        policy_model: Policy model
        value_model: Value model
        data_loader: Training data loader (trajectories)
        policy_optimizer: Policy optimizer
        value_optimizer: Value optimizer
        device: Device
        args: Training arguments

    Returns:
        avg_policy_loss: Average policy loss
        avg_value_loss: Average value loss
        metrics: Dict of training metrics
    """

    policy_model.train()
    value_model.train()

    total_policy_loss = 0.0
    total_value_loss = 0.0
    total_advantage = 0.0
    total_q_value = 0.0
    total_value = 0.0

    policy_optimizer.zero_grad()
    value_optimizer.zero_grad()

    temperature = getattr(args, 'temperature', 0.1)
    gamma = getattr(args, 'gamma', 0.99)
    value_loss_coef = getattr(args, 'value_loss_coef', 0.5)

    for batch_idx, batch in enumerate(data_loader):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        rewards = batch['reward'].to(device)

        # For simplification, we treat the full sequence as state
        # and compute values and Q-values

        # Get value estimate for current state
        values = value_model(input_ids, attention_mask)  # [batch_size]

        # Get policy logits
        policy_logits = policy_model(input_ids, attention_mask)  # [batch_size, seq_len, vocab_size]

        # Compute log probabilities
        log_probs = F.log_softmax(policy_logits, dim=-1)  # [batch_size, seq_len, vocab_size]

        # Get log prob of ground truth tokens (simplified)
        # In practice, we'd need more sophisticated handling
        batch_size, seq_len, vocab_size = policy_logits.shape

        # Gather log probs for actual tokens
        labels_expanded = labels.unsqueeze(-1)  # [batch_size, seq_len, 1]
        token_log_probs = torch.gather(log_probs, dim=-1, index=labels_expanded.clamp(min=0))  # [batch_size, seq_len, 1]
        token_log_probs = token_log_probs.squeeze(-1)  # [batch_size, seq_len]

        # Mask out padding tokens
        mask = (labels != -100).float()
        token_log_probs = token_log_probs * mask

        # Average log prob over sequence
        action_log_prob = token_log_probs.sum(dim=1) / (mask.sum(dim=1) + 1e-8)  # [batch_size]

        # Compute Q-values: Q = reward (simplified - no next state for now)
        # In full implementation, would use: Q = r + γV(s')
        q_values = rewards  # [batch_size]

        # Compute advantages
        advantages = (q_values - values.detach())  # [batch_size]

        # Policy loss: negative advantage-weighted log probability
        policy_loss = -(action_log_prob * advantages).mean()

        # Value loss: TD error
        value_loss = F.mse_loss(values, q_values.detach())

        # Combined loss
        total_loss = policy_loss + value_loss_coef * value_loss

        # Backward
        total_loss.backward()

        # Update
        policy_optimizer.step()
        value_optimizer.step()
        policy_optimizer.zero_grad()
        value_optimizer.zero_grad()

        # Track metrics
        total_policy_loss += policy_loss.item()
        total_value_loss += value_loss.item()
        total_advantage += advantages.mean().item()
        total_q_value += q_values.mean().item()
        total_value += values.mean().item()

    # Compute averages
    n = len(data_loader)
    avg_policy_loss = total_policy_loss / n
    avg_value_loss = total_value_loss / n

    metrics = {
        'policy_loss': avg_policy_loss,
        'value_loss': avg_value_loss,
        'mean_advantage': total_advantage / n,
        'mean_q_value': total_q_value / n,
        'mean_value': total_value / n,
    }

    return avg_policy_loss, avg_value_loss, metrics


@torch.no_grad()
def evaluate_reasoning(
    policy_model: nn.Module,
    tokenizer,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device,
    args=None,
    max_new_tokens=512,
):
    """
    Evaluate reasoning on test set

    Generates trajectories and computes accuracy

    Args:
        policy_model: Policy model (for generation)
        tokenizer: Tokenizer
        test_loader: Test data loader
        device: Device
        args: Arguments
        max_new_tokens: Maximum tokens to generate

    Returns:
        metrics: Dict of evaluation metrics
    """

    policy_model.eval()

    all_predictions = []
    all_ground_truths = []
    all_trajectories = []

    temperature = getattr(args, 'temperature', 0.7) if args else 0.7
    top_p = getattr(args, 'top_p', 0.9) if args else 0.9
    top_k = getattr(args, 'top_k', 50) if args else 50

    for batch in tqdm(test_loader, desc="Evaluating"):
        problems = batch['problem']
        answers = batch['answer']

        # Generate solutions
        for problem, answer in zip(problems, answers):
            # Create prompt
            prompt = f"Problem: {problem}\n\nSolution: Let's solve this step by step.\n"

            # Tokenize
            inputs = tokenizer(prompt, return_tensors='pt')
            input_ids = inputs['input_ids'].to(device)
            attention_mask = inputs['attention_mask'].to(device)

            # Generate
            outputs = policy_model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                do_sample=True,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

            # Decode
            generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
            solution = generated_text[len(prompt):]

            all_trajectories.append(solution)
            all_ground_truths.append(answer)

    # Extract answers
    all_predictions, _ = extract_answer_from_batch(all_trajectories, all_ground_truths)

    # Compute metrics
    metrics = compute_all_metrics(
        predictions=all_predictions,
        ground_truths=all_ground_truths,
        trajectories=all_trajectories,
    )

    return metrics
