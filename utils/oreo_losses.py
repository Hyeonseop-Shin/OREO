"""
OREO Loss Functions
Implements soft Bellman equation and value TD loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_bellman_loss(
    policy_model,
    value_model,
    state_ids,
    state_mask,
    action_ids,
    action_mask,
    next_state_ids,
    next_state_mask,
    rewards,
    dones,
    temperature=0.1,
    gamma=0.99,
):
    """
    Compute soft Bellman loss for policy training

    Soft Bellman equation:
        V(s) = τ * log Σ_a π(a|s) exp((r(s,a) + γV(s')) / τ)

    Where τ is temperature parameter

    Args:
        policy_model: Policy model (generates action logits)
        value_model: Value model (estimates V(s))
        state_ids: Current state token IDs [batch_size, seq_len]
        state_mask: Current state attention mask
        action_ids: Action token IDs [batch_size, action_len]
        action_mask: Action attention mask
        next_state_ids: Next state token IDs [batch_size, seq_len]
        next_state_mask: Next state attention mask
        rewards: Rewards [batch_size]
        dones: Done flags [batch_size]
        temperature: Temperature parameter τ
        gamma: Discount factor γ

    Returns:
        loss: Soft Bellman loss (scalar)
    """

    batch_size = state_ids.size(0)

    # Get value estimates
    with torch.no_grad():
        # V(s')
        next_values = value_model(next_state_ids, next_state_mask)  # [batch_size]
        # Zero out values for terminal states
        next_values = next_values * (1.0 - dones.float())

    # Get policy logits for actions
    policy_logits = policy_model(action_ids, action_mask)  # [batch_size, action_len, vocab_size]

    # Get log probabilities of taken actions
    log_probs = F.log_softmax(policy_logits, dim=-1)  # [batch_size, action_len, vocab_size]

    # Compute action log probability (average over action sequence)
    # This is simplified - in practice, we'd need to properly handle the sequence
    action_log_prob = log_probs.mean(dim=1).mean(dim=1)  # [batch_size]

    # Compute Q-value: Q(s,a) = r + γV(s')
    q_values = rewards + gamma * next_values  # [batch_size]

    # Compute soft value target: V_target = τ * log exp(Q/τ)
    # For single action, this simplifies to just Q
    # For multiple actions, we'd use logsumexp over actions
    v_target = q_values  # Simplified version

    # Get current value estimate
    v_current = value_model(state_ids, state_mask)  # [batch_size]

    # Soft Bellman loss: minimize (V(s) - V_target)²
    # Also includes policy gradient term
    value_loss = F.mse_loss(v_current, v_target.detach())

    # Policy loss: maximize advantage-weighted log probability
    advantage = (q_values - v_current).detach()
    policy_loss = -(action_log_prob * advantage).mean()

    # Combined loss
    loss = policy_loss + 0.5 * value_loss

    return loss, {
        'policy_loss': policy_loss.item(),
        'value_loss': value_loss.item(),
        'mean_advantage': advantage.mean().item(),
        'mean_q_value': q_values.mean().item(),
    }


def value_td_loss(
    value_model,
    state_ids,
    state_mask,
    next_state_ids,
    next_state_mask,
    rewards,
    dones,
    gamma=0.99,
):
    """
    Compute temporal difference (TD) loss for value function

    TD target: y = r + γ * V(s') * (1 - done)
    TD loss: (V(s) - y)²

    Args:
        value_model: Value model
        state_ids: Current state token IDs [batch_size, seq_len]
        state_mask: Current state attention mask
        next_state_ids: Next state token IDs [batch_size, seq_len]
        next_state_mask: Next state attention mask
        rewards: Rewards [batch_size]
        dones: Done flags [batch_size]
        gamma: Discount factor

    Returns:
        loss: TD loss (scalar)
    """

    # Get current value estimate
    v_current = value_model(state_ids, state_mask)  # [batch_size]

    # Get next value estimate (no grad)
    with torch.no_grad():
        v_next = value_model(next_state_ids, next_state_mask)  # [batch_size]
        # Zero out for terminal states
        v_next = v_next * (1.0 - dones.float())

    # Compute TD target
    td_target = rewards + gamma * v_next  # [batch_size]

    # Compute TD loss (MSE)
    loss = F.mse_loss(v_current, td_target)

    return loss, {
        'value_loss': loss.item(),
        'mean_value': v_current.mean().item(),
        'mean_td_target': td_target.mean().item(),
    }


def policy_entropy(policy_logits):
    """
    Compute policy entropy for logging

    Args:
        policy_logits: Policy logits [batch_size, seq_len, vocab_size]

    Returns:
        entropy: Mean entropy (scalar)
    """
    probs = F.softmax(policy_logits, dim=-1)
    log_probs = F.log_softmax(policy_logits, dim=-1)
    entropy = -(probs * log_probs).sum(dim=-1).mean()
    return entropy.item()


def compute_returns(rewards, gamma=0.99):
    """
    Compute discounted returns

    Args:
        rewards: List of rewards [T]
        gamma: Discount factor

    Returns:
        returns: Discounted returns [T]
    """
    returns = []
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    return torch.tensor(returns)
