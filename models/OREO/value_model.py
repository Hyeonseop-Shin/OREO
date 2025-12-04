"""
OREO Value Model
Estimates value V(s) of states during multi-step reasoning
Can share transformer backbone with policy model
"""

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer
from .oreo_config import OREOConfig


class ValueHead(nn.Module):
    """Value head: maps hidden states to scalar value estimate"""

    def __init__(self, hidden_dim: int, value_head_hidden_dim: int = 256):
        super().__init__()
        self.value_mlp = nn.Sequential(
            nn.Linear(hidden_dim, value_head_hidden_dim),
            nn.ReLU(),
            nn.Linear(value_head_hidden_dim, 1)
        )

    def forward(self, hidden_states):
        """
        Args:
            hidden_states: [batch_size, seq_len, hidden_dim] or [batch_size, hidden_dim]

        Returns:
            value: [batch_size, 1] or [batch_size]
        """
        # If sequence, take last token representation
        if hidden_states.dim() == 3:
            hidden_states = hidden_states[:, -1, :]  # [batch_size, hidden_dim]

        value = self.value_mlp(hidden_states)  # [batch_size, 1]
        return value.squeeze(-1)  # [batch_size]


class ValueModel(nn.Module):
    """
    Value model for OREO - estimates value of reasoning states
    Can share backbone with policy model or use separate transformer
    """

    def __init__(self, config: OREOConfig, policy_model=None):
        super().__init__()
        self.config = config

        # Option 1: Share backbone with policy model (recommended)
        if config.share_backbone and policy_model is not None:
            self.backbone = policy_model.get_base_model().model  # Get transformer
            self.shared = True
        # Option 2: Separate backbone
        else:
            self.backbone = AutoModel.from_pretrained(
                config.base_model_name,
                torch_dtype=torch.float32,
            )
            self.shared = False

            # Enable gradient checkpointing if requested
            if config.use_gradient_checkpointing:
                self.backbone.gradient_checkpointing_enable()

        # Value head
        hidden_dim = config.hidden_dim or self.backbone.config.hidden_size
        self.value_head = ValueHead(hidden_dim, config.value_head_hidden_dim)

        # Tokenizer (same as policy)
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def forward(self, input_ids, attention_mask=None):
        """
        Forward pass through value model

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]

        Returns:
            values: Value estimates [batch_size]
        """
        # Get hidden states from backbone
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True
        )

        # Get last hidden state
        hidden_states = outputs.last_hidden_state  # [batch_size, seq_len, hidden_dim]

        # Compute value
        values = self.value_head(hidden_states)  # [batch_size]

        return values

    @classmethod
    def from_pretrained(cls, model_path, config: OREOConfig, policy_model=None):
        """Load value model from checkpoint"""
        value = cls(config, policy_model)
        state_dict = torch.load(model_path, map_location='cpu')
        value.load_state_dict(state_dict)
        return value
