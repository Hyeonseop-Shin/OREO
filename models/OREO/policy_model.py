"""
OREO Policy Model
Wrapper around HuggingFace transformer for causal language modeling (reasoning generation)
"""

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer
from .oreo_config import OREOConfig


class PolicyModel(nn.Module):
    """
    Policy model for OREO - generates reasoning steps autoregressively
    Uses pretrained HuggingFace transformer as backbone
    """

    def __init__(self, config: OREOConfig):
        super().__init__()
        self.config = config

        # Load pretrained model
        self.model = AutoModelForCausalLM.from_pretrained(
            config.base_model_name,
            torch_dtype=torch.float32,  # Can change to float16/bfloat16 for memory
        )

        # Enable gradient checkpointing if requested (saves memory)
        if config.use_gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(config.base_model_name)

        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        # Update config with tokenizer info
        if config.pad_token_id is None:
            config.pad_token_id = self.tokenizer.pad_token_id
        if config.eos_token_id is None:
            config.eos_token_id = self.tokenizer.eos_token_id
        if config.bos_token_id is None:
            config.bos_token_id = getattr(self.tokenizer, 'bos_token_id', None)

    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        Forward pass through policy model

        Args:
            input_ids: Input token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Target token IDs for language modeling loss [batch_size, seq_len]

        Returns:
            If labels provided: (loss, logits)
            Otherwise: logits
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )

        if labels is not None:
            return outputs.loss, outputs.logits
        else:
            return outputs.logits

    def generate(self, input_ids, attention_mask=None, **generation_kwargs):
        """
        Generate text autoregressively

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            **generation_kwargs: Additional arguments for generation
                (max_length, temperature, top_p, top_k, num_beams, etc.)

        Returns:
            Generated token IDs
        """
        return self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            **generation_kwargs
        )

    def get_base_model(self):
        """Get the underlying HuggingFace model (for sharing with value model)"""
        return self.model

    @classmethod
    def from_pretrained(cls, model_path, config: OREOConfig):
        """Load policy model from checkpoint"""
        policy = cls(config)
        state_dict = torch.load(model_path, map_location='cpu')
        policy.load_state_dict(state_dict)
        return policy
