"""
OREO Model Configuration
Handles configuration for policy and value models
"""

from dataclasses import dataclass, field, asdict
from typing import Optional
from transformers import AutoConfig


@dataclass
class OREOConfig:
    """Configuration for OREO Policy and Value Models"""

    # Base model configuration
    base_model_name: str = "Qwen/Qwen2.5-Math-1.5B"
    max_seq_length: int = 512
    vocab_size: Optional[int] = None
    hidden_dim: Optional[int] = None
    num_layers: Optional[int] = None
    num_heads: Optional[int] = None

    # OREO-specific settings
    share_backbone: bool = True  # Policy and value share transformer backbone
    use_gradient_checkpointing: bool = True  # Reduce memory usage
    value_head_hidden_dim: int = 256  # Hidden dim for value MLP head

    # Inference settings
    pad_token_id: Optional[int] = None
    eos_token_id: Optional[int] = None
    bos_token_id: Optional[int] = None

    @classmethod
    def from_pretrained(cls, model_name_or_path: str):
        """Load config from pretrained HuggingFace model"""
        hf_config = AutoConfig.from_pretrained(model_name_or_path)

        return cls(
            base_model_name=model_name_or_path,
            vocab_size=getattr(hf_config, 'vocab_size', None),
            hidden_dim=getattr(hf_config, 'hidden_size', None),
            num_layers=getattr(hf_config, 'num_hidden_layers', None),
            num_heads=getattr(hf_config, 'num_attention_heads', None),
            pad_token_id=getattr(hf_config, 'pad_token_id', None),
            eos_token_id=getattr(hf_config, 'eos_token_id', None),
            bos_token_id=getattr(hf_config, 'bos_token_id', None),
        )

    def to_dict(self):
        """Convert config to dictionary"""
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict):
        """Create config from dictionary"""
        return cls(**config_dict)
