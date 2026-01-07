"""Configuration classes for Mini-RL framework."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ModelConfig:
    """Configuration for the transformer model (~1M parameters)."""
    vocab_size: int = 260  # 256 ASCII + 4 special tokens
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512  # 4x d_model
    max_seq_len: int = 512
    dropout: float = 0.1

    def __post_init__(self):
        assert self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads"


@dataclass
class TrainingConfig:
    """Base training configuration."""
    lr: float = 1e-4
    batch_size: int = 8
    epochs: int = 10
    warmup_steps: int = 100
    gradient_clip: float = 1.0
    weight_decay: float = 0.01
    save_every: int = 1000
    log_every: int = 10
    device: str = "cpu"
    checkpoint_path: Optional[str] = None

    # Logging configuration
    log_dir: str = "logs"
    experiment_name: Optional[str] = None
    enable_logging: bool = True
    log_gradients: bool = False  # Log gradient histograms (slower)
    log_weights: bool = False  # Log weight histograms (slower)


@dataclass
class DPOConfig(TrainingConfig):
    """Configuration for DPO training."""
    beta: float = 0.1  # KL penalty coefficient
    reference_free: bool = False  # If True, skip reference model
    label_smoothing: float = 0.0


@dataclass
class GRPOConfig(TrainingConfig):
    """Configuration for GRPO training."""
    group_size: int = 4  # Number of responses per prompt
    clip_eps: float = 0.2  # PPO clipping epsilon
    kl_coef: float = 0.01  # KL divergence coefficient
    gamma: float = 1.0  # Discount factor
    normalize_advantages: bool = True

    # Generation settings for online GRPO
    temperature: float = 0.8
    top_p: float = 0.95
    max_new_tokens: int = 128


def get_default_model_config() -> ModelConfig:
    """Returns default model config for ~1M parameter model."""
    return ModelConfig()


def get_dpo_config(**kwargs) -> DPOConfig:
    """Returns DPO training config with optional overrides."""
    return DPOConfig(**kwargs)


def get_grpo_config(**kwargs) -> GRPOConfig:
    """Returns GRPO training config with optional overrides."""
    return GRPOConfig(**kwargs)
