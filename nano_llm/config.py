"""Model and training hyperparameters."""
from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 65
    context_len: int = 128
    d_model: int = 128
    n_layers: int = 4
    n_heads: int = 4
    d_ff: int = 512


@dataclass
class TrainConfig:
    batch_size: int = 32
    context_len: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    warmup_iters: int = 100
    total_iters: int = 5000
    eval_interval: int = 250
    eval_iters: int = 50
    seed: int = 42
    data_dir: str = "data"
    checkpoint_dir: str = "checkpoints"
