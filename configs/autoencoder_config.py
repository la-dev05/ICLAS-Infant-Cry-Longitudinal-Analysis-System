"""
Configuration for per-infant bottleneck autoencoder (anomaly detector).
"""

from dataclasses import dataclass


@dataclass
class AutoencoderConfig:
    # Architecture
    emb_dim: int = 192
    hidden_dim: int = 64
    bottleneck_dim: int = 32

    # Training
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 50
    batch_size: int = 32
    val_fraction: float = 0.15
    seed: int = 42
    device: str = "cuda"

    # Data gating
    min_samples: int = 10          # skip infants with fewer recordings than this

    # Anomaly threshold
    anomaly_percentile: float = 95.0   # percentile of training errors used as threshold

    # Output
    checkpoint_dir: str = "checkpoints/autoencoders"
