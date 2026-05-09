"""
Configuration for InfantCryGate binary MLP classifier.
"""

from dataclasses import dataclass


@dataclass
class GateConfig:
    # Architecture
    emb_dim: int = 192
    hidden_dims: tuple = (64, 32)
    dropout: float = 0.2

    # Training
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 30
    batch_size: int = 256
    val_fraction: float = 0.1
    seed: int = 42
    device: str = "cuda"

    # Negative data generation
    num_noise_negatives: int = 5000
    noise_snr_range: tuple = (5, 30)      # dB range for noise amplitude scaling

    # Audio parameters (must match backbone)
    sample_rate: int = 16_000
    clip_samples: int = 48_000             # 3 seconds at 16 kHz
    n_fbank: int = 80
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160

    # Inference
    threshold: float = 0.5

    # Output
    checkpoint_dir: str = "checkpoints/gate"
