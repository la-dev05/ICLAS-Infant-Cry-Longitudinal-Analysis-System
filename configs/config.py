"""
ICLAS Stage 1 — Configuration
All hyperparameters and paths in one place.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class DataConfig:
    """Dataset and preprocessing configuration (CryCeleb2023)."""
    # Root of the CryCeleb2023 dataset
    data_root: str = "CryCeleb2023(26k)/audio"

    # Splits
    train_split: str = "train"
    val_split: str = "dev"
    test_split: str = "test"

    # Audio parameters
    sample_rate: int = 16_000
    clip_duration_sec: float = 3.0  # seconds
    clip_samples: int = 48_000      # sample_rate * clip_duration_sec

    # Quality gating
    rms_silent_threshold: float = 0.003  # drop below this

    # Number of workers for data loading
    num_workers: int = 4


@dataclass
class OSFDataConfig:
    """Dataset configuration for OSF EnesBabyCries (Lockhart-Bouron et al.).

    Filename format (1A bouts):
        {InfantID}_{Sex}_{Session}_{ParentLabel}_{AgreedLabel}_{Date}_{Time}.wav
    Filename format (1B cries):
        {InfantID}_{Sex}_{Session}_{ParentLabel}_{AgreedLabel}_{Date}_{Time}_{Start}-{End}.wav

    Sessions: 1=15 days, 2=1.5 months, 3=2.5 months, 4=3.5 months
    """
    # Path to the flat WAV directory (1A bouts or 1B cries/00_pooled_separate)
    bouts_dir: str = "OSF Dataset/audio_EnesBabyCries1A_bouts"
    cries_dir: str = "OSF Dataset/audio_EnesBabyCries1B_cries/00_pooled_separate"

    # Which directory to use as primary data source.
    # "bouts" has 24 infants (complete); "cries" has 5 infants (partial extraction).
    primary: str = "bouts"

    # Reproducible infant-level train / val / test split seed
    split_seed: int = 42
    train_frac: float = 0.70
    val_frac: float = 0.15

    # Audio parameters (match CryCeleb backbone)
    sample_rate: int = 16_000
    clip_duration_sec: float = 3.0
    clip_samples: int = 48_000
    rms_silent_threshold: float = 0.003

    # Cry label filter for backbone training (None = use all)
    # Options: "hunger", "discomfort", "cry", "unknown"
    train_labels: Optional[str] = None

    num_workers: int = 4

    @property
    def active_dir(self) -> str:
        return self.bouts_dir if self.primary == "bouts" else self.cries_dir


@dataclass
class AugmentConfig:
    """Audio augmentation parameters."""
    # Additive noise
    noise_snr_range: tuple = (5, 20)       # dB
    noise_prob: float = 0.5

    # Time masking
    time_mask_max_len: int = 1600          # samples (~100ms at 16kHz)
    time_mask_prob: float = 0.3

    # Frequency masking (applied on fbank)
    freq_mask_max_bins: int = 10
    freq_mask_prob: float = 0.3

    # Pitch shift (semitones)
    pitch_shift_range: tuple = (-2, 2)
    pitch_shift_prob: float = 0.3

    # Gain perturbation
    gain_db_range: tuple = (-6, 6)
    gain_prob: float = 0.5


@dataclass
class FeatureConfig:
    """Acoustic feature extraction configuration."""
    n_fbank: int = 80                 # Mel-filterbank dimensions
    frame_length_ms: float = 25.0     # Frame length in ms
    frame_shift_ms: float = 10.0      # Frame shift in ms
    n_fft: int = 512
    # Derived
    win_length: int = 400             # sample_rate * frame_length_ms / 1000
    hop_length: int = 160             # sample_rate * frame_shift_ms / 1000


@dataclass
class ModelConfig:
    """ECAPA-TDNN architecture configuration."""
    input_dim: int = 80               # Must match n_fbank
    channels: int = 512               # C in ECAPA-TDNN
    emb_dim: int = 192                # Final embedding dimension
    # SE-Res2Block kernel sizes for the 3 blocks
    kernel_sizes: tuple = (5, 3, 3)
    dilations: tuple = (2, 3, 4)
    # Res2Net scale
    scale: int = 8
    # Attentive stat pooling attention dim
    attention_dim: int = 128


@dataclass
class GE2EConfig:
    """GE2E loss configuration."""
    # Number of speakers per batch
    speakers_per_batch: int = 32
    # Number of utterances per speaker
    utterances_per_speaker: int = 4
    # Initial values for learnable w and b
    init_w: float = 10.0
    init_b: float = -5.0


@dataclass
class TrainConfig:
    """Training loop configuration."""
    epochs: int = 60
    lr: float = 1e-3
    weight_decay: float = 2e-5
    # Cosine annealing
    lr_min: float = 1e-6
    warmup_epochs: int = 3

    # Gradient clipping
    grad_clip_norm: float = 5.0

    # Checkpoint
    checkpoint_dir: str = "checkpoints"
    save_every_n_epochs: int = 5

    # Mixed precision
    use_amp: bool = True

    # Reproducibility
    seed: int = 42

    # Device
    device: str = "cuda"


@dataclass
class EvalConfig:
    """Evaluation configuration."""
    # Number of trial pairs to generate for EER
    num_positive_pairs: int = 2000
    num_negative_pairs: int = 2000


@dataclass
class Config:
    """Master configuration."""
    data: DataConfig = field(default_factory=DataConfig)
    osf: OSFDataConfig = field(default_factory=OSFDataConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    ge2e: GE2EConfig = field(default_factory=GE2EConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
