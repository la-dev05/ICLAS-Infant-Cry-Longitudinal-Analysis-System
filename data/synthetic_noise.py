"""
Programmatic noise generation for gate classifier negative examples.

Produces four noise types: white, pink (1/f), brown (1/f²), and impulse.
All outputs are unit-std waveforms that can be scaled to a target amplitude.
"""

import random
import torch
import numpy as np


def white_noise(n: int) -> torch.Tensor:
    """IID Gaussian noise."""
    return torch.randn(n)


def pink_noise(n: int) -> torch.Tensor:
    """Pink (1/f) noise via frequency-domain shaping of white noise."""
    white = torch.randn(n)
    f = torch.fft.rfft(white)
    k = torch.arange(1, f.shape[0] + 1, dtype=torch.float32)
    f_scaled = f * (1.0 / torch.sqrt(k))   # complex × real is valid in PyTorch
    pink = torch.fft.irfft(f_scaled, n=n)
    return pink / (pink.std() + 1e-8)


def brown_noise(n: int) -> torch.Tensor:
    """Brown / red (1/f²) noise via frequency-domain shaping."""
    white = torch.randn(n)
    f = torch.fft.rfft(white)
    k = torch.arange(1, f.shape[0] + 1, dtype=torch.float32)
    f_scaled = f * (1.0 / k)
    brown = torch.fft.irfft(f_scaled, n=n)
    return brown / (brown.std() + 1e-8)


def impulse_noise(n: int, num_impulses: int = 30) -> torch.Tensor:
    """Sparse random impulse noise (clicks/pops)."""
    noise = torch.zeros(n)
    positions = torch.randint(0, n, (num_impulses,))
    amplitudes = (torch.rand(num_impulses) * 2.0 - 1.0) * 3.0
    noise.scatter_add_(0, positions, amplitudes)
    return noise


_NOISE_FNS = [white_noise, pink_noise, brown_noise, impulse_noise]


def generate_noise_waveforms(
    n_samples: int,
    clip_samples: int,
    snr_db_range: tuple = (5, 30),
) -> torch.Tensor:
    """
    Generate a batch of varied noise waveforms.

    Each waveform is randomly chosen from {white, pink, brown, impulse} noise,
    then scaled to a random amplitude drawn from snr_db_range.

    Args:
        n_samples:    number of noise waveforms to generate
        clip_samples: length of each waveform in samples
        snr_db_range: (low, high) dB range for amplitude scaling relative to 0 dBFS

    Returns:
        waveforms: (n_samples, clip_samples) float32 tensor
    """
    low_db, high_db = snr_db_range
    waveforms = []
    for _ in range(n_samples):
        fn = random.choice(_NOISE_FNS)
        noise = fn(clip_samples)
        # Scale to a random amplitude within the dB range
        amplitude_db = random.uniform(-high_db, -low_db)   # negative = quieter than 0 dBFS
        amplitude = 10 ** (amplitude_db / 20.0)
        noise = noise / (noise.abs().max() + 1e-8) * amplitude
        waveforms.append(noise)
    return torch.stack(waveforms)
