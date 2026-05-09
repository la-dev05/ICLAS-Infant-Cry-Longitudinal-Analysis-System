"""
Audio augmentation for contrastive learning.
Applied at the waveform level (before feature extraction) and at the
feature level (after fbank computation).
"""

import torch
import random
import math


class WaveformAugmentor:
    """Augmentations applied to raw waveforms."""

    def __init__(self, config):
        self.cfg = config

    def __call__(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply random augmentations to a waveform tensor (samples,)."""
        if random.random() < self.cfg.noise_prob:
            waveform = self._add_noise(waveform)
        if random.random() < self.cfg.gain_prob:
            waveform = self._random_gain(waveform)
        if random.random() < self.cfg.time_mask_prob:
            waveform = self._time_mask(waveform)
        return waveform

    def _add_noise(self, waveform: torch.Tensor) -> torch.Tensor:
        """Add Gaussian noise at a random SNR."""
        snr_low, snr_high = self.cfg.noise_snr_range
        snr_db = random.uniform(snr_low, snr_high)
        signal_power = torch.mean(waveform ** 2)
        noise_power = signal_power / (10 ** (snr_db / 10))
        noise = torch.randn_like(waveform) * torch.sqrt(noise_power)
        return waveform + noise

    def _random_gain(self, waveform: torch.Tensor) -> torch.Tensor:
        """Apply random gain in dB."""
        low, high = self.cfg.gain_db_range
        gain_db = random.uniform(low, high)
        gain = 10 ** (gain_db / 20)
        return waveform * gain

    def _time_mask(self, waveform: torch.Tensor) -> torch.Tensor:
        """Zero out a random contiguous segment."""
        length = waveform.shape[0]
        mask_len = random.randint(1, min(self.cfg.time_mask_max_len, length // 4))
        start = random.randint(0, length - mask_len)
        waveform = waveform.clone()
        waveform[start : start + mask_len] = 0.0
        return waveform


class FbankAugmentor:
    """Augmentations applied to log Mel-filterbank features."""

    def __init__(self, config):
        self.cfg = config

    def __call__(self, fbank: torch.Tensor) -> torch.Tensor:
        """Apply random augmentations to fbank (n_frames, n_mels)."""
        if random.random() < self.cfg.freq_mask_prob:
            fbank = self._freq_mask(fbank)
        return fbank

    def _freq_mask(self, fbank: torch.Tensor) -> torch.Tensor:
        """Mask a random band of frequency bins (SpecAugment style)."""
        n_frames, n_mels = fbank.shape
        mask_width = random.randint(1, self.cfg.freq_mask_max_bins)
        start = random.randint(0, n_mels - mask_width)
        fbank = fbank.clone()
        fbank[:, start : start + mask_width] = 0.0
        return fbank
