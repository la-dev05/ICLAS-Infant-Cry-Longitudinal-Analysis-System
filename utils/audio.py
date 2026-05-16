"""
Audio I/O and feature extraction utilities.
"""

import torch
import torchaudio
import soundfile as sf
import numpy as np
from typing import Optional


def load_audio(path: str, target_sr: int = 16_000) -> torch.Tensor:
    """Load audio file and resample if needed. Returns (samples,) tensor."""
    data, sr = sf.read(path, dtype="float32")  # numpy array
    # Convert to torch
    waveform = torch.from_numpy(data)
    # If stereo (samples, channels) -> mono
    if waveform.ndim == 2:
        waveform = waveform.mean(dim=1)
    # Resample if necessary
    if sr != target_sr:
        resampler = torchaudio.transforms.Resample(sr, target_sr)
        waveform = resampler(waveform.unsqueeze(0)).squeeze(0)
    return waveform  # (samples,)


def center_crop_or_pad(waveform: torch.Tensor, target_length: int) -> torch.Tensor:
    """
    Pad short waveforms with zeros, truncate long ones from both ends (center crop).
    """
    length = waveform.shape[0]
    if length >= target_length:
        # Center crop: trim equally from both sides
        start = (length - target_length) // 2
        return waveform[start : start + target_length]
    else:
        # Pad with zeros symmetrically
        pad_total = target_length - length
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return torch.nn.functional.pad(waveform, (pad_left, pad_right), value=0.0)


def compute_rms(waveform: torch.Tensor) -> float:
    """Compute RMS energy of a waveform."""
    return float(torch.sqrt(torch.mean(waveform ** 2)))


def extract_fbank(
    waveform: torch.Tensor,
    sample_rate: int = 16_000,
    n_mels: int = 80,
    n_fft: int = 512,
    win_length: int = 400,
    hop_length: int = 160,
) -> torch.Tensor:
    """
    Extract log Mel-filterbank features.
    Input:  waveform (samples,)
    Output: fbank (n_frames, n_mels)
    """
    # Compute mel spectrogram
    mel_spec = torchaudio.transforms.MelSpectrogram(
        sample_rate=sample_rate,
        n_fft=n_fft,
        win_length=win_length,
        hop_length=hop_length,
        n_mels=n_mels,
        f_min=20,
        f_max=sample_rate // 2,
    )(waveform.unsqueeze(0))  # (1, n_mels, n_frames)

    # Log compression
    log_mel = torch.log(mel_spec + 1e-9)

    # (n_mels, n_frames) -> (n_frames, n_mels)
    return log_mel.squeeze(0).transpose(0, 1)