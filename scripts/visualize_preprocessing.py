#!/usr/bin/env python3
"""
Visualize ICLAS preprocessing pipeline stages.

Generates five panels:
  1. Raw waveform
  2. Amplitude-normalized waveform  (÷ peak)
  3. STFT magnitude spectrogram     (dB)
  4. Mel spectrogram                (linear power)
  5. Log Mel spectrogram            (what ECAPA-TDNN receives)

Usage:
    python scripts/visualize_preprocessing.py
    python scripts/visualize_preprocessing.py --wav path/to/cry.wav
    python scripts/visualize_preprocessing.py --wav path/to/cry.wav --out figures/preprocessing.png
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import torch
import torchaudio

# ── Pipeline constants — must match audio.py ────────────────────────────────
SR          = 16_000
N_FFT       = 512
WIN_LENGTH  = 400        # 25 ms at 16 kHz
HOP_LENGTH  = 160        # 10 ms at 16 kHz
N_MELS      = 80
F_MIN       = 20
F_MAX       = SR // 2   # 8 000 Hz
CLIP_SAMPLES = SR * 3   # 3-second window → 300 frames


# ── Signal helpers ───────────────────────────────────────────────────────────

def synthetic_cry(sr: int = SR, duration: float = 3.0, seed: int = 42) -> torch.Tensor:
    """
    Synthesize a plausible cry-like signal:
    harmonic comb at F0 ≈ 400 Hz with vibrato, AM envelope, and band-limited noise.
    Amplitude intentionally > 1.0 so that normalization is visually apparent.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)

    vibrato = 1.0 + 0.03 * np.sin(2 * np.pi * 5.0 * t)           # ±3 % pitch flutter
    phase   = 2 * np.pi * 400.0 * np.cumsum(vibrato) / sr

    harmonics = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 12))

    ramp = int(0.08 * sr)
    env = np.ones_like(t)
    env[:ramp]  = np.linspace(0.0, 1.0, ramp)
    env[-ramp:] = np.linspace(1.0, 0.0, ramp)
    am = 0.5 + 0.5 * np.clip(np.sin(2 * np.pi * 2.2 * t), 0.0, 1.0)

    noise  = 0.05 * rng.standard_normal(len(t))
    signal = harmonics * env * am + noise

    signal *= 3.7   # push peak well above 1.0 so normalization is visible
    return torch.tensor(signal, dtype=torch.float32)


def load_wav(path: str) -> torch.Tensor:
    waveform, sr = torchaudio.load(path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != SR:
        waveform = torchaudio.transforms.Resample(sr, SR)(waveform)
    waveform = waveform.squeeze(0)
    n = len(waveform)
    if n >= CLIP_SAMPLES:
        start = (n - CLIP_SAMPLES) // 2
        waveform = waveform[start : start + CLIP_SAMPLES]
    else:
        pad = CLIP_SAMPLES - n
        waveform = torch.nn.functional.pad(waveform, (pad // 2, pad - pad // 2))
    return waveform


def normalize(wav: torch.Tensor) -> torch.Tensor:
    return wav / (wav.abs().max() + 1e-9)


# ── Feature extractors ───────────────────────────────────────────────────────

def stft_magnitude(wav: torch.Tensor) -> np.ndarray:
    mag = torch.stft(
        wav,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        win_length=WIN_LENGTH,
        window=torch.hann_window(WIN_LENGTH),
        return_complex=True,
    ).abs()                            # (n_freq, n_frames)
    return mag.numpy()


def mel_spectrogram(wav: torch.Tensor, log: bool) -> np.ndarray:
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=SR,
        n_fft=N_FFT,
        win_length=WIN_LENGTH,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        f_min=F_MIN,
        f_max=F_MAX,
    )
    mel = transform(wav.unsqueeze(0)).squeeze(0)   # (N_MELS, n_frames)
    if log:
        mel = torch.log(mel + 1e-9)
    return mel.numpy()


# ── Plotting ─────────────────────────────────────────────────────────────────

_BG         = '#0f0f0f'
_AX_BG      = '#1a1a1a'
_BLUE       = '#6fa8dc'
_ORANGE     = '#f4a261'
_CMAP_SPEC  = 'magma'
_CMAP_MEL   = 'viridis'


def _time_axes(n_samples: int, n_frames: int):
    t_wav   = np.linspace(0.0, n_samples / SR, n_samples)
    t_frame = np.arange(n_frames) * HOP_LENGTH / SR
    return t_wav, t_frame


def plot_preprocessing(raw: torch.Tensor, title: str, out_path: str) -> None:
    norm    = normalize(raw)
    stft    = stft_magnitude(norm)
    mel_lin = mel_spectrogram(norm, log=False)
    mel_log = mel_spectrogram(norm, log=True)

    n_samples = len(raw)
    n_frames  = mel_log.shape[1]
    t_wav, t_frame = _time_axes(n_samples, n_frames)

    freq_axis      = np.linspace(0.0, SR / 2 / 1000, stft.shape[0])   # kHz
    t_frame_stft   = np.arange(stft.shape[1]) * HOP_LENGTH / SR

    plt.style.use('dark_background')

    fig = plt.figure(figsize=(15, 12), facecolor=_BG)
    fig.suptitle(title, fontsize=13, fontweight='bold', y=0.99, color='white')

    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        hspace=0.55, wspace=0.32,
        left=0.07, right=0.97,
        top=0.95, bottom=0.05,
    )
    ax_raw    = fig.add_subplot(gs[0, 0])
    ax_norm   = fig.add_subplot(gs[0, 1])
    ax_stft   = fig.add_subplot(gs[1, :])
    ax_mel    = fig.add_subplot(gs[2, 0])
    ax_logmel = fig.add_subplot(gs[2, 1])

    for ax in (ax_raw, ax_norm, ax_stft, ax_mel, ax_logmel):
        ax.set_facecolor(_AX_BG)

    raw_np  = raw.numpy()
    norm_np = norm.numpy()

    # ── Panel 1: Raw waveform ──────────────────────────────────────────────
    ax_raw.plot(t_wav, raw_np, color=_BLUE, linewidth=0.55, alpha=0.85)
    ax_raw.axhline(0, color='k', linewidth=0.4)
    peak_raw = float(np.abs(raw_np).max())
    ax_raw.set_ylim(-peak_raw * 1.18, peak_raw * 1.18)
    ax_raw.axhline( peak_raw, color=_BLUE, linewidth=0.8, linestyle='--', alpha=0.5)
    ax_raw.axhline(-peak_raw, color=_BLUE, linewidth=0.8, linestyle='--', alpha=0.5)
    ax_raw.set_title('(1)  Raw waveform', fontweight='bold', fontsize=10)
    ax_raw.set_xlabel('Time (s)')
    ax_raw.set_ylabel('Amplitude')
    ax_raw.annotate(
        f'peak = {peak_raw:.3f}',
        xy=(0.97, 0.93), xycoords='axes fraction',
        ha='right', va='top', fontsize=8.5, color=_BLUE,
    )

    # ── Panel 2: Amplitude-normalized waveform ────────────────────────────
    ax_norm.plot(t_wav, norm_np, color=_ORANGE, linewidth=0.55, alpha=0.85)
    ax_norm.axhline(0, color='k', linewidth=0.4)
    ax_norm.set_ylim(-1.18, 1.18)
    ax_norm.axhline( 1.0, color=_ORANGE, linewidth=0.8, linestyle='--', alpha=0.55,
                     label='±1.0 boundary')
    ax_norm.axhline(-1.0, color=_ORANGE, linewidth=0.8, linestyle='--', alpha=0.55)
    ax_norm.set_title(
        '(2)  Amplitude normalization  (÷ peak)\nwaveform ∈ [−1, 1]',
        fontweight='bold', fontsize=10,
    )
    ax_norm.set_xlabel('Time (s)')
    ax_norm.set_ylabel('Amplitude')
    ax_norm.annotate(
        'peak = 1.000',
        xy=(0.97, 0.93), xycoords='axes fraction',
        ha='right', va='top', fontsize=8.5, color=_ORANGE,
    )

    # ── Panel 3: STFT magnitude (dB) ──────────────────────────────────────
    stft_db = 20.0 * np.log10(stft + 1e-9)
    vmin    = float(np.percentile(stft_db, 8))
    im_stft = ax_stft.imshow(
        stft_db,
        origin='lower', aspect='auto',
        extent=[t_frame_stft[0], t_frame_stft[-1], freq_axis[0], freq_axis[-1]],
        cmap=_CMAP_SPEC,
        vmin=vmin,
    )
    ax_stft.set_title(
        '(3)  STFT magnitude spectrogram  (dB)\n'
        '25 ms Hann window · 10 ms hop · n_fft = 512 · 257 frequency bins',
        fontweight='bold', fontsize=10,
    )
    ax_stft.set_xlabel('Time (s)')
    ax_stft.set_ylabel('Frequency (kHz)')
    cb = plt.colorbar(im_stft, ax=ax_stft, pad=0.01, fraction=0.025)
    cb.set_label('dB', fontsize=8)

    # ── Panel 4: Linear Mel spectrogram ───────────────────────────────────
    im_mel = ax_mel.imshow(
        mel_lin,
        origin='lower', aspect='auto',
        extent=[t_frame[0], t_frame[-1], 0, N_MELS],
        cmap=_CMAP_MEL,
    )
    ax_mel.set_title(
        '(4)  Mel spectrogram  (linear power)\n'
        '80 Mel bins · 20 Hz – 8 kHz',
        fontweight='bold', fontsize=10,
    )
    ax_mel.set_xlabel('Time (s)')
    ax_mel.set_ylabel('Mel bin')
    cb2 = plt.colorbar(im_mel, ax=ax_mel, pad=0.02, fraction=0.048)
    cb2.set_label('Power', fontsize=8)

    # ── Panel 5: Log Mel spectrogram ──────────────────────────────────────
    im_lm = ax_logmel.imshow(
        mel_log,
        origin='lower', aspect='auto',
        extent=[t_frame[0], t_frame[-1], 0, N_MELS],
        cmap=_CMAP_MEL,
    )
    n_frames_str = mel_log.shape[1]
    ax_logmel.set_title(
        f'(5)  Log Mel filterbank  — ECAPA-TDNN input\n'
        f'log(power + ε) · shape = {n_frames_str} × {N_MELS}',
        fontweight='bold', fontsize=10,
    )
    ax_logmel.set_xlabel('Time (s)')
    ax_logmel.set_ylabel('Mel bin')
    cb3 = plt.colorbar(im_lm, ax=ax_logmel, pad=0.02, fraction=0.048)
    cb3.set_label('log power', fontsize=8)

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f"Saved -> {out_path}")
    plt.close(fig)


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Visualize ICLAS preprocessing stages')
    parser.add_argument('--wav', type=str, default=None,
                        help='Input WAV file (omit to use synthetic cry signal)')
    parser.add_argument('--out', type=str, default='figures/preprocessing_pipeline.png',
                        help='Output image path (default: figures/preprocessing_pipeline.png)')
    args = parser.parse_args()

    if args.wav:
        wav_path = Path(args.wav)
        if not wav_path.exists():
            print(f'ERROR: file not found: {wav_path}', file=sys.stderr)
            sys.exit(1)
        print(f'Loading {wav_path} ...')
        waveform = load_wav(str(wav_path))
        title = f'ICLAS Preprocessing Pipeline — {wav_path.name}'
    else:
        print('No --wav provided -- using synthetic cry-like signal (F0 ~400 Hz)')
        waveform = synthetic_cry()
        title = 'ICLAS Preprocessing Pipeline -- synthetic cry signal  (F0 ~400 Hz, 3 s)'

    print(
        f'Waveform: {len(waveform):,} samples  '
        f'({len(waveform) / SR:.2f} s)  '
        f'peak = {waveform.abs().max():.4f}'
    )
    plot_preprocessing(waveform, title, args.out)


if __name__ == '__main__':
    main()
