"""
╔══════════════════════════════════════════════════════════════════════════════╗
║         CryCeleb Dataset — Infant Cry Exploratory Data Analysis             ║
║                                                                              ║
║  Dataset path : ./CryCeleb dataset (26k)/audio/dev/<id>/<B|D>/<file>.wav   ║
║  Outputs      : ./eda_outputs/                                               ║
║                                                                              ║
║  Figures produced:                                                           ║
║    fig1_audio_analysis.png      — waveform, PSD, spectrogram (sample)       ║
║    fig2_missing_detection.png   — silent/low-energy quality filter           ║
║    fig3_distributions.png       — per-feature KDE + histogram                ║
║    fig4_correlation_matrix.png  — Pearson correlation heatmap                ║
║    fig5_band_energy.png         — sub-band energy by quality class           ║
║    fig6_speaker_overview.png    — per-speaker & B/D condition breakdown      ║
║                                                                              ║
║  CSVs produced:                                                              ║
║    eda_all_samples.csv          — full feature matrix (all recordings)       ║
║    eda_valid_samples.csv        — filtered (VALID only, ML-ready)            ║
║    eda_silent_files.csv         — flagged silent / missing recordings        ║
╚══════════════════════════════════════════════════════════════════════════════╝

Dependencies (all stdlib + scientific Python — no librosa needed):
    pip install numpy scipy matplotlib seaborn pandas tqdm
"""

# ── Standard library ──────────────────────────────────────────────────────────
import wave
import warnings
import sys
import os
import logging
import traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed

# ── Third-party ───────────────────────────────────────────────────────────────
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                          # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.ticker import MaxNLocator
from scipy.signal import welch, spectrogram as sp_spectrogram
from scipy.stats import skew, kurtosis, gaussian_kde
import seaborn as sns

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False
    print("[warn] tqdm not installed — progress bar disabled. "
          "Install with: pip install tqdm")

warnings.filterwarnings('ignore')
logging.basicConfig(level=logging.WARNING)

# ══════════════════════════════════════════════════════════════════════════════
# CONFIG  — edit these if needed
# ══════════════════════════════════════════════════════════════════════════════
DATASET_ROOT   = Path("./CryCeleb dataset (26k)/audio/dev")
OUTPUT_DIR     = Path("./eda_outputs")
MAX_WORKERS    = max(1, (os.cpu_count() or 4) - 1)  # leave 1 core free
SAMPLE_RATE    = 16000   # CryCeleb is 16 kHz
MAX_FILES      = None    # set to e.g. 500 to do a quick test run; None = all

# Quality thresholds (RMS-based)
SILENCE_THRESHOLD_RMS    = 0.003   # below → SILENT  (missing / dead recording)
LOW_ENERGY_THRESHOLD_RMS = 0.010   # below → LOW_ENERGY (suspect)

# ══════════════════════════════════════════════════════════════════════════════
# AESTHETICS
# ══════════════════════════════════════════════════════════════════════════════
DARK    = "#0D1117"
PANEL   = "#161B22"
BORDER  = "#21262D"
ACCENT1 = "#58A6FF"   # blue
ACCENT2 = "#F78166"   # coral
ACCENT3 = "#3FB950"   # green
ACCENT4 = "#D2A8FF"   # violet
ACCENT5 = "#FFA657"   # amber
TEXT    = "#E6EDF3"
SUBTEXT = "#8B949E"

plt.rcParams.update({
    'figure.facecolor':  DARK,
    'axes.facecolor':    PANEL,
    'axes.edgecolor':    BORDER,
    'axes.labelcolor':   TEXT,
    'axes.titlecolor':   TEXT,
    'xtick.color':       SUBTEXT,
    'ytick.color':       SUBTEXT,
    'text.color':        TEXT,
    'grid.color':        BORDER,
    'grid.linewidth':    0.6,
    'font.family':       'monospace',
    'axes.spines.top':   False,
    'axes.spines.right': False,
})


# ══════════════════════════════════════════════════════════════════════════════
# 1. WAV LOADER
# ══════════════════════════════════════════════════════════════════════════════
def load_wav(path: Path):
    """
    Load a 16-bit PCM WAV file.  Handles mono and stereo (downmixes to mono).
    Returns (samples: np.ndarray float32 [-1,1], sample_rate: int).
    Raises on corrupt / unreadable files.
    """
    with wave.open(str(path), 'rb') as wf:
        sr       = wf.getframerate()
        n_ch     = wf.getnchannels()
        sampw    = wf.getsampwidth()
        nframes  = wf.getnframes()
        raw      = wf.readframes(nframes)

    if sampw == 2:
        dtype = np.int16
        scale = 32768.0
    elif sampw == 4:
        dtype = np.int32
        scale = 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sampw}")

    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32) / scale

    if n_ch > 1:                        # downmix stereo → mono
        samples = samples.reshape(-1, n_ch).mean(axis=1)

    return samples, sr


# ══════════════════════════════════════════════════════════════════════════════
# 2. FEATURE EXTRACTION  (pure scipy / numpy — no librosa)
# ══════════════════════════════════════════════════════════════════════════════
def extract_features(y: np.ndarray, sr: int) -> dict:
    """
    Extract a 29-dimensional feature vector per recording covering:
      • Temporal   : duration, RMS, dynamic range, ZCR, onset rate
      • Pitch      : fundamental frequency via autocorrelation peak
      • Spectral   : centroid, bandwidth, rolloff, flatness
      • Sub-band   : relative energy in 5 frequency bands
      • Shape      : skewness, kurtosis of amplitude distribution
      • Filterbank : 12-band log mel-filterbank energies
    """
    N   = len(y)
    dur = N / sr

    # ── Guard: too-short clips (< 50 ms) ──
    if N < sr * 0.05:
        return _empty_features()

    rms = float(np.sqrt(np.mean(y ** 2)))

    # ── Pitch: autocorrelation peak ──
    corr    = np.correlate(y, y, mode='full')[N - 1:]
    corr   /= (corr[0] + 1e-9)
    min_lag = max(1, int(sr / 800))       # 800 Hz upper bound
    max_lag = min(len(corr) - 1, int(sr / 60))  # 60 Hz lower bound
    if max_lag > min_lag:
        peak_idx = int(np.argmax(corr[min_lag:max_lag])) + min_lag
        pitch_hz = float(sr / peak_idx) if corr[peak_idx] > 0.15 else 0.0
    else:
        pitch_hz = 0.0

    # ── Spectral features via Welch PSD ──
    nperseg     = min(512, N // 4) if N >= 4 else N
    freqs_w, psd = welch(y, fs=sr, nperseg=nperseg)
    total_power  = psd.sum() + 1e-12

    cent     = float(np.sum(freqs_w * psd) / total_power)
    bw_sq    = float(np.sum(((freqs_w - cent) ** 2) * psd) / total_power)
    bw       = float(np.sqrt(max(bw_sq, 0.0)))
    cum_psd  = np.cumsum(psd) / total_power
    rolloff  = float(freqs_w[np.searchsorted(cum_psd, 0.85)])
    flatness = float(np.exp(np.mean(np.log(psd + 1e-12))) / (np.mean(psd) + 1e-12))

    def band_energy(lo, hi):
        m = (freqs_w >= lo) & (freqs_w < hi)
        return float(psd[m].sum() / total_power)

    e_sub   = band_energy(0,    250)
    e_fund  = band_energy(250,  600)
    e_harm1 = band_energy(600,  2000)
    e_harm2 = band_energy(2000, 4000)
    e_high  = band_energy(4000, 8000)

    # ── Log mel-filterbank (12 bands) ──
    n_filt   = 12
    low_hz   = 80
    high_hz  = min(8000, sr // 2)
    low_mel  = 2595 * np.log10(1 + low_hz  / 700)
    high_mel = 2595 * np.log10(1 + high_hz / 700)
    mel_pts  = np.linspace(low_mel, high_mel, n_filt + 2)
    hz_pts   = 700 * (10 ** (mel_pts / 2595) - 1)
    fbank    = np.zeros(n_filt)
    for i in range(n_filt):
        m = (freqs_w >= hz_pts[i]) & (freqs_w < hz_pts[i + 2])
        fbank[i] = psd[m].sum() / total_power
    log_fbank = np.log(fbank + 1e-12)

    # ── Temporal frame-level features ──
    hop       = 256
    n_frames  = (N - hop) // hop
    if n_frames > 0:
        frames    = np.lib.stride_tricks.as_strided(
            y, shape=(n_frames, hop),
            strides=(y.strides[0] * hop, y.strides[0])
        )
        signs     = np.sign(frames)
        zcr_arr   = np.mean(np.abs(np.diff(signs, axis=1)) / 2, axis=1)
        zcr_mean  = float(zcr_arr.mean())
        zcr_std   = float(zcr_arr.std())
        frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
        dyn_range = float(frame_rms.max() / (frame_rms.min() + 1e-9))
        thr       = frame_rms.mean() + frame_rms.std()
        onset_rate = float(np.sum(np.diff(frame_rms) > thr) / dur)
    else:
        zcr_mean = zcr_std = dyn_range = onset_rate = 0.0

    return {
        'duration_s':          dur,
        'rms':                 rms,
        'pitch_hz':            pitch_hz,
        'spectral_centroid':   cent,
        'spectral_bandwidth':  bw,
        'spectral_rolloff':    rolloff,
        'spectral_flatness':   flatness,
        'energy_sub250':       e_sub,
        'energy_250_600':      e_fund,
        'energy_600_2k':       e_harm1,
        'energy_2k_4k':        e_harm2,
        'energy_4k_8k':        e_high,
        'zcr_mean':            zcr_mean,
        'zcr_std':             zcr_std,
        'dynamic_range':       dyn_range,
        'onset_rate':          onset_rate,
        'skewness':            float(skew(y)),
        'kurtosis':            float(kurtosis(y)),
        **{f'logfbank_{i}': float(log_fbank[i]) for i in range(n_filt)},
    }


def _empty_features() -> dict:
    """Zero-filled feature dict for clips that are too short to process."""
    base = {k: 0.0 for k in [
        'duration_s','rms','pitch_hz','spectral_centroid','spectral_bandwidth',
        'spectral_rolloff','spectral_flatness','energy_sub250','energy_250_600',
        'energy_600_2k','energy_2k_4k','energy_4k_8k','zcr_mean','zcr_std',
        'dynamic_range','onset_rate','skewness','kurtosis',
    ]}
    base.update({f'logfbank_{i}': 0.0 for i in range(12)})
    return base


# ══════════════════════════════════════════════════════════════════════════════
# 3. PER-FILE WORKER  (called inside ProcessPoolExecutor)
# ══════════════════════════════════════════════════════════════════════════════
def _process_file(wav_path: Path):
    """
    Load one WAV, extract features, return a flat dict.
    Safe — catches all exceptions and returns an error row instead of crashing.

    Path structure expected:
        .../dev/<speaker_id>/<condition>/<filename>.wav
    where <condition> is 'B' (baseline) or 'D' (distress/crying).
    """
    try:
        parts      = wav_path.parts
        # Walk backwards from filename to extract speaker and condition
        filename   = wav_path.stem
        condition  = wav_path.parent.name          # 'B' or 'D'
        speaker_id = wav_path.parent.parent.name   # numeric folder

        y, sr = load_wav(wav_path)
        feats = extract_features(y, sr)
        feats.update({
            'filename':   wav_path.name,
            'speaker_id': speaker_id,
            'condition':  condition,      # B = baseline, D = distress
            'filepath':   str(wav_path),
            'error':      '',
        })
        return feats

    except Exception as exc:
        empty = _empty_features()
        empty.update({
            'filename':   wav_path.name,
            'speaker_id': wav_path.parent.parent.name if len(wav_path.parts) >= 3 else 'unknown',
            'condition':  wav_path.parent.name if len(wav_path.parts) >= 2 else 'unknown',
            'filepath':   str(wav_path),
            'error':      str(exc),
        })
        return empty


# ══════════════════════════════════════════════════════════════════════════════
# 4. DATASET BUILDER  — parallel file scan + feature extraction
# ══════════════════════════════════════════════════════════════════════════════
def build_dataset(root: Path, max_files=None, n_workers=MAX_WORKERS) -> pd.DataFrame:
    """
    Recursively find all .wav files under root, extract features in parallel.
    Returns a DataFrame with one row per recording.
    """
    print(f"\n📂  Scanning: {root}")
    all_wavs = sorted(root.rglob("*.wav"))

    if not all_wavs:
        sys.exit(
            f"\n❌  No .wav files found under:\n    {root}\n\n"
            "    Check that DATASET_ROOT at the top of this script\n"
            "    points to the correct folder.\n"
        )

    if max_files:
        all_wavs = all_wavs[:max_files]

    total = len(all_wavs)
    print(f"    Found {total:,} WAV files — extracting features "
          f"on {n_workers} workers …\n")

    rows    = []
    errors  = 0

    if HAS_TQDM:
        pbar = tqdm(total=total, unit='file', ncols=80,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} '
                               '[{elapsed}<{remaining}, {rate_fmt}]')

    with ProcessPoolExecutor(max_workers=n_workers) as exe:
        futures = {exe.submit(_process_file, p): p for p in all_wavs}
        for fut in as_completed(futures):
            row = fut.result()
            rows.append(row)
            if row['error']:
                errors += 1
            if HAS_TQDM:
                pbar.update(1)

    if HAS_TQDM:
        pbar.close()

    df = pd.DataFrame(rows)
    print(f"\n    ✓ Processed {total:,} files  |  {errors} errors  "
          f"|  {total - errors:,} successful")
    return df


# ══════════════════════════════════════════════════════════════════════════════
# 5. QUALITY CLASSIFICATION  (silent / low-energy / valid)
# ══════════════════════════════════════════════════════════════════════════════
def classify_quality(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    conditions = [
        df['error'] != '',                                      # load error
        df['rms'] < SILENCE_THRESHOLD_RMS,                     # silent
        df['rms'] < LOW_ENERGY_THRESHOLD_RMS,                  # low energy
    ]
    choices = ['ERROR', 'SILENT', 'LOW_ENERGY']
    df['quality'] = np.select(conditions, choices, default='VALID')
    return df


# ══════════════════════════════════════════════════════════════════════════════
# PLOTTING HELPERS
# ══════════════════════════════════════════════════════════════════════════════
NUMERIC_COLS = [
    'rms', 'pitch_hz', 'spectral_centroid', 'spectral_bandwidth',
    'spectral_rolloff', 'spectral_flatness',
    'energy_sub250', 'energy_250_600', 'energy_600_2k',
    'energy_2k_4k', 'energy_4k_8k',
    'zcr_mean', 'zcr_std', 'dynamic_range', 'onset_rate',
    'skewness', 'kurtosis',
]

COLOR_MAP    = {'VALID': ACCENT3, 'LOW_ENERGY': ACCENT5,
                'SILENT': ACCENT2, 'ERROR': '#FF0000'}
QUAL_ORDER   = ['VALID', 'LOW_ENERGY', 'SILENT', 'ERROR']
BAND_COLS    = ['energy_sub250','energy_250_600','energy_600_2k',
                'energy_2k_4k','energy_4k_8k']
BAND_LABELS  = ['<250 Hz', '250–600 Hz\n(Fund.)', '600–2 kHz\n(Harm.)',
                '2–4 kHz', '4–8 kHz']
BAND_COLORS  = [ACCENT5, ACCENT2, ACCENT4, ACCENT1, ACCENT3]


def _save(fig, name: str):
    path = OUTPUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor=DARK)
    plt.close(fig)
    print(f"  💾  {path}")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Waveform / PSD / Spectrogram of one real sample
# ══════════════════════════════════════════════════════════════════════════════
def plot_audio_analysis(wav_path: Path):
    y, sr = load_wav(wav_path)
    t     = np.linspace(0, len(y) / sr, len(y))

    fig, axes = plt.subplots(3, 1, figsize=(14, 9), facecolor=DARK)
    fig.suptitle(f'SAMPLE AUDIO ANALYSIS  ·  {wav_path.name}',
                 fontsize=13, fontweight='bold', color=TEXT, y=0.98)

    # ── Waveform ──
    ax = axes[0]
    ax.plot(t, y, color=ACCENT1, linewidth=0.6, alpha=0.9)
    ax.fill_between(t, y, alpha=0.12, color=ACCENT1)
    ax.axhline(0, color=BORDER, linewidth=0.5)
    # Rolling RMS overlay
    hop = 160
    rms_f = [np.sqrt(np.mean(y[i:i+hop]**2))
             for i in range(0, len(y) - hop, hop)]
    t_rms = np.linspace(0, len(y)/sr, len(rms_f))
    ax2   = ax.twinx()
    ax2.plot(t_rms, rms_f, color=ACCENT2, linewidth=1.2,
             linestyle='--', alpha=0.85)
    ax2.set_ylabel('RMS', color=ACCENT2, fontsize=8)
    ax2.tick_params(colors=ACCENT2)
    ax2.spines['right'].set_color(ACCENT2)
    ax2.spines['top'].set_visible(False)
    ax.set_ylabel('Amplitude', fontsize=9)
    ax.set_title('Waveform  (dashed = rolling RMS)', fontsize=9,
                 color=SUBTEXT, pad=3)
    ax.set_xlim(0, t[-1])
    ax.grid(True, axis='y', alpha=0.25)

    # ── Welch PSD ──
    ax = axes[1]
    freqs_p, psd = welch(y, fs=sr, nperseg=min(512, len(y)//4))
    ax.semilogy(freqs_p, psd, color=ACCENT3, linewidth=1.0)
    ax.fill_between(freqs_p, psd, alpha=0.14, color=ACCENT3)
    for lo, hi, lbl, col in [
        (250,  600,  'Fundamental\n250–600 Hz', ACCENT2),
        (600,  2000, 'Harmonics\n600–2 kHz',    ACCENT4),
        (2000, 4000, 'Upper\n2–4 kHz',           ACCENT5),
    ]:
        ax.axvspan(lo, hi, alpha=0.09, color=col)
        ax.text((lo+hi)/2, psd.max()*0.3, lbl, ha='center',
                fontsize=6.5, color=col, alpha=0.9)
    ax.set_xlabel('Frequency (Hz)', fontsize=9)
    ax.set_ylabel('PSD', fontsize=9)
    ax.set_title('Welch Power Spectral Density', fontsize=9,
                 color=SUBTEXT, pad=3)
    ax.set_xlim(0, 8000)
    ax.grid(True, alpha=0.25)

    # ── Spectrogram ──
    ax = axes[2]
    f_sg, t_sg, Sxx = sp_spectrogram(y, fs=sr, nperseg=256, noverlap=200)
    Sxx_db = 10 * np.log10(Sxx + 1e-10)
    cmap   = mcolors.LinearSegmentedColormap.from_list(
        'cry', [DARK, '#1A3A5C', ACCENT1, ACCENT4, ACCENT2, '#FFFFFF'])
    im = ax.pcolormesh(t_sg, f_sg, Sxx_db, cmap=cmap,
                       shading='gouraud',
                       vmin=Sxx_db.max()-60, vmax=Sxx_db.max())
    ax.set_ylim(0, 8000)
    ax.set_xlabel('Time (s)', fontsize=9)
    ax.set_ylabel('Frequency (Hz)', fontsize=9)
    ax.set_title('Spectrogram', fontsize=9, color=SUBTEXT, pad=3)
    cbar = plt.colorbar(im, ax=ax, pad=0.01)
    cbar.set_label('dB', fontsize=8, color=SUBTEXT)
    cbar.ax.yaxis.set_tick_params(color=SUBTEXT)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, 'fig1_audio_analysis.png')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Missing / silent detection
# ══════════════════════════════════════════════════════════════════════════════
def plot_missing_detection(df: pd.DataFrame):
    present_quals = [q for q in QUAL_ORDER if q in df['quality'].values]
    c_map = {q: COLOR_MAP[q] for q in present_quals}

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), facecolor=DARK)
    fig.suptitle('MISSING / SILENT RECORDING DETECTION',
                 fontsize=13, fontweight='bold', color=TEXT, y=1.01)

    # ── Scatter: RMS vs Spectral Centroid ──
    ax = axes[0]
    for q in present_quals:
        sub = df[df['quality'] == q]
        ax.scatter(sub['rms'], sub['spectral_centroid'],
                   color=c_map[q], label=q, s=12, alpha=0.55,
                   edgecolors='none', zorder=3, rasterized=True)
    ax.axvline(SILENCE_THRESHOLD_RMS,    color=ACCENT2, linestyle='--',
               linewidth=1.2, alpha=0.8,
               label=f'Silent ≤ {SILENCE_THRESHOLD_RMS}')
    ax.axvline(LOW_ENERGY_THRESHOLD_RMS, color=ACCENT5, linestyle='--',
               linewidth=1.2, alpha=0.8,
               label=f'Low-energy ≤ {LOW_ENERGY_THRESHOLD_RMS}')
    ax.set_xlabel('RMS Energy', fontsize=9)
    ax.set_ylabel('Spectral Centroid (Hz)', fontsize=9)
    ax.set_title('Quality Segmentation', fontsize=10, color=SUBTEXT)
    ax.legend(fontsize=7, framealpha=0.2, loc='upper left',
              markerscale=2)
    ax.grid(True, alpha=0.25)

    # ── RMS histogram by quality ──
    ax = axes[1]
    q99 = df['rms'].quantile(0.99)
    bins = np.linspace(0, q99, 60)
    for q in present_quals:
        sub = df[df['quality'] == q]['rms']
        ax.hist(sub.clip(upper=q99), bins=bins,
                color=c_map[q], alpha=0.65, label=q, edgecolor='none')
    ax.axvline(SILENCE_THRESHOLD_RMS,    color=ACCENT2,
               linestyle='--', linewidth=1.5)
    ax.axvline(LOW_ENERGY_THRESHOLD_RMS, color=ACCENT5,
               linestyle='--', linewidth=1.5)
    ax.set_xlabel('RMS Energy', fontsize=9)
    ax.set_ylabel('Count', fontsize=9)
    ax.set_title('RMS Distribution by Quality', fontsize=10, color=SUBTEXT)
    ax.legend(fontsize=8, framealpha=0.2)
    ax.grid(True, alpha=0.25, axis='y')

    # ── Horizontal bar: counts ──
    ax = axes[2]
    counts = (df['quality'].value_counts()
                .reindex(present_quals).fillna(0).astype(int))
    bars = ax.barh(present_quals, counts.values,
                   color=[c_map[q] for q in present_quals],
                   height=0.5, alpha=0.85)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_width() + counts.max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f'{val:,}  ({val/len(df)*100:.1f}%)',
                va='center', fontsize=8.5, color=TEXT)
    ax.set_xlabel('Number of recordings', fontsize=9)
    ax.set_title('Quality Breakdown', fontsize=10, color=SUBTEXT)
    ax.set_xlim(0, counts.max() * 1.35)
    ax.grid(True, alpha=0.25, axis='x')

    # Summary text
    valid_n = int(counts.get('VALID', 0))
    summary = (
        f"Total recordings : {len(df):,}\n"
        f"Valid (keep)     : {valid_n:,}\n"
        f"Low energy       : {int(counts.get('LOW_ENERGY', 0)):,}\n"
        f"Silent (drop)    : {int(counts.get('SILENT', 0)):,}\n"
        f"Errors           : {int(counts.get('ERROR', 0)):,}\n"
        f"Retention rate   : {valid_n/len(df)*100:.1f}%"
    )
    fig.text(0.99, 0.01, summary, ha='right', va='bottom', fontsize=8,
             color=SUBTEXT,
             bbox=dict(boxstyle='round,pad=0.5', facecolor=BORDER, alpha=0.6))

    plt.tight_layout()
    _save(fig, 'fig2_missing_detection.png')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Feature distributions (valid only)
# ══════════════════════════════════════════════════════════════════════════════
def plot_distributions(df_valid: pd.DataFrame):
    DIST_COLS = [
        'rms', 'pitch_hz', 'spectral_centroid', 'spectral_bandwidth',
        'spectral_rolloff', 'spectral_flatness',
        'zcr_mean', 'dynamic_range', 'onset_rate', 'kurtosis',
    ]
    PALETTE = [ACCENT1, ACCENT2, ACCENT3, ACCENT4, ACCENT5,
               '#79C0FF', '#FFA198', '#56D364', '#BC8CFF', '#FFD166']

    fig, axes = plt.subplots(2, 5, figsize=(22, 8), facecolor=DARK)
    fig.suptitle('FEATURE DISTRIBUTIONS  ·  Valid Recordings Only',
                 fontsize=13, fontweight='bold', color=TEXT, y=1.01)
    axes = axes.flatten()

    for i, (col, color) in enumerate(zip(DIST_COLS, PALETTE)):
        ax   = axes[i]
        vals = df_valid[col].replace([np.inf, -np.inf], np.nan).dropna()
        if len(vals) < 5:
            ax.set_visible(False)
            continue

        # Clip extreme outliers for plotting only
        lo, hi = vals.quantile(0.005), vals.quantile(0.995)
        vplot  = vals.clip(lo, hi)

        ax.hist(vplot, bins=40, color=color, alpha=0.55,
                edgecolor='none', density=True)

        if vplot.std() > 0:
            kde  = gaussian_kde(vplot, bw_method='scott')
            xk   = np.linspace(vplot.min(), vplot.max(), 300)
            ax.plot(xk, kde(xk), color=color, linewidth=2.0)

        ax.axvline(float(vplot.mean()),   color='white', linewidth=1.0,
                   linestyle='-',  alpha=0.8, label='mean')
        ax.axvline(float(vplot.median()), color=color,   linewidth=1.0,
                   linestyle='--', alpha=0.9, label='median')

        sk = float(skew(vplot))
        ku = float(kurtosis(vplot))
        ax.set_title(col.replace('_', ' '), fontsize=8.5, color=TEXT, pad=3)
        ax.set_xlabel(f'n={len(vals):,}  μ={vals.mean():.3g}  '
                      f'sk={sk:.2f}  ku={ku:.2f}',
                      fontsize=6.8, color=SUBTEXT)
        ax.set_ylabel('Density', fontsize=7)
        ax.grid(True, alpha=0.22, axis='y')

    plt.tight_layout()
    _save(fig, 'fig3_distributions.png')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Correlation matrix
# ══════════════════════════════════════════════════════════════════════════════
def plot_correlation(df_valid: pd.DataFrame):
    corr = df_valid[NUMERIC_COLS].corr()
    cmap = mcolors.LinearSegmentedColormap.from_list(
        'corr', [ACCENT2, '#6E1F1F', DARK, '#1A3A5C', ACCENT1])

    fig, ax = plt.subplots(figsize=(15, 12), facecolor=DARK)
    ax.set_facecolor(DARK)
    fig.suptitle(
        f'FEATURE CORRELATION MATRIX  ·  {len(df_valid):,} Valid Recordings',
        fontsize=13, fontweight='bold', color=TEXT, y=0.98)

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    sns.heatmap(
        corr, ax=ax, mask=mask,
        cmap=cmap, center=0, vmin=-1, vmax=1,
        annot=True, fmt='.2f',
        annot_kws={'size': 6.5, 'color': TEXT},
        linewidths=0.3, linecolor=DARK,
        cbar_kws={'shrink': 0.65, 'label': 'Pearson r'},
        square=True,
    )
    ax.set_xticklabels(ax.get_xticklabels(),
                       rotation=40, ha='right', fontsize=7.5, color=SUBTEXT)
    ax.set_yticklabels(ax.get_yticklabels(),
                       rotation=0, fontsize=7.5, color=SUBTEXT)

    # Strong correlations callout
    idx = list(corr.index)
    strong = [
        (r, c, corr.loc[r, c])
        for r in idx for c in idx
        if r != c and abs(corr.loc[r, c]) > 0.6 and idx.index(r) > idx.index(c)
    ]
    strong.sort(key=lambda x: abs(x[2]), reverse=True)
    if strong:
        note = "Strong correlations (|r|>0.6):\n" + "\n".join(
            f"  {a} ↔ {b}: {v:+.2f}" for a, b, v in strong[:7])
        ax.text(1.18, 0.99, note, transform=ax.transAxes,
                va='top', ha='left', fontsize=7, color=SUBTEXT,
                bbox=dict(boxstyle='round,pad=0.5',
                          facecolor=BORDER, alpha=0.7))

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, 'fig4_correlation_matrix.png')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Sub-band energy by quality class
# ══════════════════════════════════════════════════════════════════════════════
def plot_band_energy(df: pd.DataFrame):
    present = [q for q in QUAL_ORDER if q in df['quality'].values]

    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor=DARK)
    fig.suptitle('SUB-BAND ENERGY PROFILES BY QUALITY CLASS',
                 fontsize=13, fontweight='bold', color=TEXT, y=1.01)

    # Boxplots (one group of 5 bands per quality class)
    ax  = axes[0]
    pos = 0
    tick_pos, tick_labels = [], []
    for q in present:
        sub = df[df['quality'] == q]
        for j, (band, blabel, bcol) in enumerate(
                zip(BAND_COLS, BAND_LABELS, BAND_COLORS)):
            bp = ax.boxplot(
                sub[band].dropna().values,
                positions=[pos],
                widths=0.6,
                patch_artist=True,
                notch=False,
                medianprops=dict(color='white', linewidth=1.2),
                whiskerprops=dict(color=SUBTEXT, linewidth=0.8),
                capprops=dict(color=SUBTEXT),
                flierprops=dict(marker='o', color=SUBTEXT,
                                markersize=1.5, alpha=0.3),
            )
            bp['boxes'][0].set_facecolor(bcol)
            bp['boxes'][0].set_alpha(0.6)
            tick_pos.append(pos)
            tick_labels.append(f"{blabel.split(chr(10))[0]}\n({q})")
            pos += 1
        pos += 0.5   # gap between quality groups

    ax.set_xticks(tick_pos)
    ax.set_xticklabels(tick_labels, rotation=55, ha='right', fontsize=6.2)
    ax.set_ylabel('Relative Energy', fontsize=9)
    ax.set_title('Distribution per Band & Quality', fontsize=10, color=SUBTEXT)
    ax.grid(True, alpha=0.22, axis='y')

    # Stacked mean bar
    ax     = axes[1]
    x      = np.arange(len(present))
    width  = 0.5
    bots   = np.zeros(len(present))
    for band, blabel, bcol in zip(BAND_COLS, BAND_LABELS, BAND_COLORS):
        vals = [df[df['quality'] == q][band].mean() for q in present]
        ax.bar(x, vals, width, bottom=bots, color=bcol,
               label=blabel.replace('\n', ' '), alpha=0.85, edgecolor='none')
        bots += np.array(vals)
    ax.set_xticks(x)
    ax.set_xticklabels(present, fontsize=10)
    ax.set_ylabel('Mean Relative Energy (stacked)', fontsize=9)
    ax.set_title('Mean Energy Profile by Quality', fontsize=10, color=SUBTEXT)
    ax.legend(fontsize=7.5, loc='upper right', framealpha=0.25)
    ax.grid(True, alpha=0.22, axis='y')

    plt.tight_layout()
    _save(fig, 'fig5_band_energy.png')


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 6 — Per-speaker & B/D condition overview  (CryCeleb-specific)
# ══════════════════════════════════════════════════════════════════════════════
def plot_speaker_overview(df: pd.DataFrame):
    df_valid = df[df['quality'] == 'VALID'].copy()

    fig, axes = plt.subplots(2, 2, figsize=(18, 10), facecolor=DARK)
    fig.suptitle('SPEAKER & CONDITION OVERVIEW  ·  Valid Recordings',
                 fontsize=13, fontweight='bold', color=TEXT, y=0.99)

    # ── Top-left: recording counts per speaker (top 40) ──
    ax = axes[0, 0]
    spk_counts = (df_valid['speaker_id']
                  .value_counts().head(40))
    y_pos = np.arange(len(spk_counts))
    ax.barh(y_pos, spk_counts.values, color=ACCENT1,
            alpha=0.75, height=0.7)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(spk_counts.index, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel('Valid recordings', fontsize=9)
    ax.set_title(f'Top {len(spk_counts)} Speakers by Recording Count',
                 fontsize=10, color=SUBTEXT)
    ax.grid(True, alpha=0.22, axis='x')

    # ── Top-right: B vs D condition split per speaker (top 20) ──
    ax = axes[0, 1]
    top20 = df_valid['speaker_id'].value_counts().head(20).index
    cond_pivot = (df_valid[df_valid['speaker_id'].isin(top20)]
                  .groupby(['speaker_id', 'condition'])
                  .size().unstack(fill_value=0))
    cond_pivot = cond_pivot.reindex(top20)
    y_pos = np.arange(len(cond_pivot))
    b_vals = cond_pivot.get('B', pd.Series(0, index=cond_pivot.index)).values
    d_vals = cond_pivot.get('D', pd.Series(0, index=cond_pivot.index)).values
    ax.barh(y_pos, b_vals, color=ACCENT1, alpha=0.75,
            height=0.6, label='B (Baseline)')
    ax.barh(y_pos, d_vals, left=b_vals, color=ACCENT2,
            alpha=0.75, height=0.6, label='D (Distress)')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cond_pivot.index, fontsize=6.5)
    ax.invert_yaxis()
    ax.set_xlabel('Recording count', fontsize=9)
    ax.set_title('B / D Condition Split (Top 20 Speakers)',
                 fontsize=10, color=SUBTEXT)
    ax.legend(fontsize=8, framealpha=0.2)
    ax.grid(True, alpha=0.22, axis='x')

    # ── Bottom-left: RMS distribution B vs D ──
    ax = axes[1, 0]
    for cond, col, lbl in [('B', ACCENT1, 'Baseline (B)'),
                            ('D', ACCENT2, 'Distress (D)')]:
        sub = df_valid[df_valid['condition'] == cond]['rms']
        if len(sub) < 5:
            continue
        lo, hi = sub.quantile(0.005), sub.quantile(0.995)
        sv = sub.clip(lo, hi)
        ax.hist(sv, bins=50, color=col, alpha=0.55,
                label=lbl, density=True, edgecolor='none')
        if sv.std() > 0:
            kde = gaussian_kde(sv, bw_method='scott')
            xk  = np.linspace(float(sv.min()), float(sv.max()), 300)
            ax.plot(xk, kde(xk), color=col, linewidth=2.0)
    ax.set_xlabel('RMS Energy', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.set_title('RMS Distribution: Baseline vs Distress',
                 fontsize=10, color=SUBTEXT)
    ax.legend(fontsize=9, framealpha=0.2)
    ax.grid(True, alpha=0.22, axis='y')

    # ── Bottom-right: Spectral centroid B vs D ──
    ax = axes[1, 1]
    for cond, col, lbl in [('B', ACCENT1, 'Baseline (B)'),
                            ('D', ACCENT2, 'Distress (D)')]:
        sub = df_valid[df_valid['condition'] == cond]['spectral_centroid']
        if len(sub) < 5:
            continue
        lo, hi = sub.quantile(0.005), sub.quantile(0.995)
        sv = sub.clip(lo, hi)
        ax.hist(sv, bins=50, color=col, alpha=0.55,
                label=lbl, density=True, edgecolor='none')
        if sv.std() > 0:
            kde = gaussian_kde(sv, bw_method='scott')
            xk  = np.linspace(float(sv.min()), float(sv.max()), 300)
            ax.plot(xk, kde(xk), color=col, linewidth=2.0)
    ax.set_xlabel('Spectral Centroid (Hz)', fontsize=9)
    ax.set_ylabel('Density', fontsize=9)
    ax.set_title('Spectral Centroid: Baseline vs Distress',
                 fontsize=10, color=SUBTEXT)
    ax.legend(fontsize=9, framealpha=0.2)
    ax.grid(True, alpha=0.22, axis='y')

    plt.tight_layout(rect=[0, 0, 1, 0.97])
    _save(fig, 'fig6_speaker_overview.png')


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Validate dataset root ──
    if not DATASET_ROOT.exists():
        sys.exit(
            f"\n❌  Dataset folder not found:\n    {DATASET_ROOT.resolve()}\n\n"
            "    Please check the DATASET_ROOT path at the top of this script.\n"
        )

    print("=" * 65)
    print("  CryCeleb EDA Pipeline")
    print("=" * 65)

    # ── Step 1: build feature matrix ──
    df = build_dataset(DATASET_ROOT, max_files=MAX_FILES,
                       n_workers=MAX_WORKERS)

    # ── Step 2: quality classification ──
    df = classify_quality(df)
    df_valid = df[df['quality'] == 'VALID'].copy()

    print(f"\n📊  Quality summary:")
    for q in QUAL_ORDER:
        n = (df['quality'] == q).sum()
        if n > 0:
            print(f"    {q:<12} {n:>6,}  ({n/len(df)*100:.1f}%)")

    # ── Step 3: save CSVs ──
    all_csv   = OUTPUT_DIR / 'eda_all_samples.csv'
    valid_csv = OUTPUT_DIR / 'eda_valid_samples.csv'
    silent_csv = OUTPUT_DIR / 'eda_silent_files.csv'

    df.to_csv(all_csv, index=False)
    df_valid.to_csv(valid_csv, index=False)
    df[df['quality'].isin(['SILENT','ERROR'])].to_csv(silent_csv, index=False)

    print(f"\n💾  CSVs saved:")
    print(f"    {all_csv}  ({len(df):,} rows)")
    print(f"    {valid_csv}  ({len(df_valid):,} rows)")
    print(f"    {silent_csv}  ({(df['quality'].isin(['SILENT','ERROR'])).sum():,} rows)")

    # ── Step 4: plots ──
    print(f"\n🎨  Generating figures → {OUTPUT_DIR}/")

    # Pick a real sample for Fig 1 (first valid file)
    first_valid_path = None
    if len(df_valid) > 0:
        first_valid_path = Path(df_valid.iloc[0]['filepath'])
    else:
        # fallback: any wav
        first_valid_path = next(DATASET_ROOT.rglob("*.wav"), None)

    if first_valid_path:
        plot_audio_analysis(first_valid_path)
    else:
        print("  [skip] Fig 1 — no valid WAV found for sample analysis")

    plot_missing_detection(df)
    plot_distributions(df_valid)
    plot_correlation(df_valid)
    plot_band_energy(df)
    plot_speaker_overview(df)

    print(f"\n✅  EDA complete.")
    print(f"    {len(NUMERIC_COLS)} numeric features  |  "
          f"{len(df_valid):,} valid samples  |  "
          f"{df['speaker_id'].nunique()} unique speakers")
    print(f"    All outputs in: {OUTPUT_DIR.resolve()}\n")


if __name__ == '__main__':
    main()
