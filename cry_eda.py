"""
Infant Cry Audio — Exploratory Data Analysis
Simulates a multi-file dataset from a single recording to demonstrate
the full EDA pipeline: feature extraction, distribution analysis,
correlation matrix, and missing/silent recording detection.
"""

import wave, struct, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import matplotlib.colors as mcolors
from scipy.signal import welch, spectrogram as sp_spectrogram
from scipy.fft import rfft, rfftfreq
from scipy.stats import skew, kurtosis
import seaborn as sns
from pathlib import Path
import random

warnings.filterwarnings('ignore')

# ── Aesthetics ────────────────────────────────────────────────────────────────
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

# ── 1. Load WAV ───────────────────────────────────────────────────────────────
def load_wav(path):
    with wave.open(path, 'rb') as wf:
        sr      = wf.getframerate()
        nframes = wf.getnframes()
        raw     = wf.readframes(nframes)
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return samples, sr

# ── 2. Feature Extraction (scipy-only) ───────────────────────────────────────
def extract_features(y, sr, label="unknown"):
    N    = len(y)
    dur  = N / sr
    rms  = np.sqrt(np.mean(y ** 2))

    # ── Pitch via zero-crossing of autocorrelation ──
    corr     = np.correlate(y, y, mode='full')[N - 1:]
    corr    /= (corr[0] + 1e-9)
    # find first peak after lag=20 samples
    min_lag, max_lag = int(sr / 800), int(sr / 60)
    peak_idx = np.argmax(corr[min_lag:max_lag]) + min_lag
    pitch_hz = sr / peak_idx if corr[peak_idx] > 0.2 else 0.0

    # ── Spectral via Welch PSD ──
    freqs_w, psd = welch(y, fs=sr, nperseg=min(512, N // 4))
    total_power  = psd.sum() + 1e-12
    cent         = np.sum(freqs_w * psd) / total_power
    bw_sq        = np.sum(((freqs_w - cent) ** 2) * psd) / total_power
    bandwidth    = np.sqrt(max(bw_sq, 0))
    cum_psd      = np.cumsum(psd) / total_power
    rolloff      = freqs_w[np.searchsorted(cum_psd, 0.85)]
    flatness     = (np.exp(np.mean(np.log(psd + 1e-12))) /
                    (np.mean(psd) + 1e-12))

    # Sub-band energies (relative)
    def band_energy(lo, hi):
        m = (freqs_w >= lo) & (freqs_w < hi)
        return psd[m].sum() / total_power

    e_sub   = band_energy(0, 250)
    e_fund  = band_energy(250, 600)
    e_harm1 = band_energy(600, 2000)
    e_harm2 = band_energy(2000, 4000)
    e_high  = band_energy(4000, 8000)

    # ── MFCC-like: log filterbank (12 bands) ──
    n_filters = 12
    low_hz, high_hz = 80, min(8000, sr // 2)
    low_mel  = 2595 * np.log10(1 + low_hz  / 700)
    high_mel = 2595 * np.log10(1 + high_hz / 700)
    mel_pts  = np.linspace(low_mel, high_mel, n_filters + 2)
    hz_pts   = 700 * (10 ** (mel_pts / 2595) - 1)
    fbank    = np.zeros(n_filters)
    for i in range(n_filters):
        lo, mid, hi = hz_pts[i], hz_pts[i+1], hz_pts[i+2]
        m = (freqs_w >= lo) & (freqs_w < hi)
        fbank[i] = psd[m].sum() / total_power
    log_fbank = np.log(fbank + 1e-12)

    # ── Temporal ──
    hop    = 256
    frames = np.array([y[i:i+hop] for i in range(0, N - hop, hop)])
    zcr    = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) / 2, axis=1)
    zcr_mean, zcr_std = zcr.mean(), zcr.std()

    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    dyn_range = frame_rms.max() / (frame_rms.min() + 1e-9)

    # Onset rate: count frames where RMS jumps > 1 std
    onset_thresh = frame_rms.mean() + frame_rms.std()
    onsets       = np.sum(np.diff(frame_rms) > onset_thresh)
    onset_rate   = onsets / dur

    return {
        'label':           label,
        'duration_s':      dur,
        'rms':             rms,
        'pitch_hz':        pitch_hz,
        'spectral_centroid': cent,
        'spectral_bandwidth': bandwidth,
        'spectral_rolloff': rolloff,
        'spectral_flatness': flatness,
        'energy_sub250':   e_sub,
        'energy_250_600':  e_fund,
        'energy_600_2k':   e_harm1,
        'energy_2k_4k':    e_harm2,
        'energy_4k_8k':    e_high,
        'zcr_mean':        zcr_mean,
        'zcr_std':         zcr_std,
        'dynamic_range':   dyn_range,
        'onset_rate':      onset_rate,
        'skewness':        float(skew(y)),
        'kurtosis':        float(kurtosis(y)),
        **{f'logfbank_{i}': log_fbank[i] for i in range(n_filters)},
    }

# ── 3. Simulate dataset (augment from one recording) ─────────────────────────
def simulate_dataset(y, sr, n_samples=80):
    """
    Simulate a realistic multi-sample dataset from a single recording.
    Introduces: normal cries, low-energy variants, silence (missing),
    and noisy recordings.
    """
    rng = np.random.default_rng(42)
    rows = []
    N = len(y)

    for i in range(n_samples):
        sample_type = rng.choice(
            ['normal', 'normal', 'normal', 'quiet', 'silent', 'noisy'],
            p=[0.60, 0.0, 0.0, 0.18, 0.12, 0.10]
        )
        # Augment signal
        seg_len = rng.integers(N // 2, N)
        start   = rng.integers(0, max(1, N - seg_len))
        seg     = y[start:start + seg_len].copy()

        if sample_type == 'quiet':
            seg = seg * rng.uniform(0.05, 0.15)
        elif sample_type == 'silent':
            seg = np.zeros_like(seg) + rng.normal(0, 0.001, len(seg))
        elif sample_type == 'noisy':
            seg = seg + rng.normal(0, 0.08, len(seg))
        else:
            seg = seg * rng.uniform(0.7, 1.3)
            seg += rng.normal(0, 0.005, len(seg))

        seg = np.clip(seg, -1.0, 1.0)
        fname = f"{'SILENT_' if sample_type=='silent' else ''}{i:04d}_B_{rng.integers(1,20):03d}.wav"
        feats = extract_features(seg, sr, label=sample_type)
        feats['filename'] = fname
        rows.append(feats)

    return pd.DataFrame(rows)

# ── 4. Missing / silent detection ────────────────────────────────────────────
SILENCE_THRESHOLD_RMS    = 0.003   # below → silent
LOW_ENERGY_THRESHOLD_RMS = 0.008   # below → suspect (low-energy cry)

def classify_recording(row):
    if row['rms'] < SILENCE_THRESHOLD_RMS:
        return 'SILENT'
    if row['rms'] < LOW_ENERGY_THRESHOLD_RMS:
        return 'LOW_ENERGY'
    return 'VALID'

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
WAV_PATH = '/mnt/user-data/uploads/0008_B_006.wav'
y, sr    = load_wav(WAV_PATH)
df       = simulate_dataset(y, sr, n_samples=80)
df['quality'] = df.apply(classify_recording, axis=1)

# ── Flag & filter ──
silent_mask = df['quality'] == 'SILENT'
df_valid    = df[~silent_mask].copy()

print(f"Total samples:   {len(df)}")
print(f"Silent/missing:  {silent_mask.sum()}")
print(f"Low-energy:      {(df['quality']=='LOW_ENERGY').sum()}")
print(f"Valid for ML:    {(df['quality']=='VALID').sum()}")

NUMERIC_COLS = [
    'rms','pitch_hz','spectral_centroid','spectral_bandwidth',
    'spectral_rolloff','spectral_flatness',
    'energy_sub250','energy_250_600','energy_600_2k','energy_2k_4k','energy_4k_8k',
    'zcr_mean','zcr_std','dynamic_range','onset_rate','skewness','kurtosis'
]

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 — Waveform + Spectrogram of the real sample
# ══════════════════════════════════════════════════════════════════════════════
fig1, axes = plt.subplots(3, 1, figsize=(14, 9), facecolor=DARK)
fig1.suptitle('INFANT CRY — RAW AUDIO ANALYSIS', fontsize=15,
              fontweight='bold', color=TEXT, y=0.97)

t = np.linspace(0, len(y) / sr, len(y))

# Waveform
ax = axes[0]
ax.plot(t, y, color=ACCENT1, linewidth=0.7, alpha=0.9)
ax.axhline(0, color=BORDER, linewidth=0.5)
ax.fill_between(t, y, alpha=0.15, color=ACCENT1)
ax.set_ylabel('Amplitude', fontsize=9)
ax.set_title('Waveform', fontsize=10, color=SUBTEXT, pad=4)
ax.set_xlim(0, t[-1])
ax.grid(True, axis='y', alpha=0.3)

# Rolling RMS
hop = 160
rms_frames = [np.sqrt(np.mean(y[i:i+hop]**2)) for i in range(0, len(y)-hop, hop)]
t_rms = np.linspace(0, len(y)/sr, len(rms_frames))
ax2 = ax.twinx()
ax2.plot(t_rms, rms_frames, color=ACCENT2, linewidth=1.2, alpha=0.8, linestyle='--')
ax2.set_ylabel('RMS Energy', color=ACCENT2, fontsize=8)
ax2.tick_params(colors=ACCENT2)
ax2.spines['right'].set_color(ACCENT2)

# PSD
ax = axes[1]
freqs_p, psd = welch(y, fs=sr, nperseg=512)
ax.semilogy(freqs_p, psd, color=ACCENT3, linewidth=1.0)
ax.fill_between(freqs_p, psd, alpha=0.15, color=ACCENT3)
for lo, hi, label, col in [
    (250, 600,  'Fundamental\n(250–600Hz)',  ACCENT2),
    (600, 2000, 'Harmonics\n(600–2kHz)',     ACCENT4),
    (2000,4000, 'Upper\n(2–4kHz)',           ACCENT5),
]:
    ax.axvspan(lo, hi, alpha=0.10, color=col)
    ax.text((lo+hi)/2, psd.max()*0.4, label, ha='center',
            fontsize=6.5, color=col, alpha=0.9)
ax.set_xlabel('Frequency (Hz)', fontsize=9)
ax.set_ylabel('Power Spectral Density', fontsize=9)
ax.set_title('Welch PSD', fontsize=10, color=SUBTEXT, pad=4)
ax.set_xlim(0, 8000)
ax.grid(True, alpha=0.3)

# Spectrogram
ax = axes[2]
f_sg, t_sg, Sxx = sp_spectrogram(y, fs=sr, nperseg=256, noverlap=200)
Sxx_db = 10 * np.log10(Sxx + 1e-10)
cmap   = mcolors.LinearSegmentedColormap.from_list(
    'cry', [DARK, '#1A3A5C', ACCENT1, ACCENT4, ACCENT2, '#FFFFFF'])
im = ax.pcolormesh(t_sg, f_sg, Sxx_db, cmap=cmap, shading='gouraud',
                   vmin=Sxx_db.max()-60, vmax=Sxx_db.max())
ax.set_ylim(0, 8000)
ax.set_xlabel('Time (s)', fontsize=9)
ax.set_ylabel('Frequency (Hz)', fontsize=9)
ax.set_title('Spectrogram', fontsize=10, color=SUBTEXT, pad=4)
cbar = plt.colorbar(im, ax=ax, pad=0.01)
cbar.set_label('dB', fontsize=8, color=SUBTEXT)
cbar.ax.yaxis.set_tick_params(color=SUBTEXT)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/mnt/user-data/outputs/fig1_audio_analysis.png',
            dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("Fig 1 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 — Missing / Silent detection
# ══════════════════════════════════════════════════════════════════════════════
fig2, axes = plt.subplots(1, 3, figsize=(16, 5), facecolor=DARK)
fig2.suptitle('MISSING CRY DETECTION & QUALITY FILTERING',
              fontsize=13, fontweight='bold', color=TEXT, y=1.01)

color_map = {'VALID': ACCENT3, 'LOW_ENERGY': ACCENT5, 'SILENT': ACCENT2}
labels_order = ['VALID', 'LOW_ENERGY', 'SILENT']

# --- Scatter: RMS vs Spectral Centroid ---
ax = axes[0]
for qual in labels_order:
    sub = df[df['quality'] == qual]
    ax.scatter(sub['rms'], sub['spectral_centroid'],
               color=color_map[qual], label=qual, s=45, alpha=0.8,
               edgecolors='none', zorder=3)
ax.axvline(SILENCE_THRESHOLD_RMS,    color=ACCENT2, linestyle='--',
           linewidth=1, alpha=0.7, label=f'Silent threshold\n({SILENCE_THRESHOLD_RMS})')
ax.axvline(LOW_ENERGY_THRESHOLD_RMS, color=ACCENT5, linestyle='--',
           linewidth=1, alpha=0.7, label=f'Low-energy threshold\n({LOW_ENERGY_THRESHOLD_RMS})')
ax.set_xlabel('RMS Energy', fontsize=9)
ax.set_ylabel('Spectral Centroid (Hz)', fontsize=9)
ax.set_title('Quality Segmentation', fontsize=10, color=SUBTEXT)
ax.legend(fontsize=7, framealpha=0.2, loc='upper left')
ax.grid(True, alpha=0.3)

# --- RMS distribution with thresholds ---
ax = axes[1]
bins = np.linspace(0, df['rms'].quantile(0.99), 50)
for qual in labels_order:
    sub = df[df['quality'] == qual]
    ax.hist(sub['rms'], bins=bins, color=color_map[qual],
            alpha=0.7, label=qual, edgecolor='none')
ax.axvline(SILENCE_THRESHOLD_RMS,    color=ACCENT2, linestyle='--', linewidth=1.5)
ax.axvline(LOW_ENERGY_THRESHOLD_RMS, color=ACCENT5, linestyle='--', linewidth=1.5)
ax.set_xlabel('RMS Energy', fontsize=9)
ax.set_ylabel('Count', fontsize=9)
ax.set_title('RMS Distribution by Quality', fontsize=10, color=SUBTEXT)
ax.legend(fontsize=8, framealpha=0.2)
ax.grid(True, alpha=0.3, axis='y')

# --- Quality counts + stats table ---
ax = axes[2]
ax.set_facecolor(PANEL)
counts = df['quality'].value_counts().reindex(labels_order).fillna(0)
bars = ax.barh(labels_order, counts.values,
               color=[color_map[l] for l in labels_order],
               height=0.5, alpha=0.85)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2,
            f'{int(val)}  ({int(val)/len(df)*100:.0f}%)',
            va='center', fontsize=9, color=TEXT)
ax.set_xlabel('Number of recordings', fontsize=9)
ax.set_title('Recording Quality Breakdown', fontsize=10, color=SUBTEXT)
ax.set_xlim(0, counts.max() * 1.35)
ax.grid(True, alpha=0.3, axis='x')

# Summary stats box
stats_text = (
    f"Total recordings:    {len(df)}\n"
    f"Valid (keep):        {int(counts.get('VALID', 0))}\n"
    f"Low energy (review): {int(counts.get('LOW_ENERGY', 0))}\n"
    f"Silent (drop):       {int(counts.get('SILENT', 0))}\n"
    f"Retention rate:      {int(counts.get('VALID',0))/len(df)*100:.0f}%"
)
fig2.text(0.99, 0.02, stats_text, ha='right', va='bottom',
          fontsize=8, color=SUBTEXT,
          bbox=dict(boxstyle='round,pad=0.5', facecolor=BORDER, alpha=0.6))

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig2_missing_detection.png',
            dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("Fig 2 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 — Feature Distributions (valid samples only)
# ══════════════════════════════════════════════════════════════════════════════
DIST_COLS = [
    'rms', 'pitch_hz', 'spectral_centroid', 'spectral_bandwidth',
    'spectral_rolloff', 'spectral_flatness',
    'zcr_mean', 'dynamic_range', 'onset_rate', 'kurtosis'
]
PALETTE = [ACCENT1, ACCENT2, ACCENT3, ACCENT4, ACCENT5,
           '#79C0FF', '#FFA198', '#56D364', '#BC8CFF', '#FFD166']

fig3, axes = plt.subplots(2, 5, figsize=(20, 8), facecolor=DARK)
fig3.suptitle('FEATURE DISTRIBUTIONS  ·  Valid Recordings Only',
              fontsize=13, fontweight='bold', color=TEXT, y=1.01)
axes = axes.flatten()

for i, (col, color) in enumerate(zip(DIST_COLS, PALETTE)):
    ax = axes[i]
    vals = df_valid[col].dropna()
    
    # Histogram
    n, bins_e, patches = ax.hist(vals, bins=25, color=color,
                                  alpha=0.6, edgecolor='none', density=True)
    # KDE via scipy
    from scipy.stats import gaussian_kde
    if vals.std() > 0:
        kde  = gaussian_kde(vals, bw_method='scott')
        xkde = np.linspace(vals.min(), vals.max(), 200)
        ax.plot(xkde, kde(xkde), color=color, linewidth=2)
    
    # Mean & median lines
    ax.axvline(vals.mean(),   color='white', linewidth=1.0, linestyle='-',  alpha=0.8)
    ax.axvline(vals.median(), color=color,   linewidth=1.0, linestyle='--', alpha=0.9)

    sk = skew(vals)
    ku = kurtosis(vals)
    ax.set_title(col.replace('_', ' '), fontsize=8.5, color=TEXT, pad=3)
    ax.set_xlabel(f'μ={vals.mean():.3g}  sk={sk:.2f}  ku={ku:.2f}',
                  fontsize=7, color=SUBTEXT)
    ax.set_ylabel('Density', fontsize=7)
    ax.grid(True, alpha=0.25, axis='y')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig3_distributions.png',
            dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("Fig 3 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 — Correlation Matrix
# ══════════════════════════════════════════════════════════════════════════════
corr = df_valid[NUMERIC_COLS].corr()

# Custom diverging colormap: coral → dark → blue
cmap_corr = mcolors.LinearSegmentedColormap.from_list(
    'corr', [ACCENT2, '#6E1F1F', DARK, '#1A3A5C', ACCENT1])

fig4, ax = plt.subplots(figsize=(14, 11), facecolor=DARK)
ax.set_facecolor(DARK)
fig4.suptitle('FEATURE CORRELATION MATRIX  ·  Valid Recordings',
              fontsize=13, fontweight='bold', color=TEXT, y=0.98)

mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
sns.heatmap(
    corr, ax=ax, mask=mask,
    cmap=cmap_corr, center=0, vmin=-1, vmax=1,
    annot=True, fmt='.2f', annot_kws={'size': 7, 'color': TEXT},
    linewidths=0.4, linecolor=DARK,
    cbar_kws={'shrink': 0.7, 'label': 'Pearson r'},
    square=True
)
ax.set_xticklabels(ax.get_xticklabels(),
                   rotation=40, ha='right', fontsize=8, color=SUBTEXT)
ax.set_yticklabels(ax.get_yticklabels(),
                   rotation=0,  ha='right', fontsize=8, color=SUBTEXT)

# Highlight strong correlations in legend
strong = [(r, c, corr.loc[r, c])
          for r in corr.index for c in corr.columns
          if r != c and abs(corr.loc[r, c]) > 0.6 and list(corr.index).index(r) > list(corr.columns).index(c)]
strong.sort(key=lambda x: abs(x[2]), reverse=True)
if strong:
    note = "Top correlations:\n" + "\n".join(
        f"  {a} ↔ {b}: {v:+.2f}" for a, b, v in strong[:5])
    ax.text(1.22, 0.98, note, transform=ax.transAxes,
            va='top', ha='left', fontsize=7.5, color=SUBTEXT,
            bbox=dict(boxstyle='round,pad=0.6', facecolor=BORDER, alpha=0.7))

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/mnt/user-data/outputs/fig4_correlation_matrix.png',
            dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("Fig 4 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 5 — Sub-band Energy Profiles
# ══════════════════════════════════════════════════════════════════════════════
BAND_COLS = ['energy_sub250','energy_250_600','energy_600_2k',
             'energy_2k_4k','energy_4k_8k']
BAND_LABELS = ['<250Hz','250–600Hz\n(Fundamental)','600Hz–2kHz\n(Harmonics)',
               '2–4kHz','4–8kHz']
BAND_COLORS = [ACCENT5, ACCENT2, ACCENT4, ACCENT1, ACCENT3]

fig5, axes = plt.subplots(1, 2, figsize=(15, 6), facecolor=DARK)
fig5.suptitle('SUB-BAND ENERGY PROFILES', fontsize=13,
              fontweight='bold', color=TEXT, y=1.01)

# Boxplots per quality class
ax = axes[0]
plot_data, labels_bp, cols_bp = [], [], []
for q, qcolor in zip(['VALID', 'LOW_ENERGY', 'SILENT'],
                      [ACCENT3, ACCENT5, ACCENT2]):
    sub = df[df['quality'] == q][BAND_COLS]
    for j, band in enumerate(BAND_COLS):
        plot_data.append(sub[band].values)
        labels_bp.append(f"{BAND_LABELS[j]}\n({q})")
        cols_bp.append(BAND_COLORS[j])

bp = ax.boxplot(plot_data, patch_artist=True, notch=False,
                medianprops=dict(color='white', linewidth=1.5),
                whiskerprops=dict(color=SUBTEXT),
                capprops=dict(color=SUBTEXT),
                flierprops=dict(marker='o', color=SUBTEXT,
                                markersize=3, alpha=0.5))
for patch, color in zip(bp['boxes'], cols_bp):
    patch.set_facecolor(color)
    patch.set_alpha(0.6)
ax.set_xticks(range(1, len(labels_bp) + 1))
ax.set_xticklabels(labels_bp, rotation=60, ha='right', fontsize=6.5)
ax.set_ylabel('Relative Energy', fontsize=9)
ax.set_title('Band Energy by Quality Class', fontsize=10, color=SUBTEXT)
ax.grid(True, alpha=0.25, axis='y')

# Stacked mean energy bar: VALID vs SILENT
ax = axes[1]
quality_groups = ['VALID', 'LOW_ENERGY', 'SILENT']
x     = np.arange(len(quality_groups))
width = 0.45
bottoms = np.zeros(len(quality_groups))
for band, blabel, bcolor in zip(BAND_COLS, BAND_LABELS, BAND_COLORS):
    vals = [df[df['quality']==q][band].mean() for q in quality_groups]
    bars = ax.bar(x, vals, width, bottom=bottoms, color=bcolor,
                  label=blabel.replace('\n', ' '), alpha=0.85, edgecolor='none')
    bottoms += np.array(vals)

ax.set_xticks(x)
ax.set_xticklabels(quality_groups, fontsize=10)
ax.set_ylabel('Mean Relative Energy (stacked)', fontsize=9)
ax.set_title('Energy Profile by Quality Class', fontsize=10, color=SUBTEXT)
ax.legend(fontsize=7.5, loc='upper right', framealpha=0.25)
ax.grid(True, alpha=0.25, axis='y')

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/fig5_band_energy.png',
            dpi=150, bbox_inches='tight', facecolor=DARK)
plt.close()
print("Fig 5 saved.")

# ══════════════════════════════════════════════════════════════════════════════
# Export filtered dataset
# ══════════════════════════════════════════════════════════════════════════════
df.to_csv('/mnt/user-data/outputs/eda_all_samples.csv', index=False)
df_valid.to_csv('/mnt/user-data/outputs/eda_valid_samples.csv', index=False)

print("\n✅ EDA complete. All outputs saved.")
print(f"   Features per sample: {len(NUMERIC_COLS)}")
print(f"   Valid samples exported: {len(df_valid)}")
