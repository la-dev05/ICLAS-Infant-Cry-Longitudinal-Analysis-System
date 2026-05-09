"""
Speaker verification evaluation via Equal Error Rate (EER).

Generates positive and negative trial pairs from a dataset split,
computes cosine similarity, and finds the EER threshold.
"""

import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import brentq
from scipy.interpolate import interp1d

from utils.audio import load_audio, center_crop_or_pad, extract_fbank


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Equal Error Rate from similarity scores and binary labels.

    Args:
        scores: array of cosine similarity scores
        labels: array of 0/1 (0 = different speaker, 1 = same speaker)

    Returns:
        eer: Equal Error Rate (0.0 to 1.0)
    """
    from sklearn.metrics import roc_curve

    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
    fnr = 1 - tpr

    # Find the threshold where FPR == FNR
    try:
        eer = brentq(lambda x: interp1d(thresholds, fpr)(x) - interp1d(thresholds, fnr)(x),
                      thresholds.min(), thresholds.max())
        eer = float(interp1d(thresholds, fpr)(eer))
    except ValueError:
        # Fallback: find the closest point
        idx = np.argmin(np.abs(fpr - fnr))
        eer = float((fpr[idx] + fnr[idx]) / 2)

    return eer


def generate_trial_pairs(
    data_root: str,
    split: str,
    num_positive: int = 2000,
    num_negative: int = 2000,
) -> Tuple[List[Tuple[str, str]], List[int]]:
    """
    Generate trial pairs for speaker verification evaluation.

    Returns:
        pairs: list of (path_a, path_b) tuples
        labels: list of 0/1 labels (1 = same speaker)
    """
    root = Path(data_root) / split
    label_to_files = defaultdict(list)

    for speaker_dir in root.iterdir():
        if not speaker_dir.is_dir():
            continue
        speaker_id = speaker_dir.name
        for time_dir in speaker_dir.iterdir():
            if not time_dir.is_dir():
                continue
            for wav_file in time_dir.glob("*.wav"):
                label_to_files[speaker_id].append(str(wav_file))

    # Speakers with at least 2 files (for positive pairs)
    valid_speakers = [s for s, files in label_to_files.items() if len(files) >= 2]
    all_speakers = list(label_to_files.keys())

    pairs = []
    labels = []

    # Positive pairs: same speaker, different recordings
    for _ in range(num_positive):
        spk = random.choice(valid_speakers)
        files = label_to_files[spk]
        a, b = random.sample(files, 2)
        pairs.append((a, b))
        labels.append(1)

    # Negative pairs: different speakers
    for _ in range(num_negative):
        spk_a, spk_b = random.sample(all_speakers, 2)
        a = random.choice(label_to_files[spk_a])
        b = random.choice(label_to_files[spk_b])
        pairs.append((a, b))
        labels.append(0)

    return pairs, labels


@torch.no_grad()
def embed_file(
    model,
    filepath: str,
    data_config,
    feature_config,
    device: str = "cuda",
) -> torch.Tensor:
    """Load a single file and return its embedding."""
    waveform = load_audio(filepath, target_sr=data_config.sample_rate)
    waveform = center_crop_or_pad(waveform, data_config.clip_samples)
    fbank = extract_fbank(
        waveform,
        sample_rate=data_config.sample_rate,
        n_mels=feature_config.n_fbank,
        n_fft=feature_config.n_fft,
        win_length=feature_config.win_length,
        hop_length=feature_config.hop_length,
    )
    fbank = fbank.unsqueeze(0).to(device)  # (1, T, n_mels)
    emb = model(fbank, normalize=True)  # (1, emb_dim)
    return emb.squeeze(0)  # (emb_dim,)


@torch.no_grad()
def compute_eer_from_loader(
    model,
    val_loader_unused,  # Not actually used; we generate pairs from the split
    data_config,
    feature_config,
    eval_config,
    device: str = "cuda",
) -> float:
    """
    Compute EER on the validation (dev) split.

    Generates trial pairs, embeds both sides, computes cosine similarity,
    and returns the EER.
    """
    model.eval()

    pairs, labels = generate_trial_pairs(
        data_root=data_config.data_root,
        split=data_config.val_split,
        num_positive=eval_config.num_positive_pairs,
        num_negative=eval_config.num_negative_pairs,
    )

    scores = []
    for path_a, path_b in pairs:
        emb_a = embed_file(model, path_a, data_config, feature_config, device)
        emb_b = embed_file(model, path_b, data_config, feature_config, device)
        sim = F.cosine_similarity(emb_a.unsqueeze(0), emb_b.unsqueeze(0)).item()
        scores.append(sim)

    scores = np.array(scores)
    labels = np.array(labels)

    eer = compute_eer(scores, labels)

    model.train()
    return eer


@torch.no_grad()
def evaluate_test(
    model,
    data_config,
    feature_config,
    eval_config,
    device: str = "cuda",
) -> float:
    """
    One-time final evaluation on the test split.
    """
    model.eval()

    pairs, labels = generate_trial_pairs(
        data_root=data_config.data_root,
        split=data_config.test_split,
        num_positive=eval_config.num_positive_pairs,
        num_negative=eval_config.num_negative_pairs,
    )

    scores = []
    for path_a, path_b in pairs:
        emb_a = embed_file(model, path_a, data_config, feature_config, device)
        emb_b = embed_file(model, path_b, data_config, feature_config, device)
        sim = F.cosine_similarity(emb_a.unsqueeze(0), emb_b.unsqueeze(0)).item()
        scores.append(sim)

    scores = np.array(scores)
    labels = np.array(labels)

    eer = compute_eer(scores, labels)
    return eer
