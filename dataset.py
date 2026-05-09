"""
CryCeleb dataset and GE2E-compatible batch sampler.

The GE2E loss requires batches structured as (N speakers × M utterances).
All classes and functions are defined at module level for Windows
multiprocessing compatibility (spawn start method requires pickling).
"""

import os
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, Sampler

from utils.audio import load_audio, center_crop_or_pad, compute_rms, extract_fbank
from data.augment import WaveformAugmentor, FbankAugmentor


# ---------------------------------------------------------------------------
# Module-level collate function (must be picklable on Windows)
# ---------------------------------------------------------------------------

def ge2e_collate_fn(batch):
    """Collate a list of (fbank, label) tuples into batched tensors."""
    fbanks = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return fbanks, labels


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class CryCelebDataset(Dataset):
    """
    CryCeleb2023 dataset.

    Directory layout:
        <data_root>/<split>/<speaker_id>/<B|D>/<speaker_id>_<B|D>_<rec>.wav

    Each item returns:
        - fbank: (n_frames, n_mels) log Mel-filterbank features
        - speaker_id: integer label for the speaker
    """

    def __init__(
        self,
        data_root: str,
        split: str,
        data_config,
        feature_config,
        augment_config=None,
        augment: bool = False,
    ):
        self.data_root = Path(data_root) / split
        self.data_cfg = data_config
        self.feat_cfg = feature_config
        self.augment = augment

        # Build augmentors
        if augment and augment_config is not None:
            self.wave_aug = WaveformAugmentor(augment_config)
            self.fbank_aug = FbankAugmentor(augment_config)
        else:
            self.wave_aug = None
            self.fbank_aug = None

        # Scan directory and build file list
        self.samples: List[Tuple[str, int]] = []  # (filepath, speaker_label)
        self.speaker_to_label: Dict[str, int] = {}
        self.label_to_files: Dict[int, List[str]] = defaultdict(list)

        self._scan_files()

    def _scan_files(self):
        """Walk the directory tree and index all valid WAV files."""
        speaker_dirs = sorted([
            d for d in self.data_root.iterdir() if d.is_dir()
        ])

        for idx, speaker_dir in enumerate(speaker_dirs):
            speaker_id = speaker_dir.name
            self.speaker_to_label[speaker_id] = idx

            # Walk through B/ and D/ subdirectories
            for time_dir in speaker_dir.iterdir():
                if not time_dir.is_dir():
                    continue
                for wav_file in sorted(time_dir.glob("*.wav")):
                    self.samples.append((str(wav_file), idx))
                    self.label_to_files[idx].append(str(wav_file))

        print(f"  Found {len(self.samples)} files from "
              f"{len(self.speaker_to_label)} speakers in {self.data_root}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        filepath, label = self.samples[index]

        # Load audio
        waveform = load_audio(filepath, target_sr=self.data_cfg.sample_rate)

        # Quality gate: if silent, return zeros (will be rare after filtering)
        rms = compute_rms(waveform)
        if rms < self.data_cfg.rms_silent_threshold:
            waveform = torch.zeros(self.data_cfg.clip_samples)

        # Center crop or pad to fixed length
        waveform = center_crop_or_pad(waveform, self.data_cfg.clip_samples)

        # Waveform augmentation
        if self.augment and self.wave_aug is not None:
            waveform = self.wave_aug(waveform)

        # Extract fbank features
        fbank = extract_fbank(
            waveform,
            sample_rate=self.data_cfg.sample_rate,
            n_mels=self.feat_cfg.n_fbank,
            n_fft=self.feat_cfg.n_fft,
            win_length=self.feat_cfg.win_length,
            hop_length=self.feat_cfg.hop_length,
        )

        # Fbank augmentation (SpecAugment-style)
        if self.augment and self.fbank_aug is not None:
            fbank = self.fbank_aug(fbank)

        return fbank, label

    @property
    def num_speakers(self) -> int:
        return len(self.speaker_to_label)


# ---------------------------------------------------------------------------
# GE2E Batch Sampler (module-level for pickling)
# ---------------------------------------------------------------------------

class GE2EBatchSampler(Sampler):
    """
    Yields list of dataset indices forming (N speakers x M utterances) batches.

    For each batch:
      1. Randomly sample N speakers.
      2. For each speaker, randomly sample M utterance indices.
         (with replacement if the speaker has fewer than M files)
    """

    def __init__(
        self,
        label_to_indices: Dict[int, List[int]],
        speakers_per_batch: int,
        utterances_per_speaker: int,
        num_batches: Optional[int] = None,
    ):
        self.label_to_indices = label_to_indices
        self.N = speakers_per_batch
        self.M = utterances_per_speaker
        self.speaker_labels = [
            lbl for lbl, idxs in self.label_to_indices.items()
            if len(idxs) >= 1
        ]
        if num_batches is None:
            self.num_batches = max(1, len(self.speaker_labels) // self.N)
        else:
            self.num_batches = num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            speakers = random.sample(
                self.speaker_labels,
                min(self.N, len(self.speaker_labels))
            )
            batch = []
            for spk in speakers:
                idxs = self.label_to_indices[spk]
                if len(idxs) >= self.M:
                    chosen = random.sample(idxs, self.M)
                else:
                    chosen = random.choices(idxs, k=self.M)
                batch.extend(chosen)
            yield batch

    def __len__(self):
        return self.num_batches


# ---------------------------------------------------------------------------
# Builder function
# ---------------------------------------------------------------------------

def build_ge2e_loader(
    data_root: str,
    split: str,
    data_config,
    feature_config,
    ge2e_config,
    augment_config=None,
    augment: bool = False,
    num_workers: int = 4,
):
    """
    Build a DataLoader that yields GE2E-structured batches.

    Returns:
        loader: DataLoader
        dataset_info: dict with speaker counts, file counts, etc.
    """
    # Build the indexed dataset (scans the directory internally)
    dataset = CryCelebDataset(
        data_root=data_root,
        split=split,
        data_config=data_config,
        feature_config=feature_config,
        augment_config=augment_config,
        augment=augment,
    )

    # Build label -> dataset-index mapping
    label_to_dataset_idx = defaultdict(list)
    for i, (_, lbl) in enumerate(dataset.samples):
        label_to_dataset_idx[lbl].append(i)

    sampler = GE2EBatchSampler(
        label_to_indices=dict(label_to_dataset_idx),
        speakers_per_batch=ge2e_config.speakers_per_batch,
        utterances_per_speaker=ge2e_config.utterances_per_speaker,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=ge2e_collate_fn,  # module-level function — picklable
        persistent_workers=num_workers > 0,
    )

    info = {
        "num_speakers": dataset.num_speakers,
        "num_files": len(dataset),
        "num_batches": len(sampler),
    }
    return loader, info
