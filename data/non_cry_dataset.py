"""
Load ICSD non-cry audio segments (e.g. Snoring) as waveform tensors.

These serve as hard negative examples for the gate classifier — real acoustic
recordings that are clearly not infant cries.
"""

from pathlib import Path
from typing import List, Optional

import pandas as pd
import torch

from audio import load_audio, center_crop_or_pad


class ICSDNonCryDataset:
    """
    Loads unique non-cry files from the ICSD dataset's synth_strong split.

    The synth strong metadata contains both Infantcry and Snoring events.
    We keep only files labelled exclusively as non-Infantcry (e.g. Snoring).

    Args:
        icsd_root:    path to the ICSD dataset root (contains audio/ and metadata/)
        split:        'train', 'validation', or 'test'
        target_sr:    resample all audio to this rate
        clip_samples: pad/crop waveforms to this length
    """

    def __init__(
        self,
        icsd_root: str,
        split: str = "train",
        target_sr: int = 16_000,
        clip_samples: int = 48_000,
    ):
        self.target_sr = target_sr
        self.clip_samples = clip_samples

        root = Path(icsd_root)

        # Metadata and audio subdirectory naming convention
        if split == "train":
            meta_name = "synth_strong_train.tsv"
            audio_subdir = "synth_strong_train"
        elif split == "test":
            meta_name = "synth_strong_test.tsv"
            audio_subdir = "synth_strong_test"
        else:
            # validation uses the same tsv naming pattern
            meta_name = f"synth_strong_{split}.tsv"
            audio_subdir = f"synth_strong_{split}"

        meta_path = root / "metadata" / split / meta_name
        self.audio_dir = root / "audio" / split / audio_subdir

        df = pd.read_csv(meta_path, sep="\t")

        # Files that appear under any Infantcry event
        cry_files = set(df[df["event_label"] == "Infantcry"]["filename"])
        # Unique non-cry files (Snoring, etc.) with no Infantcry overlap
        non_cry_df = df[df["event_label"] != "Infantcry"].copy()
        non_cry_files = set(non_cry_df["filename"]) - cry_files

        self.filenames: List[str] = sorted(non_cry_files)

    def __len__(self) -> int:
        return len(self.filenames)

    def get_waveform(self, idx: int) -> torch.Tensor:
        path = self.audio_dir / self.filenames[idx]
        waveform = load_audio(str(path), target_sr=self.target_sr)
        return center_crop_or_pad(waveform, self.clip_samples)

    def get_all_waveforms(self, max_samples: Optional[int] = None) -> torch.Tensor:
        """
        Load all (or up to max_samples) non-cry waveforms into a tensor.

        Returns:
            (N, clip_samples) float32 tensor
        """
        n = len(self) if max_samples is None else min(len(self), max_samples)
        return torch.stack([self.get_waveform(i) for i in range(n)])
