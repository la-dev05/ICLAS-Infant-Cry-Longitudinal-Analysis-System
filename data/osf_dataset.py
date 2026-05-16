"""
OSF EnesBabyCries dataset (Lockhart-Bouron et al.)

Filename format (1A bouts — full crying bouts):
    {InfantID}_{Sex}_{Session}_{ParentLabel}_{AgreedLabel}_{Date}_{Time}.wav

Filename format (1B cries — individual cries, subset of infants):
    {InfantID}_{Sex}_{Session}_{ParentLabel}_{AgreedLabel}_{Date}_{Time}_{Start}-{End}.wav

Sessions:
    1 = 15 days post-birth
    2 = 1.5 months
    3 = 2.5 months
    4 = 3.5 months

Agreed label column canonical mapping:
    F, Fa  -> hunger
    I, IS  -> discomfort
    J, S   -> cry  (generic / unclassified)
    N      -> unknown
"""

import random
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset, Sampler

# Support both direct-run (project root in sys.path) and module-import contexts.
try:
    from audio import load_audio, center_crop_or_pad, compute_rms, extract_fbank
except ImportError:
    from data.audio_compat import load_audio, center_crop_or_pad, compute_rms, extract_fbank

from data.augment import WaveformAugmentor, FbankAugmentor


SESSION_AGES: Dict[int, str] = {
    1: "15 days",
    2: "1.5 months",
    3: "2.5 months",
    4: "3.5 months",
}

# Map raw agreed-label tokens to three canonical cry categories.
AGREED_LABEL_MAP: Dict[str, str] = {
    "F":  "hunger",
    "Fa": "hunger",
    "I":  "discomfort",
    "IS": "discomfort",
    "DI": "discomfort",
    "IF": "discomfort",
    "J":  "cry",
    "S":  "cry",
    "JS": "cry",
    "JFa": "cry",
    "SD": "cry",
    "SF": "cry",
    "N":  "unknown",
    "NR": "unknown",
    "R":  "unknown",
    "TI": "unknown",
    "E":  "unknown",
    "D":  "unknown",
}


@dataclass
class OSFCryFile:
    """Parsed metadata from a single OSF WAV filename."""
    path: str
    infant_id: str
    sex: str
    session: int           # 1..4
    parent_label: str
    agreed_label: str
    canonical_label: str   # hunger | discomfort | cry | unknown
    date: str
    time: str
    is_segmented: bool     # True for 1B (has sample-offset suffix)


def parse_osf_filename(path: Path) -> Optional[OSFCryFile]:
    """
    Parse an OSF cry filename into structured metadata.
    Returns None if the filename does not match the expected pattern.
    Works for both 1A bouts and 1B segmented cries.
    """
    stem = path.stem
    parts = stem.split("_")
    if len(parts) < 7:
        return None

    try:
        infant_id  = parts[0]
        sex        = parts[1]
        session    = int(parts[2])
        parent_lbl = parts[3]
        agreed_lbl = parts[4]
        date       = parts[5]
        time_part  = parts[6]
    except (ValueError, IndexError):
        return None

    # 1B filenames have a sample-offset field at index 7: "{start}-{end}"
    is_segmented = len(parts) > 7 and "-" in parts[7]

    canonical = AGREED_LABEL_MAP.get(agreed_lbl, "unknown")

    return OSFCryFile(
        path=str(path),
        infant_id=infant_id,
        sex=sex,
        session=session,
        parent_label=parent_lbl,
        agreed_label=agreed_lbl,
        canonical_label=canonical,
        date=date,
        time=time_part,
        is_segmented=is_segmented,
    )


# ---------------------------------------------------------------------------
# Directory scanning
# ---------------------------------------------------------------------------

def collect_osf_files(
    data_dir: str,
    sessions: Optional[List[int]] = None,
    labels: Optional[List[str]] = None,
) -> Dict[str, Dict[int, List[OSFCryFile]]]:
    """
    Scan a flat OSF audio directory and return structured metadata.

    Args:
        data_dir: Path to the flat WAV directory (e.g. audio_EnesBabyCries1A_bouts
                  or audio_EnesBabyCries1B_cries/00_pooled_separate).
        sessions: If set, keep only these session numbers.
        labels:   If set, keep only these canonical labels
                  ('hunger', 'discomfort', 'cry', 'unknown').

    Returns:
        {infant_id: {session_int: [OSFCryFile, ...]}}
    """
    root = Path(data_dir)
    wav_files = sorted(root.glob("*.wav"))

    result: Dict[str, Dict[int, List[OSFCryFile]]] = defaultdict(lambda: defaultdict(list))
    skipped = 0

    for wav in wav_files:
        meta = parse_osf_filename(wav)
        if meta is None:
            skipped += 1
            continue
        if sessions is not None and meta.session not in sessions:
            continue
        if labels is not None and meta.canonical_label not in labels:
            continue
        result[meta.infant_id][meta.session].append(meta)

    if skipped:
        print(f"  Warning: {skipped} files had unparseable filenames (skipped)")

    return {k: dict(v) for k, v in result.items()}


# ---------------------------------------------------------------------------
# Train / val / test split helpers
# ---------------------------------------------------------------------------

def get_osf_infant_split(
    infant_ids: List[str],
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Deterministic random split of infant IDs into train / val / test sets.
    With 24 infants: ~17 train, ~3 val, ~4 test.
    """
    ids = sorted(infant_ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n = len(ids)
    n_train = int(n * train_frac)
    n_val   = int(n * val_frac)
    train = ids[:n_train]
    val   = ids[n_train : n_train + n_val]
    test  = ids[n_train + n_val :]
    return train, val, test


def split_infants_for_backbone(
    data_dir: str,
    seed: int = 42,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Scan data_dir, collect all infant IDs, and return a deterministic split.
    """
    structured = collect_osf_files(data_dir)
    all_ids = sorted(structured.keys())
    print(f"  OSF: found {len(all_ids)} infants in {data_dir}")
    return get_osf_infant_split(all_ids, seed=seed)


# ---------------------------------------------------------------------------
# Flat-list helpers used by downstream training scripts
# ---------------------------------------------------------------------------

def collect_osf_infant_files_flat(
    data_dir: str,
    sessions: Optional[List[int]] = None,
    labels: Optional[List[str]] = None,
) -> Dict[str, List[str]]:
    """
    Return {infant_id: [wav_path, ...]} with all specified sessions merged.
    Compatible with the CryCeleb collect_infant_files() interface.
    """
    structured = collect_osf_files(data_dir, sessions=sessions, labels=labels)
    flat: Dict[str, List[str]] = {}
    for infant_id, session_dict in structured.items():
        paths: List[str] = []
        for sess_files in session_dict.values():
            paths.extend(f.path for f in sess_files)
        flat[infant_id] = sorted(paths)
    return flat


def collect_osf_infant_files_by_session(
    data_dir: str,
    labels: Optional[List[str]] = None,
) -> Dict[str, Dict[int, List[str]]]:
    """
    Return {infant_id: {session: [wav_path, ...]}} for longitudinal evaluation.
    Sessions are ordered chronologically (1 = 15 days … 4 = 3.5 months).
    """
    structured = collect_osf_files(data_dir, labels=labels)
    result: Dict[str, Dict[int, List[str]]] = {}
    for infant_id, session_dict in structured.items():
        result[infant_id] = {
            sess: sorted(f.path for f in files)
            for sess, files in sorted(session_dict.items())
        }
    return result


# ---------------------------------------------------------------------------
# GE2E collate (module-level for Windows pickling)
# ---------------------------------------------------------------------------

def osf_ge2e_collate_fn(batch):
    fbanks = torch.stack([item[0] for item in batch], dim=0)
    labels = torch.tensor([item[1] for item in batch], dtype=torch.long)
    return fbanks, labels


# ---------------------------------------------------------------------------
# GE2E-compatible Dataset
# ---------------------------------------------------------------------------

class OSFInfantCryDataset(Dataset):
    """
    OSF EnesBabyCries dataset, compatible with the GE2E training loop.

    Identity label = infant_id. Sessions and cry types are metadata only;
    the contrastive objective is purely infant-identity discrimination.
    """

    def __init__(
        self,
        data_dir: str,
        infant_ids: List[str],
        data_config,
        feature_config,
        augment_config=None,
        augment: bool = False,
        sessions: Optional[List[int]] = None,
        labels: Optional[List[str]] = None,
    ):
        self.data_cfg  = data_config
        self.feat_cfg  = feature_config
        self.augment   = augment

        if augment and augment_config is not None:
            self.wave_aug  = WaveformAugmentor(augment_config)
            self.fbank_aug = FbankAugmentor(augment_config)
        else:
            self.wave_aug  = None
            self.fbank_aug = None

        self.samples: List[Tuple[str, int]] = []
        self.speaker_to_label: Dict[str, int] = {}
        self.label_to_files: Dict[int, List[str]] = defaultdict(list)

        structured = collect_osf_files(data_dir, sessions=sessions, labels=labels)
        infant_set = set(infant_ids)

        for label_idx, infant_id in enumerate(sorted(infant_set)):
            if infant_id not in structured:
                continue
            self.speaker_to_label[infant_id] = label_idx
            for sess_files in structured[infant_id].values():
                for meta in sess_files:
                    self.samples.append((meta.path, label_idx))
                    self.label_to_files[label_idx].append(meta.path)

        print(
            f"  OSFInfantCryDataset: {len(self.samples)} files "
            f"from {len(self.speaker_to_label)} infants"
            + (f" | sessions {sessions}" if sessions else "")
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        filepath, label = self.samples[index]

        waveform = load_audio(filepath, target_sr=self.data_cfg.sample_rate)

        if compute_rms(waveform) < self.data_cfg.rms_silent_threshold:
            waveform = torch.zeros(self.data_cfg.clip_samples)

        waveform = center_crop_or_pad(waveform, self.data_cfg.clip_samples)

        if self.augment and self.wave_aug is not None:
            waveform = self.wave_aug(waveform)

        fbank = extract_fbank(
            waveform,
            sample_rate=self.data_cfg.sample_rate,
            n_mels=self.feat_cfg.n_fbank,
            n_fft=self.feat_cfg.n_fft,
            win_length=self.feat_cfg.win_length,
            hop_length=self.feat_cfg.hop_length,
        )

        if self.augment and self.fbank_aug is not None:
            fbank = self.fbank_aug(fbank)

        return fbank, label

    @property
    def num_speakers(self) -> int:
        return len(self.speaker_to_label)


# ---------------------------------------------------------------------------
# GE2E Batch Sampler (reuses logic from data.dataset; module-level for pickling)
# ---------------------------------------------------------------------------

class OSFGe2eBatchSampler(Sampler):
    """Yields (N speakers × M utterances) batch index lists."""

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
            lbl for lbl, idxs in self.label_to_indices.items() if idxs
        ]
        if num_batches is None:
            self.num_batches = max(1, len(self.speaker_labels) // self.N)
        else:
            self.num_batches = num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            speakers = random.sample(
                self.speaker_labels,
                min(self.N, len(self.speaker_labels)),
            )
            batch = []
            for spk in speakers:
                idxs = self.label_to_indices[spk]
                chosen = (
                    random.sample(idxs, self.M)
                    if len(idxs) >= self.M
                    else random.choices(idxs, k=self.M)
                )
                batch.extend(chosen)
            yield batch

    def __len__(self) -> int:
        return self.num_batches


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------

def build_osf_ge2e_loader(
    data_dir: str,
    infant_ids: List[str],
    data_config,
    feature_config,
    ge2e_config,
    augment_config=None,
    augment: bool = False,
    sessions: Optional[List[int]] = None,
    labels: Optional[List[str]] = None,
    num_workers: int = 4,
):
    """
    Build a DataLoader yielding GE2E-structured batches for the OSF dataset.

    Args:
        data_dir:    Flat directory of OSF WAV files.
        infant_ids:  Subset of infant IDs to include (e.g. train split).
        sessions:    Restrict to these session numbers (None = all).
        labels:      Restrict to these canonical labels (None = all).

    Returns:
        (loader, info_dict)
    """
    dataset = OSFInfantCryDataset(
        data_dir=data_dir,
        infant_ids=infant_ids,
        data_config=data_config,
        feature_config=feature_config,
        augment_config=augment_config,
        augment=augment,
        sessions=sessions,
        labels=labels,
    )

    label_to_dataset_idx: Dict[int, List[int]] = defaultdict(list)
    for i, (_, lbl) in enumerate(dataset.samples):
        label_to_dataset_idx[lbl].append(i)

    sampler = OSFGe2eBatchSampler(
        label_to_indices=dict(label_to_dataset_idx),
        speakers_per_batch=ge2e_config.speakers_per_batch,
        utterances_per_speaker=ge2e_config.utterances_per_speaker,
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=osf_ge2e_collate_fn,
        persistent_workers=num_workers > 0,
    )

    info = {
        "num_speakers": dataset.num_speakers,
        "num_files": len(dataset),
        "num_batches": len(sampler),
    }
    return loader, info
