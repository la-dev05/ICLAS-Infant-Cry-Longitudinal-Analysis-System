"""
Loader for the Kaggle Baby Crying Sounds dataset (archive2).

Directory layout:
    <root>/belly pain/*.wav
    <root>/burping/*.wav
    <root>/cold_hot/*.wav
    <root>/discomfort/*.wav
    <root>/hungry/*.wav
    <root>/laugh/*.wav
    <root>/noise/*.wav
    <root>/silence/*.wav
    <root>/tired/*.wav

Category semantics used in this project:
    - Non-cry (gate should reject):  laugh, noise, silence
    - Normal cry (autoencoder baseline): hungry
    - Anomalous cry (should be detected): belly pain, discomfort, cold_hot, tired, burping
"""

from pathlib import Path
from typing import Dict, List

# Categories and their semantic role
NON_CRY_CATEGORIES  = {"laugh", "noise", "silence"}
NORMAL_CRY_CATEGORY = "hungry"
ANOMALOUS_CRY_CATEGORIES = {"belly pain", "burping", "cold_hot", "discomfort", "tired"}
ALL_CRY_CATEGORIES  = {NORMAL_CRY_CATEGORY} | ANOMALOUS_CRY_CATEGORIES


def is_cry(category: str) -> bool:
    return category in ALL_CRY_CATEGORIES


def is_anomalous(category: str) -> bool:
    """True for cry types that deviate from the 'hungry' baseline."""
    return category in ANOMALOUS_CRY_CATEGORIES


def load_by_category(root: str) -> Dict[str, List[str]]:
    """
    Scan the archive2 root and return {category_name: [wav_path, ...]} for
    every subdirectory that contains audio files.
    """
    root_path = Path(root)
    result = {}
    for subdir in sorted(root_path.iterdir()):
        if not subdir.is_dir():
            continue
        wavs = sorted(subdir.glob("*.wav")) + sorted(subdir.glob("*.ogg"))
        if wavs:
            result[subdir.name] = [str(p) for p in wavs]
    return result


def get_gate_split(by_category: Dict[str, List[str]]):
    """
    Return (cry_paths, non_cry_paths) for gate classifier evaluation.
    """
    cry, non_cry = [], []
    for cat, paths in by_category.items():
        if is_cry(cat):
            cry.extend(paths)
        else:
            non_cry.extend(paths)
    return cry, non_cry


def get_anomaly_split(by_category: Dict[str, List[str]]):
    """
    Return (normal_paths, anomalous_paths) for anomaly detection evaluation.

    Normal = hungry; anomalous = all other cry types.
    Non-cry categories are excluded (assume the gate already filtered them).
    """
    normal, anomalous = [], []
    for cat, paths in by_category.items():
        if cat == NORMAL_CRY_CATEGORY:
            normal.extend(paths)
        elif is_anomalous(cat):
            anomalous.extend(paths)
    return normal, anomalous
