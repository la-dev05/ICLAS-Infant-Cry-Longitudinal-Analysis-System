#!/usr/bin/env python3
"""
Train per-infant bottleneck autoencoders for anomaly detection.

For each infant, embeddings are extracted from their baseline recordings using
the frozen backbone, and a personal autoencoder is trained on those embeddings.
A percentile-based anomaly threshold is computed and saved with each model.

Usage (CryCeleb, default):
    python scripts/train_autoencoder.py \\
        --backbone checkpoints/frozen_backbone.pt \\
        --data_dir "CryCeleb dataset (26k)/audio" \\
        --splits train dev \\
        --output_dir checkpoints/autoencoders \\
        [--min_samples 10] [--epochs 50] [--percentile 95] [--device cuda]

Usage (OSF EnesBabyCries):
    python scripts/train_autoencoder.py \\
        --dataset osf \\
        --backbone checkpoints/frozen_backbone.pt \\
        --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" \\
        --output_dir checkpoints/autoencoders \\
        [--osf_baseline_sessions 1] \\
        [--min_samples 5] [--epochs 50] [--percentile 95] [--device cuda]

OSF note: --osf_baseline_sessions controls which recording sessions define each
infant's normal baseline (default: session 1, the 15-days post-birth session).
Sessions 2-4 are reserved for longitudinal monitoring evaluation.
"""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import ModelConfig
from configs.autoencoder_config import AutoencoderConfig
from models.ecapa_tdnn import ECAPATDNN
from models.anomaly_detector import InfantAutoencoder
from training.gate_trainer import embed_waveforms      # reuse backbone embedding util
from training.autoencoder_trainer import (
    train_autoencoder,
    compute_threshold,
    InfantModelManager,
)
from audio import load_audio, center_crop_or_pad, extract_fbank
from data.osf_dataset import collect_osf_infant_files_flat


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_backbone(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    model_cfg = ModelConfig(**ckpt["config"])
    backbone = ECAPATDNN(model_cfg).to(device)
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.eval()
    return backbone, ckpt["feature_config"]


def collect_infant_files(data_dir: str, splits: list) -> dict:
    """
    Walk the CryCeleb directory and return {infant_id: [wav_path, ...]} mapping.

    Each split may have different infant IDs; infants across splits are merged
    under the same key so all their recordings are pooled for training.
    """
    root = Path(data_dir)
    infant_files = defaultdict(list)

    for split in splits:
        split_dir = root / split
        if not split_dir.exists():
            print(f"  Warning: split directory not found: {split_dir}")
            continue
        for speaker_dir in sorted(split_dir.iterdir()):
            if not speaker_dir.is_dir():
                continue
            infant_id = speaker_dir.name
            for rec_dir in speaker_dir.iterdir():
                if not rec_dir.is_dir():
                    continue
                for wav in sorted(rec_dir.glob("*.wav")):
                    infant_files[infant_id].append(str(wav))

    return dict(infant_files)


@torch.no_grad()
def extract_infant_embeddings(
    backbone,
    wav_paths: list,
    feat_config: dict,
    device: str,
    batch_size: int = 64,
) -> torch.Tensor:
    """Load WAV files, extract fbanks, embed with frozen backbone."""
    backbone.eval()
    sr = feat_config["sample_rate"]
    clip_samples = sr * 3   # 3-second clips (matches backbone training)

    all_embs = []
    for i in range(0, len(wav_paths), batch_size):
        batch_paths = wav_paths[i : i + batch_size]
        fbanks = []
        for path in batch_paths:
            waveform = load_audio(path, target_sr=sr)
            waveform = center_crop_or_pad(waveform, clip_samples)
            fb = extract_fbank(
                waveform,
                sample_rate=sr,
                n_mels=feat_config["n_fbank"],
                n_fft=feat_config["n_fft"],
                win_length=feat_config["win_length"],
                hop_length=feat_config["hop_length"],
            )
            fbanks.append(fb)
        fbanks = torch.stack(fbanks).to(device)
        embs = backbone(fbanks, normalize=True).cpu()
        all_embs.append(embs)

    return torch.cat(all_embs, dim=0)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Train per-infant autoencoders")
    p.add_argument("--dataset", choices=["cryceleb", "osf"], default="cryceleb",
                   help="Dataset source (default: cryceleb)")
    # CryCeleb
    p.add_argument("--data_dir", default=None,
                   help="CryCeleb audio root (contains train/, dev/, test/)")
    p.add_argument("--splits", nargs="+", default=["train", "dev"],
                   help="CryCeleb splits to pool for baseline (default: train dev)")
    # OSF
    p.add_argument("--osf_dir", default=None,
                   help="Flat OSF WAV directory (e.g. audio_EnesBabyCries1A_bouts)")
    p.add_argument("--osf_baseline_sessions", nargs="+", type=int, default=[1],
                   help="OSF session numbers used as each infant's baseline "
                        "(default: 1 = 15-days post-birth). Sessions 2-4 are "
                        "reserved for longitudinal monitoring.")
    # Common
    p.add_argument("--backbone", required=True, help="Path to frozen_backbone.pt")
    p.add_argument("--output_dir", default="checkpoints/autoencoders",
                   help="Root directory for per-infant model checkpoints")
    p.add_argument("--min_samples", type=int, default=None,
                   help="Minimum recordings required (default: 10 for CryCeleb, 5 for OSF)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--percentile", type=float, default=95.0,
                   help="Percentile of training errors used as anomaly threshold")
    p.add_argument("--device", default="cuda")
    p.add_argument("--skip_existing", action="store_true",
                   help="Skip infants that already have a saved model")
    p.add_argument("--max_infants", type=int, default=None,
                   help="Cap number of infants (for quick testing)")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Default min_samples depends on dataset
    min_samples = args.min_samples
    if min_samples is None:
        min_samples = 5 if args.dataset == "osf" else 10

    # Backbone
    print(f"\nLoading backbone from {args.backbone}...")
    backbone, feat_config = load_backbone(args.backbone, device)
    print(f"  Loaded")

    # Config
    cfg = AutoencoderConfig(
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        min_samples=min_samples,
        anomaly_percentile=args.percentile,
        checkpoint_dir=args.output_dir,
    )

    manager = InfantModelManager(args.output_dir)

    # Collect per-infant file lists
    if args.dataset == "osf":
        osf_dir = args.osf_dir
        if not osf_dir:
            print("ERROR: --osf_dir is required when --dataset osf")
            sys.exit(1)
        sessions = args.osf_baseline_sessions
        print(
            f"\nScanning OSF directory {osf_dir} "
            f"(baseline sessions: {sessions})..."
        )
        infant_files = collect_osf_infant_files_flat(osf_dir, sessions=sessions)
        print(
            f"  Found {len(infant_files)} infants "
            f"(using session(s) {sessions} as baseline — "
            f"sessions 2-4 reserved for monitoring)"
        )
    else:
        if not args.data_dir:
            print("ERROR: --data_dir is required when --dataset cryceleb")
            sys.exit(1)
        print(f"\nScanning {args.data_dir} (splits: {args.splits})...")
        infant_files = collect_infant_files(args.data_dir, args.splits)
        print(f"  Found {len(infant_files)} infants")

    # Filter by min_samples
    eligible = {k: v for k, v in infant_files.items() if len(v) >= cfg.min_samples}
    skipped_few = len(infant_files) - len(eligible)
    print(f"  Eligible (>= {cfg.min_samples} recordings): {len(eligible)}")
    if skipped_few:
        print(f"  Skipped (too few recordings): {skipped_few}")

    if args.max_infants:
        infant_ids = sorted(eligible.keys())[: args.max_infants]
    else:
        infant_ids = sorted(eligible.keys())

    # Training loop
    print(f"\nTraining autoencoders for {len(infant_ids)} infants...\n")
    trained, skipped_existing, failed = 0, 0, 0
    t_start = time.time()

    for idx, infant_id in enumerate(infant_ids, 1):
        if args.skip_existing and manager.exists(infant_id):
            skipped_existing += 1
            continue

        wav_paths = eligible[infant_id]
        n_recs = len(wav_paths)
        prefix = f"[{idx:4d}/{len(infant_ids)}] {infant_id} ({n_recs} recs)"

        try:
            # Extract embeddings
            embs = extract_infant_embeddings(backbone, wav_paths, feat_config, device)

            # Train
            model = InfantAutoencoder(cfg)
            stats = train_autoencoder(model, embs, cfg, verbose=False)

            # Threshold
            threshold = compute_threshold(model, embs, cfg.anomaly_percentile, device)

            # Save
            manager.save(infant_id, model, threshold, cfg, train_stats=stats)

            print(
                f"{prefix} | "
                f"train_loss={stats['final_train_loss']:.5f} | "
                f"threshold={threshold:.4f}"
            )
            trained += 1

        except Exception as e:
            print(f"{prefix} | ERROR: {e}")
            failed += 1

    elapsed = time.time() - t_start
    print(f"\n{'='*60}")
    print(f"Done in {elapsed:.1f}s")
    print(f"  Trained:          {trained}")
    print(f"  Skipped existing: {skipped_existing}")
    print(f"  Failed:           {failed}")
    print(f"  Models saved to:  {args.output_dir}")


if __name__ == "__main__":
    main()
