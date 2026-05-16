#!/usr/bin/env python3
"""
ICLAS Stage 1 — Train ECAPA-TDNN backbone with GE2E loss.

Usage (CryCeleb, default):
    python train_backbone.py [--data_root PATH] [--epochs N] [--device DEVICE]

Usage (OSF EnesBabyCries):
    python train_backbone.py --dataset osf --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" \\
        [--epochs N] [--device DEVICE]

This script:
  1. Loads the dataset (CryCeleb2023 or OSF) and splits into train / val
  2. Builds GE2E-structured batches (N speakers × M utterances)
  3. Trains an ECAPA-TDNN to produce 192-d cry embeddings
  4. Evaluates speaker verification EER on val every 5 epochs
  5. Saves checkpoints and the frozen backbone
"""

import argparse
import sys
import torch

from configs.config import Config
from data.dataset import build_ge2e_loader
from data.osf_dataset import build_osf_ge2e_loader, split_infants_for_backbone
from models.ecapa_tdnn import ECAPATDNN
from training.ge2e_loss import GE2ELossVectorized
from training.trainer import train
from evaluation.eer import evaluate_test
from utils.helpers import set_seed, count_parameters, format_params


def parse_args():
    parser = argparse.ArgumentParser(description="ICLAS Stage 1: ECAPA-TDNN Training")
    parser.add_argument("--dataset", choices=["cryceleb", "osf"], default="cryceleb",
                        help="Dataset to use for backbone training (default: cryceleb)")
    # CryCeleb arguments
    parser.add_argument("--data_root", type=str, default=None,
                        help="Path to CryCeleb2023 audio root (used when --dataset cryceleb)")
    # OSF arguments
    parser.add_argument("--osf_dir", type=str, default=None,
                        help="Path to flat OSF WAV directory "
                             "(e.g. 'OSF Dataset/audio_EnesBabyCries1A_bouts'). "
                             "Used when --dataset osf.")
    parser.add_argument("--osf_split_seed", type=int, default=42,
                        help="Random seed for OSF infant train/val split")
    # Common arguments
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--speakers_per_batch", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--run_test", action="store_true",
                        help="Run final evaluation on held-out test infants after training")
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config()

    # Override config from CLI
    if args.data_root:
        config.data.data_root = args.data_root
    if args.osf_dir:
        config.osf.bouts_dir = args.osf_dir
        config.osf.cries_dir = args.osf_dir
    if args.epochs:
        config.train.epochs = args.epochs
    if args.lr:
        config.train.lr = args.lr
    if args.speakers_per_batch:
        config.ge2e.speakers_per_batch = args.speakers_per_batch
    if args.device:
        config.train.device = args.device
    if args.seed:
        config.train.seed = args.seed
    if args.checkpoint_dir:
        config.train.checkpoint_dir = args.checkpoint_dir

    # Auto-detect device
    if not torch.cuda.is_available() and config.train.device == "cuda":
        print("CUDA not available, falling back to CPU")
        config.train.device = "cpu"
        config.train.use_amp = False

    # Seed
    set_seed(config.train.seed)

    print("=" * 60)
    print("ICLAS Stage 1 — ECAPA-TDNN Backbone")
    print("=" * 60)
    print(f"Dataset:       {args.dataset.upper()}")
    if args.dataset == "osf":
        print(f"OSF dir:       {config.osf.active_dir}")
    else:
        print(f"Data root:     {config.data.data_root}")
    print(f"Device:        {config.train.device}")
    if config.train.device == "cuda":
        print(f"GPU:           {torch.cuda.get_device_name(0)}")
        print(f"VRAM:          {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # Build data loaders
    if args.dataset == "osf":
        osf_dir = config.osf.active_dir
        train_ids, val_ids, test_ids = split_infants_for_backbone(
            osf_dir, seed=args.osf_split_seed
        )
        print(f"  Train: {len(train_ids)} infants | Val: {len(val_ids)} | Test: {len(test_ids)}")

        # Proxy DataConfig for OSF (shares audio params with CryCeleb config)
        config.data.sample_rate        = config.osf.sample_rate
        config.data.clip_samples       = config.osf.clip_samples
        config.data.rms_silent_threshold = config.osf.rms_silent_threshold
        config.data.num_workers        = config.osf.num_workers

        print("\nBuilding OSF training data loader...")
        train_loader, train_info = build_osf_ge2e_loader(
            data_dir=osf_dir,
            infant_ids=train_ids,
            data_config=config.data,
            feature_config=config.features,
            ge2e_config=config.ge2e,
            augment_config=config.augment,
            augment=True,
            num_workers=config.data.num_workers,
        )

        print("\nBuilding OSF validation data loader...")
        val_loader, val_info = build_osf_ge2e_loader(
            data_dir=osf_dir,
            infant_ids=val_ids,
            data_config=config.data,
            feature_config=config.features,
            ge2e_config=config.ge2e,
            augment_config=None,
            augment=False,
            num_workers=config.data.num_workers,
        )
    else:
        print("Building training data loader...")
        train_loader, train_info = build_ge2e_loader(
            data_root=config.data.data_root,
            split=config.data.train_split,
            data_config=config.data,
            feature_config=config.features,
            ge2e_config=config.ge2e,
            augment_config=config.augment,
            augment=True,
            num_workers=config.data.num_workers,
        )

        print("\nBuilding validation data loader...")
        val_loader, val_info = build_ge2e_loader(
            data_root=config.data.data_root,
            split=config.data.val_split,
            data_config=config.data,
            feature_config=config.features,
            ge2e_config=config.ge2e,
            augment_config=None,
            augment=False,
            num_workers=config.data.num_workers,
        )

    # Build model
    print("\nBuilding ECAPA-TDNN model...")
    model = ECAPATDNN(config.model).to(config.train.device)
    n_params = count_parameters(model)
    print(f"  Parameters: {format_params(n_params)} ({n_params:,})")
    print(f"  Embedding dim: {config.model.emb_dim}")
    print(f"  Channels: {config.model.channels}")

    # Build loss
    criterion = GE2ELossVectorized(
        init_w=config.ge2e.init_w,
        init_b=config.ge2e.init_b,
    ).to(config.train.device)

    # Train
    best_eer = train(model, criterion, train_loader, val_loader, config)

    # Final test evaluation (CryCeleb only — OSF test split uses evaluate_continuous.py)
    if args.run_test and args.dataset == "cryceleb":
        print("\n" + "=" * 60)
        print("Final Test Evaluation")
        print("=" * 60)

        ckpt_path = f"{config.train.checkpoint_dir}/best.pt"
        ckpt = torch.load(ckpt_path, map_location=config.train.device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded best checkpoint (epoch {ckpt['epoch']}, val EER: {ckpt['eer']*100:.2f}%)")

        test_eer = evaluate_test(
            model, config.data, config.features, config.eval,
            device=config.train.device,
        )
        print(f"  Test EER: {test_eer*100:.2f}%")
    elif args.run_test and args.dataset == "osf":
        print("\n(OSF longitudinal test evaluation → run scripts/evaluate_continuous.py --dataset osf)")

    # Export frozen backbone
    print("\nExporting frozen backbone...")
    model.eval()
    backbone_state = {
        "model_state_dict": model.state_dict(),
        "config": {
            "input_dim": config.model.input_dim,
            "channels": config.model.channels,
            "emb_dim": config.model.emb_dim,
            "scale": config.model.scale,
            "attention_dim": config.model.attention_dim,
        },
        "feature_config": {
            "n_fbank": config.features.n_fbank,
            "n_fft": config.features.n_fft,
            "win_length": config.features.win_length,
            "hop_length": config.features.hop_length,
            "sample_rate": config.data.sample_rate,
        },
    }
    export_path = f"{config.train.checkpoint_dir}/frozen_backbone.pt"
    torch.save(backbone_state, export_path)
    print(f"  Saved to {export_path}")
    print("  This backbone is now frozen — do not update weights during deployment.")

    print("\nDone.")


if __name__ == "__main__":
    main()
