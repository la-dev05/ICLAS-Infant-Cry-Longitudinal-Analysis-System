#!/usr/bin/env python3
"""
ICLAS Stage 1 — Train ECAPA-TDNN backbone with GE2E loss.

Usage:
    python train_backbone.py [--data_root PATH] [--epochs N] [--device DEVICE]

This script:
  1. Loads the CryCeleb2023 dataset (train split for training, dev for validation)
  2. Builds GE2E-structured batches (N speakers × M utterances)
  3. Trains an ECAPA-TDNN to produce 192-d cry embeddings
  4. Evaluates speaker verification EER on dev every 5 epochs
  5. Saves checkpoints and the best model
"""

import argparse
import sys
import torch

from configs.config import Config
from data.dataset import build_ge2e_loader
from models.ecapa_tdnn import ECAPATDNN
from training.ge2e_loss import GE2ELossVectorized
from training.trainer import train
from evaluation.eer import evaluate_test
from utils.helpers import set_seed, count_parameters, format_params


def parse_args():
    parser = argparse.ArgumentParser(description="ICLAS Stage 1: ECAPA-TDNN Training")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Path to CryCeleb2023 audio root")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--speakers_per_batch", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint_dir", type=str, default=None)
    parser.add_argument("--run_test", action="store_true",
                        help="Run final test evaluation after training")
    return parser.parse_args()


def main():
    args = parse_args()
    config = Config()

    # Override config from CLI
    if args.data_root:
        config.data.data_root = args.data_root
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
    print(f"Data root:     {config.data.data_root}")
    print(f"Device:        {config.train.device}")
    if config.train.device == "cuda":
        print(f"GPU:           {torch.cuda.get_device_name(0)}")
        print(f"VRAM:          {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    # Build data loaders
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
    print(f"  Batches per epoch: {train_info['num_batches']}")
    print(f"  Batch size: {config.ge2e.speakers_per_batch} × "
          f"{config.ge2e.utterances_per_speaker} = "
          f"{config.ge2e.speakers_per_batch * config.ge2e.utterances_per_speaker}")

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

    # Final test evaluation
    if args.run_test:
        print("\n" + "=" * 60)
        print("Final Test Evaluation")
        print("=" * 60)

        # Load best checkpoint
        ckpt_path = f"{config.train.checkpoint_dir}/best.pt"
        ckpt = torch.load(ckpt_path, map_location=config.train.device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"  Loaded best checkpoint (epoch {ckpt['epoch']}, val EER: {ckpt['eer']*100:.2f}%)")

        test_eer = evaluate_test(
            model, config.data, config.features, config.eval,
            device=config.train.device,
        )
        print(f"  Test EER: {test_eer*100:.2f}%")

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
