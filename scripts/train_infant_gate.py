#!/usr/bin/env python3
"""
Train the InfantCryGate binary classifier.

Workflow:
  1. Load frozen ECAPA-TDNN backbone
  2. Load pre-extracted CryCeleb embeddings as positives (.npz from extract_embeddings.py)
  3. Generate synthetic noise waveforms → embed with backbone (negatives)
  4. Optionally load ICSD non-cry segments → embed (additional negatives)
  5. Train binary MLP gate and save checkpoint

Usage:
    python scripts/train_infant_gate.py \\
        --backbone checkpoints/frozen_backbone.pt \\
        --pos_embeddings train_cry_embs.npz dev_cry_embs.npz \\
        --output checkpoints/gate/gate.pt \\
        [--icsd_root "ICSD Dataset (14448)"] \\
        [--no_icsd] \\
        [--num_noise 5000] \\
        [--epochs 30] \\
        [--device cuda]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import ModelConfig
from configs.gate_config import GateConfig
from models.ecapa_tdnn import ECAPATDNN
from models.infant_cry_gate import InfantCryGate
from data.synthetic_noise import generate_noise_waveforms
from data.non_cry_dataset import ICSDNonCryDataset
from training.gate_trainer import embed_waveforms, train_gate


def parse_args():
    p = argparse.ArgumentParser(description="Train InfantCryGate")
    p.add_argument("--backbone", required=True, help="Path to frozen_backbone.pt")
    p.add_argument("--pos_embeddings", required=True, nargs="+",
                   help="Pre-extracted positive .npz files (CryCeleb train + dev)")
    p.add_argument("--output", default="checkpoints/gate/gate.pt",
                   help="Where to save the trained gate checkpoint")
    p.add_argument("--icsd_root", default="ICSD Dataset (14448)",
                   help="Path to ICSD dataset root")
    p.add_argument("--no_icsd", action="store_true",
                   help="Skip ICSD non-cry negatives (use only synthetic noise)")
    p.add_argument("--num_noise", type=int, default=5000,
                   help="Number of synthetic noise waveforms to generate")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_backbone(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    model_cfg = ModelConfig(**ckpt["config"])
    backbone = ECAPATDNN(model_cfg).to(device)
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.eval()
    feat_config = ckpt["feature_config"]
    return backbone, feat_config, model_cfg


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # --- Backbone ---
    print(f"\nLoading backbone from {args.backbone}...")
    backbone, feat_config, model_cfg = load_backbone(args.backbone, device)
    print(f"  Loaded ({model_cfg.emb_dim}-d embeddings)")

    # --- Gate config ---
    cfg = GateConfig(
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        batch_size=args.batch_size,
        seed=args.seed,
        num_noise_negatives=args.num_noise,
        sample_rate=feat_config["sample_rate"],
    )

    # --- Positives: load pre-extracted CryCeleb embeddings ---
    pos_list = []
    for npz_path in args.pos_embeddings:
        data = np.load(npz_path)
        pos_list.append(torch.from_numpy(data["embeddings"].astype(np.float32)))
        print(f"  Loaded {data['embeddings'].shape[0]} positives from {npz_path}")
    pos_embeddings = torch.cat(pos_list, dim=0)
    print(f"Total positives: {pos_embeddings.shape[0]}")

    # --- Negatives ---
    neg_list = []

    # Synthetic noise
    print(f"\nGenerating {args.num_noise} synthetic noise waveforms...")
    noise_wavs = generate_noise_waveforms(args.num_noise, cfg.clip_samples, cfg.noise_snr_range)
    print("  Embedding noise through backbone...")
    noise_embs = embed_waveforms(backbone, noise_wavs, feat_config, device)
    neg_list.append(noise_embs)
    print(f"  Noise embeddings: {noise_embs.shape}")

    # ICSD non-cry
    if not args.no_icsd:
        try:
            icsd = ICSDNonCryDataset(
                icsd_root=args.icsd_root,
                split="train",
                target_sr=cfg.sample_rate,
                clip_samples=cfg.clip_samples,
            )
            print(f"\nLoading {len(icsd)} ICSD non-cry waveforms...")
            icsd_wavs = icsd.get_all_waveforms()
            print("  Embedding ICSD through backbone...")
            icsd_embs = embed_waveforms(backbone, icsd_wavs, feat_config, device)
            neg_list.append(icsd_embs)
            print(f"  ICSD embeddings: {icsd_embs.shape}")
        except Exception as e:
            print(f"  Warning: Could not load ICSD data ({e}), skipping")

    neg_embeddings = torch.cat(neg_list, dim=0)
    print(f"\nTotal negatives: {neg_embeddings.shape[0]}")
    print(f"Positive/negative ratio: 1:{neg_embeddings.shape[0] / max(pos_embeddings.shape[0], 1):.1f}")

    # --- Train ---
    gate = InfantCryGate(cfg)
    n_params = sum(p.numel() for p in gate.parameters())
    print(f"\nGate parameters: {n_params:,}")
    print(f"Training for {cfg.epochs} epochs...\n")

    stats = train_gate(gate, pos_embeddings, neg_embeddings, cfg)

    # --- Save ---
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "gate_state_dict": gate.state_dict(),
            "gate_config": cfg.__dict__,
            "feat_config": feat_config,
            "stats": {"best_val_auc": stats["best_val_auc"]},
        },
        out_path,
    )
    print(f"\nGate saved to {out_path}")
    print(f"Best val AUC: {stats['best_val_auc']:.4f}")


if __name__ == "__main__":
    main()
