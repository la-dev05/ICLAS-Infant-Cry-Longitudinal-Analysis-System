#!/usr/bin/env python3
"""
ICLAS Stage 1 — Evaluate a saved checkpoint.

Usage:
    python evaluate_checkpoint.py --checkpoint checkpoints/best.pt --data_root "CryCeleb2023(26k)/audio"
    python evaluate_checkpoint.py --checkpoint checkpoints/epoch_60.pt --split test
    python evaluate_checkpoint.py --checkpoint checkpoints/best.pt --split dev --num_pairs 5000
"""

import argparse
import torch

from configs.config import Config, ModelConfig
from models.ecapa_tdnn import ECAPATDNN
from evaluation.eer import evaluate_test, generate_trial_pairs, embed_file, compute_eer
from utils.helpers import count_parameters, format_params

import numpy as np
import torch.nn.functional as F


def main():
    parser = argparse.ArgumentParser(description="Evaluate ECAPA-TDNN checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to .pt checkpoint file")
    parser.add_argument("--data_root", type=str, default=None,
                        help="Path to CryCeleb2023 audio root")
    parser.add_argument("--split", type=str, default="test",
                        choices=["dev", "test"],
                        help="Which split to evaluate on (default: test)")
    parser.add_argument("--num_pairs", type=int, default=2000,
                        help="Number of positive and negative pairs each (default: 2000)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    # Auto-detect device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"

    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=args.device, weights_only=False)

    # Print checkpoint info
    if "epoch" in ckpt:
        print(f"  Epoch: {ckpt['epoch']}")
    if "loss" in ckpt:
        print(f"  Training loss: {ckpt['loss']:.4f}")
    if "eer" in ckpt:
        print(f"  Validation EER (at save time): {ckpt['eer']*100:.2f}%")

    # Build model
    config = Config()
    if args.data_root:
        config.data.data_root = args.data_root

    model = ECAPATDNN(config.model).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n_params = count_parameters(model)
    print(f"  Model: {format_params(n_params)} parameters, {config.model.emb_dim}-d embeddings")

    # Generate trial pairs on the requested split
    print(f"\nEvaluating on {args.split} split ({args.num_pairs} pos + {args.num_pairs} neg pairs)...")

    pairs, labels = generate_trial_pairs(
        data_root=config.data.data_root,
        split=args.split,
        num_positive=args.num_pairs,
        num_negative=args.num_pairs,
    )
    print(f"  Generated {len(pairs)} trial pairs")

    # Compute embeddings and scores
    scores = []
    for i, (path_a, path_b) in enumerate(pairs):
        emb_a = embed_file(model, path_a, config.data, config.features, args.device)
        emb_b = embed_file(model, path_b, config.data, config.features, args.device)
        sim = F.cosine_similarity(emb_a.unsqueeze(0), emb_b.unsqueeze(0)).item()
        scores.append(sim)

        if (i + 1) % 500 == 0:
            print(f"  Processed {i+1}/{len(pairs)} pairs...")

    scores = np.array(scores)
    labels = np.array(labels)

    # Compute EER
    eer = compute_eer(scores, labels)

    # Also compute some additional stats
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]

    print(f"\n{'='*50}")
    print(f"RESULTS — {args.split} split")
    print(f"{'='*50}")
    print(f"  EER:                {eer*100:.2f}%")
    print(f"  Positive scores:    mean={pos_scores.mean():.4f}  std={pos_scores.std():.4f}")
    print(f"  Negative scores:    mean={neg_scores.mean():.4f}  std={neg_scores.std():.4f}")
    print(f"  Score separation:   {pos_scores.mean() - neg_scores.mean():.4f}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()
