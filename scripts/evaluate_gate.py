#!/usr/bin/env python3
"""
Evaluate InfantCryGate: ROC curve, precision-recall, aggressiveness sweep.

Usage:
    python scripts/evaluate_gate.py \\
        --backbone checkpoints/frozen_backbone.pt \\
        --gate checkpoints/gate/gate.pt \\
        --test_embeddings test_cry_embs.npz \\
        [--num_noise 2000] \\
        [--output_dir evaluation/gate] \\
        [--device cuda]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, precision_recall_curve, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import ModelConfig
from configs.gate_config import GateConfig
from models.ecapa_tdnn import ECAPATDNN
from models.infant_cry_gate import InfantCryGate
from data.synthetic_noise import generate_noise_waveforms
from training.gate_trainer import embed_waveforms


def load_backbone(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    model_cfg = ModelConfig(**ckpt["config"])
    backbone = ECAPATDNN(model_cfg).to(device)
    backbone.load_state_dict(ckpt["model_state_dict"])
    backbone.eval()
    return backbone, ckpt["feature_config"]


def load_gate(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    raw_cfg = ckpt["gate_config"]
    cfg = GateConfig(**{k: v for k, v in raw_cfg.items() if hasattr(GateConfig, k)})
    cfg.device = device
    gate = InfantCryGate(cfg).to(device)
    gate.load_state_dict(ckpt["gate_state_dict"])
    gate.eval()
    return gate, cfg, ckpt.get("feat_config", {})


@torch.no_grad()
def get_scores(gate, pos_embs: torch.Tensor, neg_embs: torch.Tensor, device: str):
    X = torch.cat([pos_embs, neg_embs], dim=0).to(device)
    y = np.concatenate([np.ones(len(pos_embs)), np.zeros(len(neg_embs))])
    probs = gate(X).cpu().numpy()
    return probs, y


def print_threshold_sweep(probs: np.ndarray, y: np.ndarray):
    print(f"\n{'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FPR':>8}")
    print("-" * 50)
    for thresh in np.arange(0.1, 1.0, 0.1):
        preds = probs >= thresh
        tp = int(((preds == 1) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())
        prec = tp / (tp + fp + 1e-8)
        rec  = tp / (tp + fn + 1e-8)
        f1   = 2 * prec * rec / (prec + rec + 1e-8)
        fpr  = fp / (fp + tn + 1e-8)
        print(f"{thresh:>10.1f} {prec:>10.4f} {rec:>8.4f} {f1:>8.4f} {fpr:>8.4f}")


def plot_and_save(probs: np.ndarray, y: np.ndarray, output_dir: Path):
    fpr, tpr, _ = roc_curve(y, probs)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(y, probs)
    ap = average_precision_score(y, probs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC Curve — InfantCryGate")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(recall, precision, lw=2, label=f"AP = {ap:.4f}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-Recall — InfantCryGate")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    out_file = output_dir / "gate_evaluation.png"
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\nPlots saved to {out_file}")

    return roc_auc, ap


def main():
    p = argparse.ArgumentParser(description="Evaluate InfantCryGate")
    p.add_argument("--backbone", required=True)
    p.add_argument("--gate", required=True)
    p.add_argument("--test_embeddings", required=True, nargs="+",
                   help="Test positive .npz files (CryCeleb test split)")
    p.add_argument("--num_noise", type=int, default=2000,
                   help="Number of synthetic noise negatives for evaluation")
    p.add_argument("--output_dir", default="evaluation/gate")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # --- Load backbone ---
    print(f"\nLoading backbone from {args.backbone}...")
    backbone, feat_config = load_backbone(args.backbone, device)

    # --- Load gate ---
    print(f"Loading gate from {args.gate}...")
    gate, gate_cfg, saved_feat = load_gate(args.gate, device)
    # Prefer feat_config from gate checkpoint if backbone path was different
    if saved_feat:
        feat_config = saved_feat

    # --- Test positives ---
    pos_list = []
    for npz_path in args.test_embeddings:
        data = np.load(npz_path)
        pos_list.append(torch.from_numpy(data["embeddings"].astype(np.float32)))
        print(f"  Loaded {data['embeddings'].shape[0]} positives from {npz_path}")
    pos_embs = torch.cat(pos_list, dim=0)

    # --- Test negatives ---
    print(f"\nGenerating {args.num_noise} noise negatives...")
    noise_wavs = generate_noise_waveforms(
        args.num_noise, gate_cfg.clip_samples, gate_cfg.noise_snr_range
    )
    neg_embs = embed_waveforms(backbone, noise_wavs, feat_config, device)

    print(f"\nEvaluating on {len(pos_embs)} positives + {len(neg_embs)} negatives")

    # --- Scores ---
    probs, y = get_scores(gate, pos_embs, neg_embs, device)

    fpr, tpr, _ = roc_curve(y, probs)
    roc_auc = auc(fpr, tpr)
    ap = average_precision_score(y, probs)

    print(f"\nROC AUC:           {roc_auc:.4f}")
    print(f"Average Precision: {ap:.4f}")

    print_threshold_sweep(probs, y)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_and_save(probs, y, output_dir)

    # Save raw scores
    np.savez(
        output_dir / "gate_scores.npz",
        probs=probs,
        labels=y,
        roc_auc=roc_auc,
        ap=ap,
    )
    print(f"Scores saved to {output_dir}/gate_scores.npz")


if __name__ == "__main__":
    main()
