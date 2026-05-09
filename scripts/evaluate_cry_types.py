#!/usr/bin/env python3
"""
Ground-truth anomaly detection evaluation using Kaggle archive2 cry-type labels.

This script provides real (not simulated) anomaly ground truth:
  - Normal cry baseline: "hungry" recordings
  - Anomalous cries: "belly pain", "discomfort", "cold_hot", "tired", "burping"
  - Non-cry (gate should reject): "laugh", "noise", "silence"

Two evaluations are run:
  1. Gate evaluation — ROC/PR curve for cry vs non-cry discrimination
  2. Anomaly detection — ROC/PR for hungry (normal) vs anomalous cry types,
     with an autoencoder trained on hungry embeddings

Usage:
    python scripts/evaluate_cry_types.py \\
        --backbone checkpoints/frozen_backbone.pt \\
        --gate checkpoints/gate/gate.pt \\
        --archive2_dir "Kaggle and nexus (2335)/Datasets/Kaggle (2335)/archive2 (1313)/Baby Crying Sounds" \\
        [--output_dir evaluation/cry_types] \\
        [--ae_epochs 50] \\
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
from sklearn.metrics import (
    roc_curve, auc, average_precision_score, precision_recall_curve,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.autoencoder_config import AutoencoderConfig
from models.anomaly_detector import InfantAutoencoder
from training.autoencoder_trainer import train_autoencoder, compute_threshold
from data.kaggle_cry_dataset import (
    load_by_category, get_gate_split, get_anomaly_split, is_cry,
)
from scripts.evaluate_continuous import load_backbone, load_gate, embed_and_gate
from scripts.train_autoencoder import extract_infant_embeddings


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_paths(backbone, paths: list, feat_config: dict, device: str) -> torch.Tensor:
    """Embed a flat list of WAV paths through the frozen backbone."""
    return extract_infant_embeddings(backbone, paths, feat_config, device)


def plot_roc_pr(
    labels: np.ndarray,
    scores: np.ndarray,
    title: str,
    output_path: Path,
):
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    precision, recall, _ = precision_recall_curve(labels, scores)
    ap = average_precision_score(labels, scores)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_xlabel("FPR"); axes[0].set_ylabel("TPR")
    axes[0].set_title(f"ROC — {title}")
    axes[0].legend(); axes[0].grid(True, alpha=0.3)

    axes[1].plot(recall, precision, lw=2, label=f"AP = {ap:.4f}")
    axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision")
    axes[1].set_title(f"PR — {title}")
    axes[1].legend(); axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    return roc_auc, ap


def plot_error_distributions(
    normal_errors: np.ndarray,
    anomaly_errors_by_type: dict,
    threshold: float,
    output_path: Path,
):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(normal_errors, bins=40, alpha=0.6, label="hungry (normal)", color="steelblue")
    colors = ["tomato", "orange", "purple", "green", "brown"]
    for (cat, errs), color in zip(anomaly_errors_by_type.items(), colors):
        ax.hist(errs, bins=40, alpha=0.5, label=cat, color=color)
    ax.axvline(threshold, color="black", linestyle="--",
               label=f"Threshold = {threshold:.3f}")
    ax.set_xlabel("Reconstruction Error (L2)")
    ax.set_title("Autoencoder Error Distributions by Cry Type")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Cry-type ground-truth evaluation")
    p.add_argument("--backbone",     required=True)
    p.add_argument("--gate",         required=True)
    p.add_argument("--archive2_dir", required=True,
                   help="Path to 'Baby Crying Sounds' directory (archive2 root)")
    p.add_argument("--output_dir",  default="evaluation/cry_types")
    p.add_argument("--ae_epochs",   type=int, default=50)
    p.add_argument("--ae_percentile", type=float, default=95.0)
    p.add_argument("--gate_threshold", type=float, default=0.5)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load models
    print(f"\nLoading backbone from {args.backbone}...")
    backbone, feat_config = load_backbone(args.backbone, device)
    print(f"Loading gate from {args.gate}...")
    gate, gate_cfg = load_gate(args.gate, device)

    # Load Kaggle archive2 dataset
    print(f"\nLoading Kaggle archive2 from {args.archive2_dir}...")
    by_category = load_by_category(args.archive2_dir)
    for cat, paths in by_category.items():
        print(f"  {cat:15s}: {len(paths):4d} files")

    # -----------------------------------------------------------------------
    # Evaluation 1: Gate — cry vs non-cry discrimination
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Evaluation 1: Gate Classifier (cry vs non-cry)")
    print("="*60)

    cry_paths, non_cry_paths = get_gate_split(by_category)
    print(f"  Cry:     {len(cry_paths)} files")
    print(f"  Non-cry: {len(non_cry_paths)} files")

    print("  Embedding cry files through backbone + gate...")
    cry_embs, cry_gate_scores, _ = embed_and_gate(
        backbone, gate, cry_paths, feat_config, args.gate_threshold, device
    )
    print("  Embedding non-cry files through backbone + gate...")
    non_cry_embs, non_cry_gate_scores, _ = embed_and_gate(
        backbone, gate, non_cry_paths, feat_config, args.gate_threshold, device
    )

    gate_scores = torch.cat([cry_gate_scores, non_cry_gate_scores]).numpy()
    gate_labels = np.array([1] * len(cry_paths) + [0] * len(non_cry_paths))

    gate_roc_auc, gate_ap = plot_roc_pr(
        gate_labels, gate_scores,
        title="InfantCryGate (Kaggle archive2)",
        output_path=output_dir / "gate_roc_pr.png",
    )
    print(f"\n  Gate ROC AUC: {gate_roc_auc:.4f}")
    print(f"  Gate AP:      {gate_ap:.4f}")

    # Threshold sweep
    print(f"\n  {'Threshold':>10} {'Precision':>10} {'Recall':>8} {'F1':>8} {'FPR':>8}")
    print("  " + "-" * 48)
    for thr in np.arange(0.2, 0.9, 0.1):
        preds = (gate_scores >= thr).astype(int)
        tp = int(((preds == 1) & (gate_labels == 1)).sum())
        fp = int(((preds == 1) & (gate_labels == 0)).sum())
        fn = int(((preds == 0) & (gate_labels == 1)).sum())
        tn = int(((preds == 0) & (gate_labels == 0)).sum())
        pr  = tp / (tp + fp + 1e-8)
        rec = tp / (tp + fn + 1e-8)
        f1  = 2 * pr * rec / (pr + rec + 1e-8)
        fpr = fp / (fp + tn + 1e-8)
        print(f"  {thr:>10.1f} {pr:>10.4f} {rec:>8.4f} {f1:>8.4f} {fpr:>8.4f}")

    # -----------------------------------------------------------------------
    # Evaluation 2: Anomaly detection — hungry (normal) vs other cry types
    # -----------------------------------------------------------------------
    print("\n" + "="*60)
    print("Evaluation 2: Anomaly Detection (hungry=normal, others=anomalous)")
    print("="*60)

    normal_paths, anomalous_paths = get_anomaly_split(by_category)
    print(f"  Normal (hungry):  {len(normal_paths)} files")
    print(f"  Anomalous:        {len(anomalous_paths)} files")

    # Embed all normal (hungry) cries
    print("  Embedding normal (hungry) cries...")
    normal_embs = embed_paths(backbone, normal_paths, feat_config, device)

    # Train autoencoder on normal cries
    ae_cfg = AutoencoderConfig(
        device=device,
        epochs=args.ae_epochs,
        min_samples=5,
        anomaly_percentile=args.ae_percentile,
    )
    print(f"  Training autoencoder on {len(normal_embs)} normal embeddings ({ae_cfg.epochs} epochs)...")
    ae_model = InfantAutoencoder(ae_cfg)
    stats = train_autoencoder(ae_model, normal_embs, ae_cfg, verbose=True)
    threshold = compute_threshold(ae_model, normal_embs, ae_cfg.anomaly_percentile, device)
    ae_model = ae_model.to(device)
    ae_model.eval()
    print(f"  Train MSE: {stats['final_train_loss']:.5f} | Threshold (95th pct): {threshold:.4f}")

    # Reconstruction errors
    with torch.no_grad():
        normal_errors = ae_model.reconstruction_error(normal_embs.to(device)).cpu().numpy()

    # Per-type anomaly errors
    anomaly_errors_by_type = {}
    all_anomalous_errors = []
    for cat, paths in by_category.items():
        from data.kaggle_cry_dataset import is_anomalous
        if not is_anomalous(cat):
            continue
        print(f"  Embedding {cat} ({len(paths)} files)...")
        embs = embed_paths(backbone, paths, feat_config, device)
        with torch.no_grad():
            errs = ae_model.reconstruction_error(embs.to(device)).cpu().numpy()
        anomaly_errors_by_type[cat] = errs
        all_anomalous_errors.append(errs)

    anomalous_errors = np.concatenate(all_anomalous_errors)
    all_errors = np.concatenate([normal_errors, anomalous_errors])
    ae_labels  = np.array([0] * len(normal_errors) + [1] * len(anomalous_errors))

    ae_roc_auc, ae_ap = plot_roc_pr(
        ae_labels, all_errors,
        title="Anomaly Detection (hungry=normal vs other cry types)",
        output_path=output_dir / "anomaly_roc_pr.png",
    )
    print(f"\n  Anomaly detection ROC AUC: {ae_roc_auc:.4f}")
    print(f"  Anomaly detection AP:      {ae_ap:.4f}")

    # Per-type detection rate at threshold
    print(f"\n  Detection rate at threshold ({threshold:.3f}) per cry type:")
    n_correct = int((normal_errors > threshold).sum())
    print(f"  {'hungry (normal)':20s}: {n_correct}/{len(normal_errors)} false positives "
          f"({n_correct/len(normal_errors)*100:.1f}% FPR)")
    for cat, errs in anomaly_errors_by_type.items():
        detected = int((errs > threshold).sum())
        print(f"  {cat:20s}: {detected}/{len(errs)} detected "
              f"({detected/len(errs)*100:.1f}% recall)")

    # Error distribution plot
    plot_error_distributions(
        normal_errors, anomaly_errors_by_type, threshold,
        output_dir / "error_distributions.png",
    )

    print(f"\nAll plots saved to {output_dir}/")

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"  Gate ROC AUC (cry vs non-cry):      {gate_roc_auc:.4f}")
    print(f"  Gate AP:                            {gate_ap:.4f}")
    print(f"  Anomaly AUC (hungry vs other):      {ae_roc_auc:.4f}")
    print(f"  Anomaly AP:                         {ae_ap:.4f}")


if __name__ == "__main__":
    main()
