#!/usr/bin/env python3
"""
Evaluate per-infant anomaly detection.

Injects synthetic anomalies into an infant's embedding space and measures
how well the autoencoder distinguishes them from normal cry patterns.
Produces per-infant reconstruction error distributions, ROC/PR curves,
and a summary across all evaluated infants.

Usage:
    python scripts/evaluate_anomaly.py \\
        --backbone checkpoints/frozen_backbone.pt \\
        --autoencoder_dir checkpoints/autoencoders \\
        --data_dir "CryCeleb dataset (26k)/audio" \\
        --eval_split test \\
        [--n_anomalies 50] \\
        [--output_dir evaluation/anomaly] \\
        [--max_infants 20] \\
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
from sklearn.metrics import roc_curve, auc, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import ModelConfig
from models.ecapa_tdnn import ECAPATDNN
from training.autoencoder_trainer import InfantModelManager
from scripts.train_autoencoder import load_backbone, collect_infant_files, extract_infant_embeddings
from data.osf_dataset import collect_osf_infant_files_flat


# ---------------------------------------------------------------------------
# Anomaly injection
# ---------------------------------------------------------------------------

def make_anomalous_embeddings(normal_embs: torch.Tensor, n: int) -> torch.Tensor:
    """
    Synthesise anomalous embeddings by perturbing normal ones.

    Perturbation: add a large random direction scaled to displace the
    embedding well outside the learned normal manifold.  L2-normalize
    after perturbation to stay on the unit hypersphere (matching backbone
    output distribution).
    """
    idx = torch.randint(0, len(normal_embs), (n,))
    base = normal_embs[idx]
    noise = torch.randn_like(base)
    noise = noise / (noise.norm(dim=1, keepdim=True) + 1e-8)
    # Strength ~0.5–1.5: far enough from training distribution
    strength = torch.rand(n, 1) * 1.0 + 0.5
    perturbed = base + noise * strength
    return torch.nn.functional.normalize(perturbed, p=2, dim=1)


# ---------------------------------------------------------------------------
# Per-infant evaluation
# ---------------------------------------------------------------------------

def evaluate_infant(
    model,
    threshold: float,
    normal_embs: torch.Tensor,
    n_anomalies: int,
    device: str,
) -> dict:
    """
    Evaluate one infant's autoencoder.

    Returns per-sample scores, labels, and summary metrics.
    """
    anomalous_embs = make_anomalous_embeddings(normal_embs, n_anomalies)

    all_embs = torch.cat([normal_embs, anomalous_embs], dim=0).to(device)
    labels = np.array([0] * len(normal_embs) + [1] * n_anomalies)

    errors = model.reconstruction_error(all_embs).cpu().numpy()

    normal_errors  = errors[: len(normal_embs)]
    anomaly_errors = errors[len(normal_embs) :]

    fpr, tpr, _ = roc_curve(labels, errors)
    roc_auc = auc(fpr, tpr)
    ap = average_precision_score(labels, errors)

    preds = (errors > threshold).astype(int)
    tp = int(((preds == 1) & (labels == 1)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tn = int(((preds == 0) & (labels == 0)).sum())

    precision = tp / (tp + fp + 1e-8)
    recall    = tp / (tp + fn + 1e-8)
    f1        = 2 * precision * recall / (precision + recall + 1e-8)
    fpr_at_t  = fp / (fp + tn + 1e-8)

    return {
        "roc_auc": roc_auc,
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr_at_threshold": fpr_at_t,
        "threshold": threshold,
        "normal_errors_mean": float(normal_errors.mean()),
        "normal_errors_std":  float(normal_errors.std()),
        "anomaly_errors_mean": float(anomaly_errors.mean()),
        "anomaly_errors_std":  float(anomaly_errors.std()),
        "normal_errors": normal_errors,
        "anomaly_errors": anomaly_errors,
        "fpr": fpr,
        "tpr": tpr,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_summary(results: dict, output_dir: Path):
    infant_ids = list(results.keys())
    aucs = [results[i]["roc_auc"] for i in infant_ids]
    aps  = [results[i]["ap"]      for i in infant_ids]
    f1s  = [results[i]["f1"]      for i in infant_ids]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].hist(aucs, bins=20, edgecolor="black")
    axes[0].axvline(np.mean(aucs), color="red", linestyle="--", label=f"mean={np.mean(aucs):.3f}")
    axes[0].set_xlabel("ROC AUC"); axes[0].set_title("Per-infant ROC AUC")
    axes[0].legend()

    axes[1].hist(aps, bins=20, edgecolor="black")
    axes[1].axvline(np.mean(aps), color="red", linestyle="--", label=f"mean={np.mean(aps):.3f}")
    axes[1].set_xlabel("Average Precision"); axes[1].set_title("Per-infant AP")
    axes[1].legend()

    axes[2].hist(f1s, bins=20, edgecolor="black")
    axes[2].axvline(np.mean(f1s), color="red", linestyle="--", label=f"mean={np.mean(f1s):.3f}")
    axes[2].set_xlabel("F1"); axes[2].set_title("Per-infant F1 (at threshold)")
    axes[2].legend()

    plt.tight_layout()
    plt.savefig(output_dir / "anomaly_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Error distribution for one sample infant
    sample_id = infant_ids[0]
    r = results[sample_id]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(r["normal_errors"],  bins=30, alpha=0.6, label="Normal",    color="steelblue")
    ax.hist(r["anomaly_errors"], bins=30, alpha=0.6, label="Anomalous", color="tomato")
    ax.axvline(r["threshold"], color="black", linestyle="--", label=f"Threshold={r['threshold']:.3f}")
    ax.set_xlabel("Reconstruction Error (L2)")
    ax.set_title(f"Error Distribution — Infant {sample_id}")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "error_distribution_sample.png", dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Plots saved to {output_dir}/")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate per-infant anomaly detection")
    p.add_argument("--dataset", choices=["cryceleb", "osf"], default="cryceleb")
    p.add_argument("--backbone", required=True)
    p.add_argument("--autoencoder_dir", required=True,
                   help="Directory of per-infant autoencoder checkpoints")
    # CryCeleb
    p.add_argument("--data_dir", default=None, help="CryCeleb audio root")
    p.add_argument("--eval_split", default="test",
                   help="CryCeleb split to use for evaluation (default: test)")
    # OSF
    p.add_argument("--osf_dir", default=None,
                   help="Flat OSF WAV directory (used when --dataset osf)")
    p.add_argument("--osf_eval_sessions", nargs="+", type=int, default=[2, 3, 4],
                   help="OSF sessions to evaluate against trained autoencoders "
                        "(default: 2 3 4 — the monitoring sessions)")
    # Common
    p.add_argument("--n_anomalies", type=int, default=50,
                   help="Synthetic anomaly embeddings injected per infant")
    p.add_argument("--output_dir", default="evaluation/anomaly")
    p.add_argument("--max_infants", type=int, default=None,
                   help="Evaluate at most this many infants (for quick runs)")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print(f"\nLoading backbone from {args.backbone}...")
    backbone, feat_config = load_backbone(args.backbone, device)

    manager = InfantModelManager(args.autoencoder_dir)
    trained_infants = manager.list_infants()
    print(f"Found {len(trained_infants)} trained infant models")

    # Collect eval files
    if args.dataset == "osf":
        if not args.osf_dir:
            print("ERROR: --osf_dir required when --dataset osf")
            sys.exit(1)
        infant_files = collect_osf_infant_files_flat(
            args.osf_dir, sessions=args.osf_eval_sessions
        )
        print(f"OSF eval sessions {args.osf_eval_sessions}: {len(infant_files)} infants")
    else:
        if not args.data_dir:
            print("ERROR: --data_dir required when --dataset cryceleb")
            sys.exit(1)
        infant_files = collect_infant_files(args.data_dir, [args.eval_split])

    eval_infants = [i for i in trained_infants if i in infant_files]
    print(f"Infants with both a trained model and eval data: {len(eval_infants)}")

    if not eval_infants:
        print("No overlap between trained models and eval data. Check --eval_split.")
        return

    if args.max_infants:
        eval_infants = eval_infants[: args.max_infants]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {}
    print(f"\nEvaluating {len(eval_infants)} infants...\n")
    print(f"{'Infant':>12} {'N_recs':>7} {'AUC':>7} {'AP':>7} {'F1':>7} {'Recall':>8} {'FPR':>8}")
    print("-" * 62)

    for infant_id in eval_infants:
        wav_paths = infant_files[infant_id]
        model, threshold = manager.load(infant_id, device=device)

        embs = extract_infant_embeddings(backbone, wav_paths, feat_config, device)
        r = evaluate_infant(model, threshold, embs, args.n_anomalies, device)
        results[infant_id] = r

        print(
            f"{infant_id:>12} {len(wav_paths):>7} "
            f"{r['roc_auc']:>7.3f} {r['ap']:>7.3f} {r['f1']:>7.3f} "
            f"{r['recall']:>8.3f} {r['fpr_at_threshold']:>8.3f}"
        )

    # Aggregate
    aucs = [r["roc_auc"] for r in results.values()]
    aps  = [r["ap"]      for r in results.values()]
    f1s  = [r["f1"]      for r in results.values()]

    print(f"\n{'='*62}")
    print(f"Aggregate over {len(results)} infants:")
    print(f"  Mean ROC AUC:  {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"  Mean AP:       {np.mean(aps):.4f} ± {np.std(aps):.4f}")
    print(f"  Mean F1:       {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

    plot_summary(results, output_dir)

    # Save raw results
    np.save(
        output_dir / "anomaly_results.npy",
        {k: {m: v for m, v in r.items() if not isinstance(v, np.ndarray)}
         for k, r in results.items()},
    )
    print(f"Results saved to {output_dir}/anomaly_results.npy")


if __name__ == "__main__":
    main()
