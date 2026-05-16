#!/usr/bin/env python3
"""
Phase 3: End-to-end continuous monitoring simulation.

CryCeleb mode (default):
    For each infant in the test split, an initial fraction of recordings
    is used as the personal baseline; the rest are monitored.

OSF mode (--dataset osf):
    Uses the natural longitudinal session structure of the OSF dataset.
    Session 1 (15-days post-birth) → personal baseline.
    Sessions 2, 3, 4 (1.5, 2.5, 3.5 months) → monitoring window.
    No artificial split needed — this matches the real deployment scenario.

Full pipeline per recording:
    WAV → backbone → 192-d embedding → gate (is this a cry?) → autoencoder score

Usage (CryCeleb):
    python scripts/evaluate_continuous.py \\
        --backbone checkpoints/frozen_backbone.pt \\
        --gate checkpoints/gate/gate.pt \\
        --data_dir "CryCeleb dataset (26k)/audio" \\
        --eval_split test \\
        [--initial_fraction 0.6] [--n_inject 10] [--gate_threshold 0.5] \\
        [--output_dir evaluation/continuous] [--max_infants 30] [--device cuda]

Usage (OSF):
    python scripts/evaluate_continuous.py \\
        --dataset osf \\
        --backbone checkpoints/frozen_backbone.pt \\
        --gate checkpoints/gate/gate.pt \\
        --osf_dir "OSF Dataset/audio_EnesBabyCries1A_bouts" \\
        [--osf_baseline_sessions 1] \\
        [--osf_monitor_sessions 2 3 4] \\
        [--n_inject 10] [--gate_threshold 0.5] \\
        [--output_dir evaluation/continuous_osf] [--device cuda]
"""

import argparse
import sys
import math
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.config import ModelConfig
from configs.gate_config import GateConfig
from configs.autoencoder_config import AutoencoderConfig
from models.ecapa_tdnn import ECAPATDNN
from models.infant_cry_gate import InfantCryGate
from models.anomaly_detector import InfantAutoencoder
from training.autoencoder_trainer import train_autoencoder, compute_threshold
from scripts.train_autoencoder import collect_infant_files, extract_infant_embeddings
from scripts.evaluate_anomaly import make_anomalous_embeddings
from data.osf_dataset import collect_osf_infant_files_by_session, SESSION_AGES


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_backbone(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    cfg = ModelConfig(**ckpt["config"])
    model = ECAPATDNN(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt["feature_config"]


def load_gate(path: str, device: str):
    ckpt = torch.load(path, map_location=device)
    raw = ckpt["gate_config"]
    cfg = GateConfig(**{k: v for k, v in raw.items() if hasattr(GateConfig, k)})
    cfg.device = device
    gate = InfantCryGate(cfg).to(device)
    gate.load_state_dict(ckpt["gate_state_dict"])
    gate.eval()
    return gate, cfg


# ---------------------------------------------------------------------------
# Per-recording pipeline
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_and_gate(
    backbone,
    gate,
    wav_paths: list,
    feat_config: dict,
    gate_threshold: float,
    device: str,
    batch_size: int = 32,
):
    """
    Run recordings through the full pipeline: audio → embedding → gate.

    Returns:
        embeddings: (N, 192) tensor for ALL recordings (gate score attached)
        gate_scores: (N,) float tensor of infant-cry confidence per recording
        passed: (N,) bool tensor — True if gate confidence >= threshold
    """
    from audio import load_audio, center_crop_or_pad, extract_fbank

    backbone.eval()
    gate.eval()

    sr = feat_config["sample_rate"]
    clip_samples = sr * 3

    all_embs, all_scores = [], []
    for i in range(0, len(wav_paths), batch_size):
        batch = wav_paths[i : i + batch_size]
        fbanks = []
        for path in batch:
            wav = load_audio(path, target_sr=sr)
            wav = center_crop_or_pad(wav, clip_samples)
            fb = extract_fbank(
                wav,
                sample_rate=sr,
                n_mels=feat_config["n_fbank"],
                n_fft=feat_config["n_fft"],
                win_length=feat_config["win_length"],
                hop_length=feat_config["hop_length"],
            )
            fbanks.append(fb)
        fbanks = torch.stack(fbanks).to(device)
        embs = backbone(fbanks, normalize=True)         # (B, 192)
        scores = gate(embs)                              # (B,)
        all_embs.append(embs.cpu())
        all_scores.append(scores.cpu())

    embeddings  = torch.cat(all_embs,  dim=0)
    gate_scores = torch.cat(all_scores, dim=0)
    passed      = gate_scores >= gate_threshold
    return embeddings, gate_scores, passed


# ---------------------------------------------------------------------------
# Per-infant simulation
# ---------------------------------------------------------------------------

def simulate_infant(
    infant_id: str,
    wav_paths: list,
    backbone,
    gate,
    feat_config: dict,
    gate_threshold: float,
    ae_config: AutoencoderConfig,
    n_inject: int,
    device: str,
    initial_fraction: float = 0.6,
):
    """
    Simulate continuous monitoring for one infant.

    Returns a dict with timeline data and detection metrics, or None if
    there are too few recordings to produce a meaningful result.
    """
    # Sort chronologically (filenames are sequential in CryCeleb)
    wav_paths = sorted(wav_paths)
    n_total = len(wav_paths)

    n_initial  = max(ae_config.min_samples, math.ceil(n_total * initial_fraction))
    n_monitor  = n_total - n_initial

    if n_initial < ae_config.min_samples or n_monitor < 3:
        return None

    initial_paths = wav_paths[:n_initial]
    monitor_paths = wav_paths[n_initial:]

    # --- Initial window: embed + gate ---
    init_embs, init_scores, init_passed = embed_and_gate(
        backbone, gate, initial_paths, feat_config, gate_threshold, device
    )
    cry_embs = init_embs[init_passed]

    if len(cry_embs) < ae_config.min_samples:
        return None

    # --- Train per-infant autoencoder ---
    model = InfantAutoencoder(ae_config)
    train_autoencoder(model, cry_embs, ae_config, verbose=False)
    threshold = compute_threshold(model, cry_embs, ae_config.anomaly_percentile, device)
    model = model.to(device)
    model.eval()

    # --- Monitoring window: embed + gate ---
    mon_embs, mon_scores, mon_passed = embed_and_gate(
        backbone, gate, monitor_paths, feat_config, gate_threshold, device
    )

    # Inject anomalies: random positions in monitoring window
    n_inject_actual = min(n_inject, n_monitor)
    inject_embs = make_anomalous_embeddings(cry_embs, n_inject_actual)

    # Combine monitored cry embeddings with injected anomalies
    mon_cry_embs = mon_embs[mon_passed]
    all_eval_embs = torch.cat([
        mon_cry_embs,
        inject_embs,
    ], dim=0).to(device)
    labels = np.array(
        [0] * len(mon_cry_embs) + [1] * len(inject_embs)
    )

    # Anomaly scores
    with torch.no_grad():
        errors = model.reconstruction_error(all_eval_embs).cpu().numpy()

    # Metrics
    if len(np.unique(labels)) < 2:
        return None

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

    # Build timeline: reconstruction error for each monitored recording + anomalies
    timeline_errors = errors[: len(mon_cry_embs)]
    timeline_labels = labels[: len(mon_cry_embs)]

    return {
        "infant_id": infant_id,
        "n_initial": n_initial,
        "n_monitor": n_monitor,
        "n_passed_gate_initial": int(init_passed.sum()),
        "n_passed_gate_monitor": int(mon_passed.sum()),
        "n_injected": len(inject_embs),
        "threshold": threshold,
        "roc_auc": roc_auc,
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "timeline_errors": timeline_errors,
        "timeline_labels": timeline_labels,
        "init_gate_scores": init_scores.numpy(),
        "mon_gate_scores": mon_scores.numpy(),
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_sample_timeline(result: dict, output_dir: Path):
    iid = result["infant_id"]
    errors = result["timeline_errors"]
    thr    = result["threshold"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=False)

    # Gate confidence over all recordings
    init_g = result["init_gate_scores"]
    mon_g  = result["mon_gate_scores"]
    all_g  = np.concatenate([init_g, mon_g])
    axes[0].plot(all_g, color="steelblue", linewidth=1.2)
    axes[0].axvline(len(init_g), color="gray", linestyle="--", label="Monitoring starts")
    axes[0].axhline(0.5, color="red", linestyle=":", linewidth=0.8, label="Gate threshold")
    axes[0].set_ylabel("Gate confidence")
    axes[0].set_title(f"Infant {iid} — Gate + Anomaly Timeline")
    axes[0].legend(fontsize=8)
    axes[0].set_ylim(0, 1)

    # Reconstruction error over monitoring period
    x = np.arange(len(errors))
    axes[1].plot(x, errors, color="steelblue", linewidth=1.2, label="Recon error")
    axes[1].axhline(thr, color="red", linestyle="--", label=f"Threshold={thr:.3f}")
    axes[1].set_xlabel("Recording index (monitoring period)")
    axes[1].set_ylabel("Reconstruction error (L2)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / f"timeline_{iid}.png", dpi=130, bbox_inches="tight")
    plt.close()


def plot_aggregate_summary(results: list, output_dir: Path):
    aucs = [r["roc_auc"] for r in results]
    aps  = [r["ap"]      for r in results]
    f1s  = [r["f1"]      for r in results]
    gate_pass_rates = [
        r["n_passed_gate_monitor"] / max(r["n_monitor"], 1) for r in results
    ]

    fig, axes = plt.subplots(1, 4, figsize=(18, 4))

    for ax, data, label in zip(
        axes,
        [aucs, aps, f1s, gate_pass_rates],
        ["ROC AUC", "Avg Precision", "F1", "Gate pass rate"],
    ):
        ax.hist(data, bins=15, edgecolor="black", color="steelblue", alpha=0.8)
        ax.axvline(np.mean(data), color="red", linestyle="--",
                   label=f"μ={np.mean(data):.3f}")
        ax.set_xlabel(label)
        ax.set_title(f"Per-infant {label}")
        ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(output_dir / "continuous_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Summary plot saved to {output_dir}/continuous_summary.png")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def simulate_osf_infant(
    infant_id: str,
    session_files: Dict[int, List[str]],
    backbone,
    gate,
    feat_config: dict,
    gate_threshold: float,
    ae_config,
    baseline_sessions: List[int],
    monitor_sessions: List[int],
    n_inject: int,
    device: str,
) -> Optional[dict]:
    """
    Simulate longitudinal monitoring for one OSF infant using the natural
    session structure: baseline sessions → train AE, monitor sessions → score.

    Returns result dict (same schema as simulate_infant) or None if skipped.
    """
    # Gather baseline paths (e.g. session 1)
    baseline_paths = []
    for s in baseline_sessions:
        baseline_paths.extend(session_files.get(s, []))
    baseline_paths = sorted(baseline_paths)

    # Gather monitoring paths (e.g. sessions 2, 3, 4)
    monitor_paths = []
    for s in sorted(monitor_sessions):
        monitor_paths.extend(session_files.get(s, []))
    monitor_paths = sorted(monitor_paths)

    if len(baseline_paths) < ae_config.min_samples or len(monitor_paths) < 3:
        return None

    # Baseline: embed + gate
    init_embs, init_scores, init_passed = embed_and_gate(
        backbone, gate, baseline_paths, feat_config, gate_threshold, device
    )
    cry_embs = init_embs[init_passed]

    if len(cry_embs) < ae_config.min_samples:
        return None

    # Train per-infant AE on baseline cry embeddings
    model = InfantAutoencoder(ae_config)
    train_autoencoder(model, cry_embs, ae_config, verbose=False)
    threshold = compute_threshold(model, cry_embs, ae_config.anomaly_percentile, device)
    model = model.to(device)
    model.eval()

    # Monitoring window: embed + gate
    mon_embs, mon_scores, mon_passed = embed_and_gate(
        backbone, gate, monitor_paths, feat_config, gate_threshold, device
    )

    # Inject synthetic anomalies into the monitoring window
    n_inject_actual = min(n_inject, len(monitor_paths))
    inject_embs = make_anomalous_embeddings(cry_embs, n_inject_actual)

    mon_cry_embs = mon_embs[mon_passed]
    all_eval_embs = torch.cat([mon_cry_embs, inject_embs], dim=0).to(device)
    labels = np.array([0] * len(mon_cry_embs) + [1] * len(inject_embs))

    with torch.no_grad():
        errors = model.reconstruction_error(all_eval_embs).cpu().numpy()

    if len(np.unique(labels)) < 2:
        return None

    from sklearn.metrics import roc_curve, auc, average_precision_score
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

    # Per-monitoring-session breakdown (for longitudinal timeline)
    session_scores = {}
    for s in sorted(monitor_sessions):
        s_paths = session_files.get(s, [])
        if not s_paths:
            session_scores[s] = {
                "age": SESSION_AGES.get(s, f"session {s}"),
                "n_recordings": 0,
                "n_passed_gate": 0,
                "mean_score": float("nan"),
                "scores": np.array([]),
            }
            continue
        s_embs, s_scores_g, s_passed = embed_and_gate(
            backbone, gate, sorted(s_paths), feat_config, gate_threshold, device
        )
        s_cry = s_embs[s_passed].to(device)
        if len(s_cry) > 0:
            with torch.no_grad():
                s_errors = model.reconstruction_error(s_cry).cpu().numpy()
        else:
            s_errors = np.array([])
        session_scores[s] = {
            "age": SESSION_AGES.get(s, f"session {s}"),
            "n_recordings": len(s_paths),
            "n_passed_gate": int(s_passed.sum()),
            "mean_score": float(s_errors.mean()) if len(s_errors) > 0 else float("nan"),
            "scores": s_errors,
        }

    return {
        "infant_id": infant_id,
        "n_initial": len(baseline_paths),
        "n_monitor": len(monitor_paths),
        "n_passed_gate_initial": int(init_passed.sum()),
        "n_passed_gate_monitor": int(mon_passed.sum()),
        "n_injected": len(inject_embs),
        "threshold": threshold,
        "roc_auc": roc_auc,
        "ap": ap,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "timeline_errors": errors[: len(mon_cry_embs)],
        "timeline_labels": labels[: len(mon_cry_embs)],
        "init_gate_scores": init_scores.numpy(),
        "mon_gate_scores": mon_scores.numpy(),
        "session_scores": session_scores,  # OSF-specific: per-session breakdown
    }


def parse_args():
    p = argparse.ArgumentParser(description="End-to-end continuous monitoring evaluation")
    p.add_argument("--dataset", choices=["cryceleb", "osf"], default="cryceleb",
                   help="Dataset source (default: cryceleb)")
    p.add_argument("--backbone", required=True, help="frozen_backbone.pt")
    p.add_argument("--gate",     required=True, help="gate checkpoint .pt")
    # CryCeleb
    p.add_argument("--data_dir", default=None, help="CryCeleb audio root")
    p.add_argument("--eval_split", default="test")
    p.add_argument("--initial_fraction", type=float, default=0.6,
                   help="Fraction of CryCeleb recordings used as baseline (default 0.6)")
    # OSF
    p.add_argument("--osf_dir", default=None,
                   help="Flat OSF WAV directory (used when --dataset osf)")
    p.add_argument("--osf_baseline_sessions", nargs="+", type=int, default=[1],
                   help="OSF sessions used as personal baseline (default: 1 = 15 days)")
    p.add_argument("--osf_monitor_sessions", nargs="+", type=int, default=[2, 3, 4],
                   help="OSF sessions used as monitoring window (default: 2 3 4)")
    # Common
    p.add_argument("--n_inject",  type=int, default=10,
                   help="Synthetic anomalies injected per infant monitoring window")
    p.add_argument("--gate_threshold", type=float, default=0.5)
    p.add_argument("--min_samples", type=int, default=None,
                   help="Min initial-window cry embeddings to train AE "
                        "(default: 8 CryCeleb, 5 OSF)")
    p.add_argument("--ae_epochs",   type=int, default=30)
    p.add_argument("--output_dir",  default="evaluation/continuous")
    p.add_argument("--max_infants", type=int, default=None)
    p.add_argument("--plot_sample_timelines", type=int, default=3,
                   help="Number of sample infant timelines to save (0 to skip)")
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main():
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    min_samples = args.min_samples
    if min_samples is None:
        min_samples = 5 if args.dataset == "osf" else 8

    print(f"\nLoading backbone from {args.backbone}...")
    backbone, feat_config = load_backbone(args.backbone, device)

    print(f"Loading gate from {args.gate}...")
    gate, gate_cfg = load_gate(args.gate, device)

    ae_config = AutoencoderConfig(
        device=device,
        epochs=args.ae_epochs,
        min_samples=min_samples,
        anomaly_percentile=95.0,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []

    if args.dataset == "osf":
        # -------------------------------------------------------------------
        # OSF path: natural session-based longitudinal evaluation
        # -------------------------------------------------------------------
        if not args.osf_dir:
            print("ERROR: --osf_dir required when --dataset osf")
            sys.exit(1)

        print(
            f"\nOSF mode — baseline: sessions {args.osf_baseline_sessions} "
            f"({' '.join(SESSION_AGES.get(s, str(s)) for s in args.osf_baseline_sessions)})"
        )
        print(
            f"           monitor:  sessions {args.osf_monitor_sessions} "
            f"({' '.join(SESSION_AGES.get(s, str(s)) for s in args.osf_monitor_sessions)})"
        )

        osf_by_session = collect_osf_infant_files_by_session(args.osf_dir)
        infant_ids = sorted(osf_by_session.keys())
        print(f"\nFound {len(infant_ids)} infants in {args.osf_dir}")

        if args.max_infants:
            infant_ids = infant_ids[: args.max_infants]

        print(f"\nRunning OSF longitudinal pipeline for {len(infant_ids)} infants...\n")
        print(
            f"{'Infant':>14} {'N_base':>7} {'N_mon':>6} "
            f"{'Gate%':>6} {'AUC':>7} {'AP':>7} {'F1':>7}"
        )
        print("-" * 60)

        for infant_id in infant_ids:
            session_files = osf_by_session[infant_id]
            r = simulate_osf_infant(
                infant_id, session_files,
                backbone, gate, feat_config,
                args.gate_threshold, ae_config,
                baseline_sessions=args.osf_baseline_sessions,
                monitor_sessions=args.osf_monitor_sessions,
                n_inject=args.n_inject,
                device=device,
            )
            if r is None:
                print(f"{infant_id:>14}  — skipped (too few recordings)")
                continue

            gate_pct = r["n_passed_gate_monitor"] / max(r["n_monitor"], 1) * 100
            print(
                f"{infant_id:>14} {r['n_initial']:>7} {r['n_monitor']:>6} "
                f"{gate_pct:>5.0f}% {r['roc_auc']:>7.3f} {r['ap']:>7.3f} {r['f1']:>7.3f}"
            )

            # Print per-session score breakdown
            for sess, info in sorted(r["session_scores"].items()):
                if not np.isnan(info["mean_score"]):
                    print(
                        f"  Session {sess} ({info['age']:>10}): "
                        f"{info['n_recordings']:>4} recordings, "
                        f"{info['n_passed_gate']:>4} passed gate, "
                        f"mean score={info['mean_score']:.4f}"
                    )

            results.append(r)

    else:
        # -------------------------------------------------------------------
        # CryCeleb path: fraction-based split within each infant's recordings
        # -------------------------------------------------------------------
        if not args.data_dir:
            print("ERROR: --data_dir required when --dataset cryceleb")
            sys.exit(1)

        print(f"\nCollecting {args.eval_split} infant files from {args.data_dir}...")
        infant_files = collect_infant_files(args.data_dir, [args.eval_split])
        infant_ids = sorted(infant_files.keys())
        print(f"  Found {len(infant_ids)} infants")

        if args.max_infants:
            infant_ids = infant_ids[: args.max_infants]

        print(f"\nRunning pipeline for {len(infant_ids)} infants...\n")
        print(
            f"{'Infant':>14} {'N_init':>7} {'N_mon':>6} "
            f"{'Gate%':>6} {'AUC':>7} {'AP':>7} {'F1':>7}"
        )
        print("-" * 60)

        for infant_id in infant_ids:
            wav_paths = infant_files[infant_id]
            r = simulate_infant(
                infant_id, wav_paths,
                backbone, gate, feat_config,
                args.gate_threshold, ae_config,
                args.n_inject, device,
                initial_fraction=args.initial_fraction,
            )
            if r is None:
                print(f"{infant_id:>14}  — skipped (too few recordings)")
                continue

            gate_pct = r["n_passed_gate_monitor"] / max(r["n_monitor"], 1) * 100
            print(
                f"{infant_id:>14} {r['n_initial']:>7} {r['n_monitor']:>6} "
                f"{gate_pct:>5.0f}% {r['roc_auc']:>7.3f} {r['ap']:>7.3f} {r['f1']:>7.3f}"
            )
            results.append(r)

    if not results:
        print("No results — check data paths and min_samples setting.")
        return

    # Summary stats
    aucs = [r["roc_auc"] for r in results]
    aps  = [r["ap"]      for r in results]
    f1s  = [r["f1"]      for r in results]

    print(f"\n{'='*60}")
    print(f"Continuous monitoring summary ({len(results)} infants):")
    print(f"  Mean ROC AUC:  {np.mean(aucs):.4f} ± {np.std(aucs):.4f}")
    print(f"  Mean AP:       {np.mean(aps):.4f} ± {np.std(aps):.4f}")
    print(f"  Mean F1:       {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")

    # Plots
    if args.plot_sample_timelines > 0:
        for r in results[: args.plot_sample_timelines]:
            plot_sample_timeline(r, output_dir)
        print(f"Sample timelines saved to {output_dir}/")

    plot_aggregate_summary(results, output_dir)

    # Save raw results (exclude large arrays)
    summary = [
        {k: v for k, v in r.items() if not isinstance(v, np.ndarray)}
        for r in results
    ]
    np.save(output_dir / "continuous_results.npy", summary)
    print(f"Results saved to {output_dir}/continuous_results.npy")


if __name__ == "__main__":
    main()
