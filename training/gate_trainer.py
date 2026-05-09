"""
Training loop and embedding utilities for InfantCryGate.
"""

import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset, random_split
from sklearn.metrics import roc_auc_score

from audio import extract_fbank
from models.infant_cry_gate import InfantCryGate


# ---------------------------------------------------------------------------
# Embedding helper (shared by train and evaluate scripts)
# ---------------------------------------------------------------------------

@torch.no_grad()
def embed_waveforms(
    backbone,
    waveforms: torch.Tensor,
    feat_config: dict,
    device: str,
    batch_size: int = 64,
) -> torch.Tensor:
    """
    Pass a batch of waveforms through the frozen backbone to get embeddings.

    Args:
        backbone:    frozen ECAPATDNN model (already on device, eval mode)
        waveforms:   (N, clip_samples) CPU tensor
        feat_config: dict with n_fbank, n_fft, win_length, hop_length, sample_rate
        device:      target device string
        batch_size:  mini-batch size for GPU throughput

    Returns:
        embeddings: (N, emb_dim) CPU float32 tensor
    """
    backbone.eval()
    all_embs = []

    for i in range(0, len(waveforms), batch_size):
        batch_wav = waveforms[i : i + batch_size]   # CPU
        fbanks = []
        for wav in batch_wav:
            fb = extract_fbank(
                wav,
                sample_rate=feat_config["sample_rate"],
                n_mels=feat_config["n_fbank"],
                n_fft=feat_config["n_fft"],
                win_length=feat_config["win_length"],
                hop_length=feat_config["hop_length"],
            )
            fbanks.append(fb)
        fbanks = torch.stack(fbanks).to(device)          # (B, T, n_mels)
        embs = backbone(fbanks, normalize=True).cpu()     # (B, emb_dim)
        all_embs.append(embs)

    return torch.cat(all_embs, dim=0)


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def _weighted_bce_loss(
    probs: torch.Tensor,
    labels: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy with per-class weighting."""
    raw = nn.functional.binary_cross_entropy(probs, labels, reduction="none")
    weights = torch.where(labels == 1, pos_weight.expand_as(labels), torch.ones_like(labels))
    return (raw * weights).mean()


def train_gate(
    gate: InfantCryGate,
    pos_embeddings: torch.Tensor,
    neg_embeddings: torch.Tensor,
    config,
) -> dict:
    """
    Train the InfantCryGate MLP.

    Args:
        gate:           InfantCryGate model (on CPU, moved to device internally)
        pos_embeddings: (P, emb_dim) tensor — infant cry embeddings (label=1)
        neg_embeddings: (N, emb_dim) tensor — non-cry embeddings (label=0)
        config:         GateConfig instance

    Returns:
        dict with 'history' (loss/auc per epoch) and 'best_val_auc'
    """
    device = config.device
    gate = gate.to(device)

    # Build dataset
    X = torch.cat([pos_embeddings, neg_embeddings], dim=0)
    y = torch.cat([
        torch.ones(len(pos_embeddings)),
        torch.zeros(len(neg_embeddings)),
    ])
    dataset = TensorDataset(X, y)

    n_total = len(dataset)
    n_val = max(2, int(n_total * config.val_fraction))
    n_train = n_total - n_val

    torch.manual_seed(config.seed)
    train_ds, val_ds = random_split(dataset, [n_train, n_val])

    train_loader = DataLoader(train_ds, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=config.batch_size * 2)

    # Class imbalance weight
    n_pos = int(len(pos_embeddings))
    n_neg = int(len(neg_embeddings))
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=device)

    optimizer = torch.optim.Adam(
        gate.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.lr * 0.01
    )

    best_val_auc = 0.0
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_auc": []}

    for epoch in range(1, config.epochs + 1):
        # --- Train ---
        gate.train()
        train_loss = 0.0
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            probs = gate(X_batch)
            loss = _weighted_bce_loss(probs, y_batch, pos_weight)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(X_batch)
        train_loss /= n_train

        # --- Validate ---
        gate.eval()
        val_loss = 0.0
        all_probs, all_labels = [], []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                probs = gate(X_batch)
                val_loss += _weighted_bce_loss(probs, y_batch, pos_weight).item() * len(X_batch)
                all_probs.append(probs.cpu().numpy())
                all_labels.append(y_batch.cpu().numpy())
        val_loss /= n_val
        val_auc = roc_auc_score(
            np.concatenate(all_labels), np.concatenate(all_probs)
        )

        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = {k: v.cpu().clone() for k, v in gate.state_dict().items()}

        if epoch % 5 == 0 or epoch == 1:
            print(
                f"  Epoch {epoch:3d}/{config.epochs} | "
                f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | "
                f"Val AUC: {val_auc:.4f}"
            )

    gate.load_state_dict(best_state)
    print(f"\n  Best val AUC: {best_val_auc:.4f}")
    return {"history": history, "best_val_auc": best_val_auc}
