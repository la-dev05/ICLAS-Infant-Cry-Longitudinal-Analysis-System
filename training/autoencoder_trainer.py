"""
Per-infant autoencoder training, threshold computation, and model management.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from models.anomaly_detector import InfantAutoencoder


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_autoencoder(
    model: InfantAutoencoder,
    embeddings: torch.Tensor,
    config,
    verbose: bool = False,
) -> dict:
    """
    Train a per-infant autoencoder on normal cry embeddings.

    Args:
        model:      InfantAutoencoder (CPU; moved to device internally)
        embeddings: (N, emb_dim) tensor of the infant's normal cry embeddings
        config:     AutoencoderConfig
        verbose:    print loss every 10 epochs

    Returns:
        dict with 'final_train_loss', 'final_val_loss', 'epochs_trained'
    """
    device = config.device
    model = model.to(device)

    dataset = TensorDataset(embeddings)
    n_total = len(dataset)
    n_val = max(1, int(n_total * config.val_fraction))
    n_train = n_total - n_val

    # With very few samples skip validation split
    if n_train < 2:
        n_train, n_val = n_total, 0

    torch.manual_seed(config.seed)
    if n_val > 0:
        train_ds, val_ds = random_split(dataset, [n_train, n_val])
    else:
        train_ds, val_ds = dataset, None

    train_loader = DataLoader(
        train_ds,
        batch_size=min(config.batch_size, n_train),
        shuffle=True,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.epochs, eta_min=config.lr * 0.01
    )

    for epoch in range(1, config.epochs + 1):
        model.train()
        train_loss = 0.0
        for (x_batch,) in train_loader:
            x_batch = x_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            recon, _ = model(x_batch)
            loss = criterion(recon, x_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(x_batch)
        train_loss /= n_train
        scheduler.step()

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"    Epoch {epoch:3d}/{config.epochs} | Train MSE: {train_loss:.6f}")

    # Final validation loss
    val_loss = None
    if val_ds is not None:
        model.eval()
        val_loader = DataLoader(val_ds, batch_size=config.batch_size * 2)
        total_val = 0.0
        with torch.no_grad():
            for (x_batch,) in val_loader:
                x_batch = x_batch.to(device)
                recon, _ = model(x_batch)
                total_val += criterion(recon, x_batch).item() * len(x_batch)
        val_loss = total_val / n_val

    return {
        "final_train_loss": train_loss,
        "final_val_loss": val_loss,
        "epochs_trained": config.epochs,
        "n_train": n_train,
        "n_val": n_val,
    }


# ---------------------------------------------------------------------------
# Threshold computation
# ---------------------------------------------------------------------------

@torch.no_grad()
def compute_threshold(
    model: InfantAutoencoder,
    embeddings: torch.Tensor,
    percentile: float = 95.0,
    device: str = "cpu",
) -> float:
    """
    Compute the anomaly detection threshold as the Nth percentile of
    reconstruction errors on training (normal) embeddings.

    Args:
        model:      trained InfantAutoencoder
        embeddings: (N, emb_dim) normal cry embeddings
        percentile: e.g. 95.0 → threshold that flags the top 5% as anomalous
        device:     compute device

    Returns:
        threshold: scalar float
    """
    model.eval()
    model = model.to(device)
    errors = model.reconstruction_error(embeddings.to(device))
    return float(np.percentile(errors.cpu().numpy(), percentile))


# ---------------------------------------------------------------------------
# Per-infant model manager
# ---------------------------------------------------------------------------

class InfantModelManager:
    """
    Save and load per-infant autoencoder checkpoints.

    Directory layout:
        <checkpoint_dir>/<infant_id>/autoencoder.pt
    """

    def __init__(self, checkpoint_dir: str):
        self.root = Path(checkpoint_dir)

    def save(
        self,
        infant_id: str,
        model: InfantAutoencoder,
        threshold: float,
        config,
        train_stats: Optional[dict] = None,
    ) -> Path:
        path = self.root / infant_id / "autoencoder.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "threshold": threshold,
                "config": config.__dict__,
                "train_stats": train_stats or {},
            },
            path,
        )
        return path

    def load(
        self, infant_id: str, device: str = "cpu"
    ) -> Tuple[InfantAutoencoder, float]:
        """
        Returns:
            model:     InfantAutoencoder on `device`, in eval mode
            threshold: anomaly threshold float
        """
        from configs.autoencoder_config import AutoencoderConfig

        path = self.root / infant_id / "autoencoder.pt"
        if not path.exists():
            raise FileNotFoundError(f"No autoencoder found for infant '{infant_id}' at {path}")

        ckpt = torch.load(path, map_location=device)
        cfg = AutoencoderConfig(**{
            k: v for k, v in ckpt["config"].items()
            if hasattr(AutoencoderConfig, k)
        })
        model = InfantAutoencoder(cfg).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        return model, float(ckpt["threshold"])

    def exists(self, infant_id: str) -> bool:
        return (self.root / infant_id / "autoencoder.pt").exists()

    def list_infants(self) -> List[str]:
        if not self.root.exists():
            return []
        return sorted(
            d.name for d in self.root.iterdir()
            if d.is_dir() and (d / "autoencoder.pt").exists()
        )

    def load_stats(self, infant_id: str) -> dict:
        path = self.root / infant_id / "autoencoder.pt"
        ckpt = torch.load(path, map_location="cpu")
        return {
            "threshold": ckpt["threshold"],
            "train_stats": ckpt.get("train_stats", {}),
        }
