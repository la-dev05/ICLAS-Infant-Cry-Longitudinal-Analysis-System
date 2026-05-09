"""
Per-infant bottleneck autoencoder for cry-pattern anomaly detection.

Trained on a single infant's "normal" cry embeddings. A high reconstruction
error at inference time signals an anomalous cry pattern for that infant.

Architecture:
    Encoder: 192 → 64 → 32  (bottleneck)
    Decoder:  32 → 64 → 192
    ~29k parameters per infant
"""

import torch
import torch.nn as nn
from typing import Tuple


class InfantAutoencoder(nn.Module):
    """
    Bottleneck autoencoder operating on 192-d L2-normalized cry embeddings.

    Input/output: (B, emb_dim) float32 tensors
    """

    def __init__(self, config):
        super().__init__()
        d, h, b = config.emb_dim, config.hidden_dim, config.bottleneck_dim

        self.encoder = nn.Sequential(
            nn.Linear(d, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, b),
            nn.ReLU(inplace=True),
        )
        self.decoder = nn.Sequential(
            nn.Linear(b, h),
            nn.ReLU(inplace=True),
            nn.Linear(h, d),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (B, emb_dim)
        Returns:
            reconstructed: (B, emb_dim)
            bottleneck:    (B, bottleneck_dim)
        """
        z = self.encoder(x)
        return self.decoder(z), z

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        L2 reconstruction error per sample (no gradient).

        Returns:
            errors: (B,) non-negative float tensor
        """
        with torch.no_grad():
            recon, _ = self.forward(x)
            return torch.norm(x - recon, dim=1)

    def is_anomalous(self, x: torch.Tensor, threshold: float) -> torch.Tensor:
        """Returns bool tensor — True means reconstruction error exceeds threshold."""
        return self.reconstruction_error(x) > threshold
