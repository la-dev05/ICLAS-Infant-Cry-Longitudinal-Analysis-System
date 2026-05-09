"""
InfantCryGate: lightweight binary MLP to distinguish infant cries from other sounds.

Operates on 192-d L2-normalized embeddings from a frozen ECAPA-TDNN backbone.
Architecture: 192 → 64 → 32 → 1  (~13k parameters)
"""

import torch
import torch.nn as nn


class InfantCryGate(nn.Module):
    """
    Binary MLP classifier on top of frozen cry embeddings.

    Input:  (B, emb_dim) L2-normalized embeddings
    Output: (B,) sigmoid probabilities  [0 = not infant cry, 1 = infant cry]
    """

    def __init__(self, config):
        super().__init__()
        dims = [config.emb_dim] + list(config.hidden_dims)
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(config.dropout))
        layers.append(nn.Linear(dims[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, emb_dim) L2-normalized embeddings
        Returns:
            probs: (B,) values in [0, 1]
        """
        return torch.sigmoid(self.net(x).squeeze(-1))

    def predict(self, x: torch.Tensor, threshold: float = 0.5) -> torch.Tensor:
        """Returns bool tensor — True means infant cry detected."""
        return self.forward(x) >= threshold
