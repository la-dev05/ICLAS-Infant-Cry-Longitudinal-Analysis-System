"""
ECAPA-TDNN (Emphasized Channel Attention, Propagation and Aggregation
in Time Delay Neural Networks).

Reference: Desplanques et al., "ECAPA-TDNN: Emphasized Channel Attention,
Propagation and Aggregation in TDNN Based Speaker Verification" (2020).

This implementation follows the paper closely:
  - SE-Res2Block with multi-scale features
  - Channel- and context-dependent statistics pooling (attentive stat pooling)
  - Multi-layer feature aggregation via concatenation
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class SEModule(nn.Module):
    """Squeeze-and-Excitation module."""

    def __init__(self, channels: int, bottleneck: int = 128):
        super().__init__()
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv1d(bottleneck, channels, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T)"""
        return x * self.se(x)


class Res2Conv1d(nn.Module):
    """
    Res2Net-style 1D convolution with multi-scale processing.
    Splits channels into `scale` groups and processes them hierarchically.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        scale: int = 8,
    ):
        super().__init__()
        assert channels % scale == 0, f"channels ({channels}) must be divisible by scale ({scale})"
        self.scale = scale
        self.width = channels // scale

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(scale - 1):
            self.convs.append(
                nn.Conv1d(
                    self.width, self.width,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    padding=(kernel_size - 1) * dilation // 2,
                    bias=False,
                )
            )
            self.bns.append(nn.BatchNorm1d(self.width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T)"""
        chunks = torch.chunk(x, self.scale, dim=1)
        outputs = [chunks[0]]

        for i in range(1, self.scale):
            if i == 1:
                inp = chunks[i]
            else:
                inp = chunks[i] + outputs[-1]
            out = F.relu(self.bns[i - 1](self.convs[i - 1](inp)), inplace=True)
            outputs.append(out)

        return torch.cat(outputs, dim=1)


class SERes2Block(nn.Module):
    """
    SE-Res2Block: the core building block of ECAPA-TDNN.
    1x1 conv -> Res2Conv -> 1x1 conv -> SE -> residual add
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int,
        dilation: int,
        scale: int = 8,
        se_bottleneck: int = 128,
    ):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            Res2Conv1d(channels, kernel_size, dilation, scale),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
        )
        self.se = SEModule(channels, se_bottleneck)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, C, T)"""
        return x + self.se(self.block(x))


class AttentiveStatPooling(nn.Module):
    """
    Channel- and context-dependent statistics pooling.
    Uses attention to weight frames before computing mean and std.
    """

    def __init__(self, channels: int, attention_dim: int = 128):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv1d(channels, attention_dim, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(attention_dim, channels, kernel_size=1),
            nn.Softmax(dim=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, C, T)
        Returns: (B, 2*C) — concatenation of weighted mean and weighted std
        """
        alpha = self.attention(x)  # (B, C, T)
        mean = torch.sum(alpha * x, dim=2)  # (B, C)
        # Weighted std
        var = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(var.clamp(min=1e-9))  # (B, C)
        return torch.cat([mean, std], dim=1)  # (B, 2*C)


class ECAPATDNN(nn.Module):
    """
    ECAPA-TDNN backbone for producing fixed-length cry embeddings.

    Architecture:
        Input: (B, T, n_mels) log Mel-filterbank features
        -> TDNN layer (expand to C channels)
        -> 3 × SE-Res2Block (with different kernel sizes and dilations)
        -> Multi-layer Feature Aggregation (MFA) via concatenation + 1×1 conv
        -> Attentive Statistics Pooling
        -> FC -> BN -> embedding
        Output: (B, emb_dim) L2-normalized embeddings
    """

    def __init__(self, config):
        super().__init__()
        C = config.channels
        input_dim = config.input_dim
        emb_dim = config.emb_dim
        scale = config.scale
        attention_dim = config.attention_dim

        # Initial TDNN layer
        self.layer1 = nn.Sequential(
            nn.Conv1d(input_dim, C, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(C),
            nn.ReLU(inplace=True),
        )

        # Three SE-Res2Blocks
        self.layer2 = SERes2Block(C, kernel_size=3, dilation=2, scale=scale)
        self.layer3 = SERes2Block(C, kernel_size=3, dilation=3, scale=scale)
        self.layer4 = SERes2Block(C, kernel_size=3, dilation=4, scale=scale)

        # Multi-layer Feature Aggregation: concat outputs of layers 2,3,4
        # then project with 1x1 conv
        self.mfa = nn.Sequential(
            nn.Conv1d(C * 3, C, kernel_size=1, bias=False),
            nn.BatchNorm1d(C),
            nn.ReLU(inplace=True),
        )

        # Attentive Statistics Pooling
        self.asp = AttentiveStatPooling(C, attention_dim)

        # Final embedding layers
        self.fc = nn.Linear(C * 2, emb_dim)  # 2*C because of mean+std
        self.bn = nn.BatchNorm1d(emb_dim)

    def forward(
        self, x: torch.Tensor, normalize: bool = True
    ) -> torch.Tensor:
        """
        Args:
            x: (B, T, n_mels) log Mel-filterbank features
            normalize: if True, L2-normalize the output embeddings

        Returns:
            embeddings: (B, emb_dim)
        """
        # Transpose to (B, n_mels, T) for conv1d
        x = x.transpose(1, 2)

        # Layer 1: TDNN
        x1 = self.layer1(x)

        # Layers 2-4: SE-Res2Blocks
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        # Multi-layer Feature Aggregation
        x_cat = torch.cat([x2, x3, x4], dim=1)  # (B, 3*C, T)
        x_mfa = self.mfa(x_cat)  # (B, C, T)

        # Attentive Statistics Pooling
        x_pool = self.asp(x_mfa)  # (B, 2*C)

        # Embedding
        emb = self.fc(x_pool)  # (B, emb_dim)
        emb = self.bn(emb)

        if normalize:
            emb = F.normalize(emb, p=2, dim=1)

        return emb
