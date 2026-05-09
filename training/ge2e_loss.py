"""
GE2E (Generalized End-to-End) Loss for speaker verification.

Reference: Wan et al., "Generalized End-to-End Loss for Speaker Verification" (2018).

The loss operates on embeddings structured as (N speakers × M utterances).
For each utterance, it computes a similarity matrix against all speaker centroids,
and pushes the utterance closer to its own speaker centroid while pushing it
away from all other centroids.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GE2ELoss(nn.Module):
    """
    GE2E loss with learnable scaling (w) and bias (b).

    The similarity between embedding e_{j,i} and centroid c_k is:
        S_{j,i,k} = w * cos(e_{j,i}, c_k) + b

    where w > 0 and b are learned scalars.

    For the softmax variant, the loss for each embedding is:
        L_{j,i} = -S_{j,i,j} + log(sum_k exp(S_{j,i,k}))

    The centroid c_j for speaker j, when computing similarity for
    utterance i of speaker j, excludes that utterance (leave-one-out).
    """

    def __init__(self, init_w: float = 10.0, init_b: float = -5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(init_w))
        self.b = nn.Parameter(torch.tensor(init_b))

    def forward(
        self,
        embeddings: torch.Tensor,
        N: int,
        M: int,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (N*M, emb_dim) L2-normalized embeddings,
                        ordered as [spk0_utt0, spk0_utt1, ..., spk0_uttM-1,
                                     spk1_utt0, ..., spkN-1_uttM-1]
            N: number of speakers in this batch
            M: number of utterances per speaker

        Returns:
            loss: scalar
        """
        # Reshape to (N, M, D)
        emb = embeddings.reshape(N, M, -1)
        D = emb.shape[2]

        # Compute centroids with leave-one-out for same-speaker pairs
        # Full centroids: (N, D)
        centroids_full = emb.mean(dim=1)  # (N, D)

        # For each utterance (j, i), the centroid excluding itself:
        # c_{j}^{-i} = (sum - e_{j,i}) / (M - 1)
        # We compute: sum_j = M * centroids_full[j]
        # c_{j}^{-i} = (sum_j - e_{j,i}) / (M - 1)

        # Similarity matrix: S[j, i, k] for all j, i, k
        # S[j, i, k] = w * cos(e_{j,i}, c_k) + b
        # But for k == j, use leave-one-out centroid

        loss = 0.0
        for j in range(N):
            for i in range(M):
                e_ji = emb[j, i]  # (D,)

                # Leave-one-out centroid for speaker j
                c_j_excl = (centroids_full[j] * M - e_ji) / (M - 1)
                c_j_excl = F.normalize(c_j_excl, p=2, dim=0)

                # Build centroid list: for k != j, use full centroid
                # for k == j, use leave-one-out
                centroids = F.normalize(centroids_full, p=2, dim=1)  # (N, D)
                centroids_mod = centroids.clone()
                centroids_mod[j] = c_j_excl

                # Cosine similarities
                sims = torch.matmul(centroids_mod, e_ji)  # (N,)
                sims = self.w * sims + self.b

                # Softmax loss: -s_{j} + log(sum_k exp(s_k))
                loss += -sims[j] + torch.logsumexp(sims, dim=0)

        loss = loss / (N * M)
        return loss


class GE2ELossVectorized(nn.Module):
    """
    Vectorized GE2E loss — much faster than the loop version above.
    """

    def __init__(self, init_w: float = 10.0, init_b: float = -5.0):
        super().__init__()
        self.w = nn.Parameter(torch.tensor(init_w))
        self.b = nn.Parameter(torch.tensor(init_b))

    def forward(
        self,
        embeddings: torch.Tensor,
        N: int,
        M: int,
    ) -> torch.Tensor:
        """
        Args:
            embeddings: (N*M, D) L2-normalized
            N: speakers per batch
            M: utterances per speaker
        Returns:
            scalar loss
        """
        # Reshape: (N, M, D)
        emb = embeddings.reshape(N, M, -1)

        # Full centroids: (N, D)
        centroids = emb.mean(dim=1)  # (N, D)

        # Leave-one-out centroids: (N, M, D)
        # c_{j}^{-i} = (M * c_j - e_{j,i}) / (M - 1)
        centroids_excl = (
            centroids.unsqueeze(1) * M - emb
        ) / (M - 1)  # (N, M, D)

        # Normalize
        centroids_norm = F.normalize(centroids, p=2, dim=1)  # (N, D)
        centroids_excl_norm = F.normalize(centroids_excl, p=2, dim=2)  # (N, M, D)

        # Similarity of each embedding to ALL centroids: (N, M, N)
        # For off-diagonal (k != j): use centroids_norm[k]
        # For diagonal (k == j): use centroids_excl_norm[j, i]

        # Step 1: all-pairs cosine similarity using full centroids
        # emb: (N, M, D), centroids_norm: (N, D)
        # sim[j, i, k] = cos(emb[j,i], centroids_norm[k])
        sim_full = torch.einsum("nmd,kd->nmk", emb, centroids_norm)  # (N, M, N)

        # Step 2: diagonal correction — replace sim[j, i, j] with leave-one-out
        # cos(emb[j,i], centroids_excl_norm[j,i])
        sim_excl = torch.sum(
            emb * centroids_excl_norm, dim=2
        )  # (N, M) — cosine for same speaker

        # Replace diagonal entries
        sim = sim_full.clone()
        for j in range(N):
            sim[j, :, j] = sim_excl[j, :]

        # Scale
        sim = self.w * sim + self.b  # (N, M, N)

        # Softmax loss: for each (j, i), target is speaker j
        # L[j, i] = -sim[j, i, j] + logsumexp(sim[j, i, :])
        target = torch.arange(N, device=embeddings.device).unsqueeze(1).expand(N, M)
        # Reshape sim to (N*M, N) and target to (N*M,)
        sim_flat = sim.reshape(N * M, N)
        target_flat = target.reshape(N * M)

        loss = F.cross_entropy(sim_flat, target_flat)
        return loss
