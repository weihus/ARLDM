"""
Graph Autoencoder models for ARLDM.

Public classes
--------------
GraphAE    – Vanilla Graph Autoencoder used in training phase 2.
GraphPair  – PairNorm Graph Autoencoder used in training phase 1.

Both models expose the same ``encode`` / ``decode`` / ``forward`` interface
and return ``(struct_reconstructed, attr_reconstructed)`` from ``decode``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from arldm.config import ONE_LAYER_DATASETS
from arldm.models.layers import GraphConvolution, PairNorm


# ---------------------------------------------------------------------------
# Encoders
# ---------------------------------------------------------------------------


class _Encoder(nn.Module):
    """Two-layer GCN encoder without normalisation."""

    def __init__(self, in_features: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.gc1 = GraphConvolution(in_features, hidden_size)
        self.gc2 = GraphConvolution(hidden_size, hidden_size)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.gc2(x, adj))
        return x


class _EncoderNorm(nn.Module):
    """Two-layer GCN encoder with PairNorm (PN-SCS) regularisation."""

    def __init__(self, in_features: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.gc1 = GraphConvolution(in_features, hidden_size)
        self.gc2 = GraphConvolution(hidden_size, hidden_size)
        self.dropout = dropout
        self.norm = PairNorm(mode="PN-SCS", scale=2.0)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.norm(self.gc1(x, adj)))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.gc2(x, adj))
        return x


# ---------------------------------------------------------------------------
# Decoders
# ---------------------------------------------------------------------------


class _AttributeDecoder(nn.Module):
    """Two-layer GCN attribute decoder."""

    def __init__(self, in_features: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.gc1 = GraphConvolution(hidden_size, hidden_size)
        self.gc2 = GraphConvolution(hidden_size, in_features)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        return F.relu(self.gc2(x, adj))


class _AttributeDecoderNorm(nn.Module):
    """Single-layer GCN attribute decoder for large / dense datasets."""

    def __init__(self, in_features: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.gc1 = GraphConvolution(hidden_size, in_features)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        return F.relu(self.gc1(x, adj))


class _StructureDecoder(nn.Module):
    """Inner-product structure decoder with a GCN pre-projection."""

    def __init__(self, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.gc1 = GraphConvolution(hidden_size, hidden_size)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.gc1(x, adj))
        x = F.dropout(x, self.dropout, training=self.training)
        return x @ x.T


# ---------------------------------------------------------------------------
# Public autoencoder wrappers
# ---------------------------------------------------------------------------


class GraphAE(nn.Module):
    """Vanilla Graph Autoencoder (used in training phase 2 – diffusion).

    Parameters
    ----------
    feat_size:
        Input node-feature dimensionality *F*.
    hidden_size:
        Latent embedding dimensionality *H*.
    dropout:
        Dropout probability applied during training.
    """

    def __init__(self, feat_size: int, hidden_size: int, dropout: float) -> None:
        super().__init__()
        self.encoder = _Encoder(feat_size, hidden_size, dropout)
        self.attr_decoder = _AttributeDecoder(feat_size, hidden_size, dropout)
        self.struct_decoder = _StructureDecoder(hidden_size, dropout)

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Encode node features into latent embeddings."""
        self.emb = self.encoder(x, adj)
        return self.emb

    def decode(
        self, z: torch.Tensor, adj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode latent embeddings.

        Returns
        -------
        struct_hat : torch.Tensor  Reconstructed adjacency  (N × N).
        attr_hat   : torch.Tensor  Reconstructed features   (N × F).
        """
        return self.struct_decoder(z, adj), self.attr_decoder(z, adj)

    def forward(
        self, x: torch.Tensor, adj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full encode-decode pass.  Returns ``(struct_hat, attr_hat)``."""
        z = self.encode(x, adj)
        return self.decode(z, adj)


class GraphPair(nn.Module):
    """PairNorm Graph Autoencoder (used in training phase 1).

    Identical interface to :class:`GraphAE` but uses :class:`_EncoderNorm`
    and adapts the attribute decoder based on the dataset.

    Parameters
    ----------
    feat_size:
        Input node-feature dimensionality *F*.
    hidden_size:
        Latent embedding dimensionality *H*.
    dropout:
        Dropout probability applied during training.
    dataset:
        Dataset name – determines whether to use the single-layer decoder
        (for datasets in :data:`arldm.config.ONE_LAYER_DATASETS`).
    """

    def __init__(
        self,
        feat_size: int,
        hidden_size: int,
        dropout: float,
        dataset: str,
    ) -> None:
        super().__init__()
        self.encoder = _EncoderNorm(feat_size, hidden_size, dropout)
        if dataset in ONE_LAYER_DATASETS:
            self.attr_decoder = _AttributeDecoderNorm(feat_size, hidden_size, dropout)
        else:
            self.attr_decoder = _AttributeDecoder(feat_size, hidden_size, dropout)
        self.struct_decoder = _StructureDecoder(hidden_size, dropout)

    def encode(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        """Encode node features into latent embeddings."""
        self.emb = self.encoder(x, adj)
        return self.emb

    def decode(
        self, z: torch.Tensor, adj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode latent embeddings.

        Returns
        -------
        struct_hat : torch.Tensor  Reconstructed adjacency  (N × N).
        attr_hat   : torch.Tensor  Reconstructed features   (N × F).
        """
        return self.struct_decoder(z, adj), self.attr_decoder(z, adj)

    def forward(
        self, x: torch.Tensor, adj: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Full encode-decode pass.  Returns ``(struct_hat, attr_hat)``."""
        z = self.encode(x, adj)
        return self.decode(z, adj)
