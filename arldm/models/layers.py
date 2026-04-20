"""
Elementary graph-neural-network building blocks used by the ARLDM models.

Classes
-------
GraphConvolution    – Single GCN layer (Kipf & Welling, 2017).
PairNorm            – Pairwise normalisation (Zhao & Akoglu, ICLR 2020).
PositionalEmbedding – Sinusoidal time-step embedding for the diffusion model.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from torch.nn.modules.module import Module
from torch.nn.parameter import Parameter


class GraphConvolution(Module):
    """Single graph convolutional layer.

    Computes :math:`H^{(l+1)} = \\hat{A}\\,H^{(l)}\\,W^{(l)} + b^{(l)}`.

    Parameters
    ----------
    in_features:
        Input feature dimensionality.
    out_features:
        Output embedding dimensionality.
    bias:
        Whether to add a learnable bias term.

    References
    ----------
    Kipf, T. N. & Welling, M. (2017). Semi-supervised classification with
    graph convolutional networks. *ICLR*.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = Parameter(torch.FloatTensor(in_features, out_features))
        self.bias: Parameter | None
        if bias:
            self.bias = Parameter(torch.FloatTensor(out_features))
        else:
            self.register_parameter("bias", None)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        stdv = 1.0 / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:  # noqa: D102
        support = torch.mm(x, self.weight)
        output = torch.spmm(adj, support)
        if self.bias is not None:
            return output + self.bias
        return output

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.in_features} → {self.out_features})"


class PairNorm(nn.Module):
    """Pairwise normalisation for deep GNNs.

    Parameters
    ----------
    mode:
        Normalisation variant.  One of ``'None'``, ``'PN'``, ``'PN-SI'``,
        ``'PN-SCS'``.
    scale:
        Scaling factor *s*.

    References
    ----------
    Zhao, L. & Akoglu, L. (2020). PairNorm: Tackling oversmoothing in GNNs.
    *ICLR*.
    """

    _VALID_MODES = frozenset({"None", "PN", "PN-SI", "PN-SCS"})

    def __init__(self, mode: str = "PN", scale: float = 1.0) -> None:
        if mode not in self._VALID_MODES:
            raise ValueError(
                f"mode must be one of {sorted(self._VALID_MODES)}, got {mode!r}"
            )
        super().__init__()
        self.mode = mode
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        if self.mode == "None":
            return x

        col_mean = x.mean(dim=0)

        if self.mode == "PN":
            x = x - col_mean
            rownorm_mean = (1e-6 + x.pow(2).sum(dim=1).mean()).sqrt()
            return self.scale * x / rownorm_mean

        if self.mode == "PN-SI":
            x = x - col_mean
            rownorm_individual = (1e-6 + x.pow(2).sum(dim=1, keepdim=True)).sqrt()
            return self.scale * x / rownorm_individual

        # PN-SCS
        rownorm_individual = (1e-6 + x.pow(2).sum(dim=1, keepdim=True)).sqrt()
        return self.scale * x / rownorm_individual - col_mean

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(mode={self.mode!r}, scale={self.scale})"


class PositionalEmbedding(nn.Module):
    """Sinusoidal positional / time-step embedding.

    Transforms a scalar time-step into a dense vector via interleaved cosine
    and sine projections at logarithmically-spaced frequencies.

    Parameters
    ----------
    num_channels:
        Output embedding dimensionality (must be even).
    max_positions:
        Controls the frequency range of the sinusoids.
    endpoint:
        Whether to include the upper endpoint in the frequency grid.
    """

    def __init__(
        self,
        num_channels: int,
        max_positions: int = 10_000,
        endpoint: bool = False,
    ) -> None:
        super().__init__()
        self.num_channels = num_channels
        self.max_positions = max_positions
        self.endpoint = endpoint

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # noqa: D102
        freqs = torch.arange(
            start=0,
            end=self.num_channels // 2,
            dtype=torch.float32,
            device=x.device,
        )
        freqs = freqs / (self.num_channels // 2 - (1 if self.endpoint else 0))
        freqs = (1.0 / self.max_positions) ** freqs
        x = x.ger(freqs.to(x.dtype))
        return torch.cat([x.cos(), x.sin()], dim=1)
