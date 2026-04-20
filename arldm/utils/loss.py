"""
Reconstruction loss for graph autoencoders.
"""

from __future__ import annotations

from typing import Tuple

import torch


def reconstruction_loss(
    adj: torch.Tensor,
    struct_hat: torch.Tensor,
    feat: torch.Tensor,
    feat_hat: torch.Tensor,
    alpha: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-node weighted reconstruction loss.

    Combines structure and attribute reconstruction errors as::

        cost_i = alpha * attr_err_i + (1 - alpha) * struct_err_i

    Parameters
    ----------
    adj:
        Ground-truth adjacency matrix  (N × N).
    struct_hat:
        Reconstructed adjacency matrix (N × N).
    feat:
        Ground-truth node features     (N × F).
    feat_hat:
        Reconstructed node features    (N × F).
    alpha:
        Weight of the attribute term in [0, 1].

    Returns
    -------
    cost        : Per-node weighted loss  (N,).
    struct_cost : Scalar mean structure loss.
    attr_cost   : Scalar mean attribute loss.
    """
    attr_errors = torch.sqrt(torch.sum(torch.pow(feat_hat - feat, 2), dim=1))
    attr_cost = torch.mean(attr_errors)

    struct_errors = torch.sqrt(torch.sum(torch.pow(struct_hat - adj, 2), dim=1))
    struct_cost = torch.mean(struct_errors)

    cost = alpha * attr_errors + (1.0 - alpha) * struct_errors
    return cost, struct_cost, attr_cost
