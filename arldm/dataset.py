"""
Dataset loading utilities for ARLDM.

Two data sources are supported:

1. **Legacy ``.mat`` files** (citeseer, ACM, Flickr) – loaded with
   :mod:`scipy.io`.
2. **PyGOD datasets** (inj_cora, inj_amazon, reddit, books, …) – loaded
   through :func:`pygod.utils.load_data`.

Both loaders return a normalised adjacency matrix, a node-feature matrix,
a binary anomaly-label vector, and the raw (self-loop) adjacency matrix.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
from pygod.utils import load_data
from torch_geometric.data import Data
from torch_geometric.transforms import NormalizeFeatures
from torch_geometric.utils import to_dense_adj

_NORMALIZE = NormalizeFeatures()

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

_MatReturn = Tuple[
    np.ndarray,  # adj_norm  – symmetrically normalised dense adjacency
    np.ndarray,  # feat      – dense node feature matrix
    np.ndarray,  # label     – flat integer label vector
    np.ndarray,  # adj       – dense adjacency with self-loops
]

_PygReturn = Tuple[
    np.ndarray,                    # adj_norm
    torch.Tensor,                  # feat
    torch.Tensor,                  # label (bool)
    torch.Tensor,                  # adj (dense, with self-loops)
    torch.Tensor,                  # edge_index
    Union[torch.Tensor, int],      # normal_labels               (1 sentinel if N/A)
    Union[torch.Tensor, int],      # structural_labels           (1 sentinel if N/A)
    Union[torch.Tensor, int],      # contextual_labels           (1 sentinel if N/A)
    Union[torch.Tensor, int],      # structural_labels_combined  (1 sentinel if N/A)
    Union[torch.Tensor, int],      # contextual_labels_combined  (1 sentinel if N/A)
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_adj(adj: Union[np.ndarray, sp.spmatrix]) -> sp.coo_matrix:
    """Symmetrically normalise an adjacency matrix.

    Computes :math:`\\hat{A} = D^{-1/2}\\,A\\,D^{-1/2}`.

    Parameters
    ----------
    adj:
        Sparse or dense adjacency matrix (already containing self-loops).

    Returns
    -------
    sp.coo_matrix
        Normalised adjacency in COO sparse format.
    """
    adj = sp.coo_matrix(adj)
    rowsum = np.array(adj.sum(axis=1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.0
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    return adj.dot(d_mat_inv_sqrt).T.dot(d_mat_inv_sqrt).tocoo()


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------

def load_mat(dataset: str, data_dir: str = "datasets") -> _MatReturn:
    """Load a graph dataset stored as a ``.mat`` file.

    Parameters
    ----------
    dataset:
        Dataset name without the ``.mat`` extension.
    data_dir:
        Directory that contains the ``.mat`` files.

    Returns
    -------
    adj_norm : np.ndarray  Shape (N, N).  Symmetrically normalised adjacency.
    feat     : np.ndarray  Shape (N, F).  Node feature matrix.
    label    : np.ndarray  Shape (N,).    Binary anomaly labels.
    adj      : np.ndarray  Shape (N, N).  Adjacency matrix with self-loops.
    """
    mat_path = Path(data_dir) / f"{dataset}.mat"
    data_mat = sio.loadmat(str(mat_path))

    adj: sp.spmatrix = data_mat["Network"]
    feat: sp.spmatrix = data_mat["Attributes"]
    label: np.ndarray = data_mat["Label"].flatten()

    adj_with_loops = adj + sp.eye(adj.shape[0])
    adj_norm = normalize_adj(adj_with_loops).toarray()
    adj_dense = adj_with_loops.toarray()
    feat_dense = feat.toarray()

    return adj_norm, feat_dense, label, adj_dense


def load_dataset(dataset: str) -> _PygReturn:
    """Load a graph anomaly-detection dataset via PyGOD.

    Parameters
    ----------
    dataset:
        Name recognised by :func:`pygod.utils.load_data` (e.g. ``"inj_cora"``).

    Returns
    -------
    A 10-tuple as described in :data:`_PygReturn`.
    For datasets that are **not** ``inj_cora`` / ``inj_amazon`` the last five
    elements are the integer sentinel ``1``.
    """
    raw: Data = load_data(dataset)
    y: torch.Tensor = raw.y.bool()
    edge_index: torch.Tensor = raw.edge_index

    raw = _NORMALIZE(raw)

    # Build dense adjacency with self-loops
    adj_matrix = to_dense_adj(edge_index).squeeze(0)
    adj = adj_matrix + torch.eye(adj_matrix.shape[0])
    adj_norm = normalize_adj(adj.numpy()).toarray()

    feat: torch.Tensor = raw.x
    label: torch.Tensor = y

    if dataset in ("inj_cora", "inj_amazon"):
        contextual_labels = (raw.y >> 0 & 1).bool()
        structural_labels = (raw.y >> 1 & 1).bool()
        normal_labels = ~y
        structural_labels_combined = structural_labels[structural_labels | normal_labels]
        contextual_labels_combined = contextual_labels[contextual_labels | normal_labels]
        return (
            adj_norm, feat, label, adj, edge_index,
            normal_labels, structural_labels, contextual_labels,
            structural_labels_combined, contextual_labels_combined,
        )

    return adj_norm, feat, label, adj, edge_index, 1, 1, 1, 1, 1
