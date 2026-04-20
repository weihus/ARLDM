"""
Centralised hyper-parameter and diffusion-schedule configuration for ARLDM.

All dataset-specific constants and noise-schedule helpers live here so that
training scripts and the inference script share a single source of truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Dataset catalogues
# ---------------------------------------------------------------------------

#: Datasets stored as ``.mat`` files (not available via pygod).
MAT_DATASETS: List[str] = ["citeseer", "ACM", "Flickr"]

#: Datasets that use a single-layer attribute decoder.
ONE_LAYER_DATASETS: List[str] = ["reddit", "Flickr", "books"]

#: Datasets with both structural and contextual anomaly sub-labels.
STR_CON_DATASETS: List[str] = ["inj_cora", "inj_amazon"]

# ---------------------------------------------------------------------------
# Phase-1 hyper-parameters  (GraphPair / PairNorm GAE)
# ---------------------------------------------------------------------------

DROPOUT_PN: Dict[str, float] = {
    "reddit":     0.5,
    "inj_cora":   0.8,
    "inj_amazon": 0.6,
    "citeseer":   0.3,
    "Flickr":     0.1,
    "books":      0.8,
    "ACM":        0.4,
}

LR_PN: Dict[str, float] = {
    "reddit":     1e-3,
    "inj_cora":   1e-3,
    "inj_amazon": 1e-4,
    "citeseer":   1e-3,
    "Flickr":     1e-5,
    "books":      1e-3,
    "ACM":        1e-4,
}

# ---------------------------------------------------------------------------
# Phase-2 hyper-parameters  (GraphAE + MLPDiffusion)
# ---------------------------------------------------------------------------

DROPOUT_DM: Dict[str, float] = {
    "reddit":     0.2,
    "inj_cora":   0.6,
    "inj_amazon": 0.8,
    "citeseer":   0.2,
    "Flickr":     0.2,
    "books":      0.8,
    "ACM":        0.6,
}

LR_DM: Dict[str, float] = {
    "reddit":     1e-6,
    "inj_cora":   1e-5,
    "inj_amazon": 1e-6,
    "citeseer":   1e-5,
    "Flickr":     1e-3,
    "books":      1e-4,
    "ACM":        1e-3,
}

# ---------------------------------------------------------------------------
# Inference hyper-parameters
# ---------------------------------------------------------------------------

#: Per-dataset cosine-similarity threshold that triggers the fusion step.
ANOMALY_THRESHOLD: Dict[str, float] = {
    "reddit":     0.52,
    "inj_cora":   0.56,
    "inj_amazon": 0.56,
    "citeseer":   0.36,
    "Flickr":     0.42,
    "books":      0.50,
    "ACM":        0.35,
}

# ---------------------------------------------------------------------------
# Shared architectural constant
# ---------------------------------------------------------------------------

HIDDEN_SIZE: int = 64

# ---------------------------------------------------------------------------
# Diffusion noise schedule
# ---------------------------------------------------------------------------


@dataclass
class DiffusionParams:
    """Pre-computed tensors for a linear-beta noise schedule.

    All tensors have shape ``(timesteps,)`` and are initially on CPU.
    Call :meth:`to` to move them to a target device before training.
    """

    alphas: torch.Tensor
    alphas_cumprod: torch.Tensor
    alphas_bar_sqrt: torch.Tensor
    alphas_cumprod_prev: torch.Tensor
    sqrt_recip_alphas: torch.Tensor
    sqrt_alphas_cumprod: torch.Tensor
    one_minus_alphas_bar_sqrt: torch.Tensor
    betas: torch.Tensor

    def to(self, device: torch.device) -> "DiffusionParams":
        """Move every tensor in-place to *device* and return ``self``."""
        for field in self.__dataclass_fields__:
            setattr(self, field, getattr(self, field).to(device))
        return self


def linear_beta_schedule(timesteps: int) -> torch.Tensor:
    """Return a linearly-spaced beta schedule of length *timesteps*."""
    return torch.linspace(0.0001, 0.02, timesteps)


def init_diffusion_params(timesteps: int = 500) -> DiffusionParams:
    """Compute and return all diffusion schedule tensors.

    Parameters
    ----------
    timesteps:
        Total number of noise steps *T*.

    Returns
    -------
    DiffusionParams
        A dataclass holding all pre-computed schedule tensors on CPU.
    """
    betas = linear_beta_schedule(timesteps)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)

    return DiffusionParams(
        alphas=alphas,
        alphas_cumprod=alphas_cumprod,
        alphas_bar_sqrt=torch.sqrt(alphas_cumprod),
        alphas_cumprod_prev=alphas_cumprod_prev,
        sqrt_recip_alphas=torch.sqrt(1.0 / alphas),
        sqrt_alphas_cumprod=torch.sqrt(alphas_cumprod),
        one_minus_alphas_bar_sqrt=torch.sqrt(1.0 - alphas_cumprod),
        betas=betas,
    )
