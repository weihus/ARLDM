"""
MLP-based denoising network for the latent diffusion model.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from arldm.models.layers import PositionalEmbedding


class MLPDiffusion(nn.Module):
    """MLP denoising network used in the latent diffusion stage.

    Given a noised latent vector :math:`z_t` and its time-step *t*, the
    network predicts the noise :math:`\\epsilon` that was added.

    Parameters
    ----------
    d_in:
        Dimensionality of the latent input.  Must match the hidden size of
        the Graph Autoencoder (typically 64).
    dim_t:
        Internal time-embedding / hidden dimensionality (default 512).
    """

    def __init__(self, d_in: int, dim_t: int = 512) -> None:
        super().__init__()
        self.dim_t = dim_t

        self.proj = nn.Linear(d_in, dim_t)
        self.mlp = nn.Sequential(
            nn.Linear(dim_t, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t * 2),
            nn.SiLU(),
            nn.Linear(dim_t * 2, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, d_in),
        )
        self.map_noise = PositionalEmbedding(num_channels=dim_t)
        self.time_embed = nn.Sequential(
            nn.Linear(dim_t, dim_t),
            nn.SiLU(),
            nn.Linear(dim_t, dim_t),
        )

    def forward(self, x: torch.Tensor, noise_labels: torch.Tensor) -> torch.Tensor:
        """Predict the noise component from a noised latent and time-step.

        Parameters
        ----------
        x:
            Noised latent vectors of shape ``(N, d_in)``.
        noise_labels:
            Integer time-step indices of shape ``(N,)``.

        Returns
        -------
        torch.Tensor
            Predicted noise of shape ``(N, d_in)``.
        """
        emb = self.map_noise(noise_labels)
        emb = emb.reshape(emb.shape[0], 2, -1).flip(1).reshape(*emb.shape)
        emb = self.time_embed(emb)
        x = self.proj(x) + emb
        return self.mlp(x)
