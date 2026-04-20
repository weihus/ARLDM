"""
Diffusion-model sampling and training operations for ARLDM.

All functions operate on PyTorch tensors and are device-agnostic.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Forward process  (data → noise)
# ---------------------------------------------------------------------------


def q_sample(
    x_0: torch.Tensor,
    t: int,
    alphas_bar_sqrt: torch.Tensor,
    one_minus_alphas_bar_sqrt: torch.Tensor,
) -> torch.Tensor:
    """Sample :math:`x_t` from :math:`x_0` at diffusion step *t*.

    Applies the closed-form forward noising:

    .. math::

        x_t = \\sqrt{\\bar{\\alpha}_t}\\,x_0
              + \\sqrt{1 - \\bar{\\alpha}_t}\\,\\epsilon,
        \\quad \\epsilon \\sim \\mathcal{N}(0, I).

    Parameters
    ----------
    x_0:
        Clean latent vectors (N, D).
    t:
        Integer time-step index.
    alphas_bar_sqrt:
        Pre-computed :math:`\\sqrt{\\bar{\\alpha}_t}` schedule.
    one_minus_alphas_bar_sqrt:
        Pre-computed :math:`\\sqrt{1 - \\bar{\\alpha}_t}` schedule.

    Returns
    -------
    torch.Tensor
        Noised latent :math:`x_t` of shape (N, D).
    """
    noise = torch.randn_like(x_0)
    return alphas_bar_sqrt[t] * x_0 + one_minus_alphas_bar_sqrt[t] * noise


# ---------------------------------------------------------------------------
# Reverse process  (noise → data)
# ---------------------------------------------------------------------------


def _xt_to_x0(
    xt: torch.Tensor,
    t: torch.Tensor,
    model: nn.Module,
    alphas_bar_sqrt: torch.Tensor,
    one_minus_alphas_bar_sqrt: torch.Tensor,
) -> torch.Tensor:
    """Estimate :math:`x_0` from :math:`x_t` using the predicted noise.

    .. math::

        \\hat{x}_0 = \\frac{x_t - \\sqrt{1-\\bar{\\alpha}_t}\\,\\epsilon_\\theta(x_t, t)}
                          {\\sqrt{\\bar{\\alpha}_t}}
    """
    with torch.no_grad():
        eps_pred = model(xt, t)
    return (xt - one_minus_alphas_bar_sqrt[t] * eps_pred) / alphas_bar_sqrt[t]


def p_sample(
    model: nn.Module,
    x: torch.Tensor,
    t: int,
    betas: torch.Tensor,
    one_minus_alphas_bar_sqrt: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """One reverse-diffusion step: sample :math:`x_{t-1}` given :math:`x_t`.

    Parameters
    ----------
    model:
        Trained noise-prediction network.
    x:
        Current noised latent :math:`x_t` of shape (N, D).
    t:
        Integer time-step index.
    betas:
        Beta schedule tensor.
    one_minus_alphas_bar_sqrt:
        Pre-computed :math:`\\sqrt{1 - \\bar{\\alpha}_t}` schedule.
    device:
        Target device.

    Returns
    -------
    torch.Tensor
        Denoised sample :math:`x_{t-1}` of shape (N, D).
    """
    t_tensor = torch.tensor([t], device=device)
    coeff = betas[t_tensor] / one_minus_alphas_bar_sqrt[t_tensor]

    with torch.no_grad():
        eps_pred = model(x, t_tensor)

    mean = (1.0 / (1.0 - betas[t_tensor]).sqrt()) * (x - coeff * eps_pred)

    if t > 0:
        return mean + betas[t_tensor].sqrt() * torch.randn_like(x)
    return mean


def p_sample_loop(
    model: nn.Module,
    shape: torch.Tensor,
    n_steps: torch.Tensor,
    betas: torch.Tensor,
    one_minus_alphas_bar_sqrt: torch.Tensor,
    device: torch.device,
) -> List[torch.Tensor]:
    """Full reverse-diffusion loop: recover :math:`x_0` from Gaussian noise.

    Parameters
    ----------
    model:
        Trained noise-prediction network.
    shape:
        Reference tensor used only to determine ``(N, D)`` shape.
    n_steps:
        Number of denoising steps as a scalar tensor.
    betas, one_minus_alphas_bar_sqrt:
        Noise-schedule tensors on the correct device.
    device:
        Target device.

    Returns
    -------
    List[torch.Tensor]
        Sequence ``[x_T, x_{T-1}, ..., x_0]`` of length ``n_steps + 1``.
    """
    cur_x = torch.randn(shape.size(0), shape.size(1), device=device)
    x_seq: List[torch.Tensor] = [cur_x]
    for i in reversed(range(int(n_steps.item()))):
        cur_x = p_sample(model, cur_x, i, betas, one_minus_alphas_bar_sqrt, device)
        x_seq.append(cur_x)
    return x_seq


# ---------------------------------------------------------------------------
# Training objective
# ---------------------------------------------------------------------------


def diffusion_loss(
    model: nn.Module,
    x_0: torch.Tensor,
    alphas_bar_sqrt: torch.Tensor,
    one_minus_alphas_bar_sqrt: torch.Tensor,
    n_steps: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Compute the simplified diffusion training loss (noise prediction MSE).

    Samples a random time-step *t* for each element of the batch using an
    antithetic scheme (pairing *t* with *T-1-t*) to reduce variance, then
    returns the mean squared error between the true and predicted noise.

    Parameters
    ----------
    model:
        Noise-prediction network.
    x_0:
        Clean latent vectors (N, D).
    alphas_bar_sqrt, one_minus_alphas_bar_sqrt:
        Pre-computed schedule tensors.
    n_steps:
        Number of diffusion steps as a scalar tensor.
    device:
        Target device.

    Returns
    -------
    torch.Tensor
        Scalar loss value.
    """
    batch_size = x_0.shape[0]
    n = int(n_steps.item())

    half = batch_size // 2
    t = torch.randint(0, n, size=(half,), device=device)
    t = torch.cat([t, n_steps - 1 - t], dim=0)
    if batch_size % 2 != 0:
        t = torch.cat([t, torch.randint(0, n, size=(1,), device=device)], dim=0)
    t = t.unsqueeze(-1)

    eps = torch.randn_like(x_0)
    x_noisy = alphas_bar_sqrt[t] * x_0 + one_minus_alphas_bar_sqrt[t] * eps

    eps_pred = model(x_noisy, t.squeeze(-1))
    return (eps - eps_pred).pow(2).mean()


# ---------------------------------------------------------------------------
# Anomaly scoring
# ---------------------------------------------------------------------------


def cosine_anomaly_score(
    reverse_x: torch.Tensor,
    forward_x: torch.Tensor,
    t: int,
    model: nn.Module,
    device: torch.device,
    alphas_bar_sqrt: torch.Tensor,
    one_minus_alphas_bar_sqrt: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute per-node anomaly scores via cosine similarity.

    Compares the :math:`\\hat{x}_0` estimates derived from the forward and
    reverse diffusion trajectories.  A high score (close to 1) indicates
    that the node's local structure differs strongly between the two paths,
    suggesting anomalous behaviour.

    Parameters
    ----------
    reverse_x:
        Current reverse-trajectory latent :math:`x_t` (N, D).
    forward_x:
        Forward-noised latent at the same time-step (N, D).
    t:
        Integer time-step index.
    model:
        Noise-prediction network.
    device:
        Target device.
    alphas_bar_sqrt, one_minus_alphas_bar_sqrt:
        Schedule tensors.

    Returns
    -------
    avg_top10   : Scalar – mean anomaly score of the 10 highest-scoring nodes.
    per_node    : (N, 1) per-node anomaly scores in [0, 1].
    reverse_0   : :math:`\\hat{x}_0` from the reverse trajectory.
    forward_0   : :math:`\\hat{x}_0` from the forward trajectory.
    """
    t_tensor = torch.tensor([t], device=device)
    reverse_0 = _xt_to_x0(reverse_x, t_tensor, model, alphas_bar_sqrt, one_minus_alphas_bar_sqrt)
    forward_0 = _xt_to_x0(forward_x, t_tensor, model, alphas_bar_sqrt, one_minus_alphas_bar_sqrt)

    sim = nn.functional.cosine_similarity(reverse_0, forward_0, dim=1)
    anomaly_degree = 1.0 - (1.0 + sim) / 2.0
    avg_top10 = torch.mean(torch.topk(anomaly_degree, 10).values)
    return avg_top10, anomaly_degree.view(-1, 1), reverse_0, forward_0
