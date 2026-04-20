"""
Phase 2 – Train the Graph Autoencoder (GraphAE) and the MLP Diffusion model.

This script runs two sequential sub-stages:

  2a. Train GraphAE on reconstruction loss → saves ``Graph_ae.pt``.
  2b. Encode all nodes with GraphAE, then train MLPDiffusion on the latent
      space → saves ``diffusion.pt``.

Usage
-----
    python train_gae_dm.py --dataset inj_cora --seed 42 --alpha 0.5

Checkpoints are written to ``<save-dir>/Graph_ae.pt`` and
``<save-dir>/diffusion.pt``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from arldm.config import (
    DROPOUT_DM, LR_DM, MAT_DATASETS, HIDDEN_SIZE,
    init_diffusion_params,
)
from arldm.dataset import load_dataset, load_mat
from arldm.models import GraphAE, MLPDiffusion
from arldm.utils import reconstruction_loss, diffusion_loss, p_sample_loop

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Phase 2: train GraphAE + MLP Diffusion model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset", required=True, choices=sorted(DROPOUT_DM),
        help="Target graph dataset.",
    )
    p.add_argument("--seed", type=int, default=42, help="Global random seed.")
    p.add_argument(
        "--alpha", type=float, default=0.5,
        help="Attribute-loss weight for GraphAE training ∈ [0, 1].",
    )
    p.add_argument(
        "--ae-epochs", type=int, default=100,
        help="Training epochs for the Graph Autoencoder.",
    )
    p.add_argument(
        "--diff-epochs", type=int, default=1000,
        help="Training epochs for the diffusion model.",
    )
    p.add_argument(
        "--diff-lr", type=float, default=1e-3,
        help="Learning rate for the diffusion model.",
    )
    p.add_argument(
        "--diff-steps", type=int, default=100,
        help="Number of diffusion steps used during evaluation sampling.",
    )
    p.add_argument(
        "--timesteps", type=int, default=500,
        help="Total noise-schedule timesteps T.",
    )
    p.add_argument(
        "--save-dir", default=".",
        help="Directory in which to save Graph_ae.pt and diffusion.pt.",
    )
    p.add_argument(
        "--device", default=None,
        help="PyTorch device string (e.g. 'cuda:0', 'cpu'). "
             "Auto-detected if omitted.",
    )
    return p


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _resolve_device(requested: str | None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_data(dataset: str, device: torch.device):
    """Return ``(adj_norm, feat, label, adj_label)`` tensors on *device*."""
    if dataset in MAT_DATASETS:
        adj_norm_np, feat_np, label, adj_label_np = load_mat(dataset)
        adj_label = torch.FloatTensor(adj_label_np)
        feat = torch.FloatTensor(feat_np)
        adj_norm = torch.FloatTensor(adj_norm_np)
    else:
        adj_norm_np, feat_t, label, adj_label_t, *_ = load_dataset(dataset)
        adj_label = adj_label_t.float() if isinstance(adj_label_t, torch.Tensor) else torch.FloatTensor(adj_label_t)
        feat = feat_t.float() if isinstance(feat_t, torch.Tensor) else torch.FloatTensor(feat_t)
        adj_norm = torch.FloatTensor(adj_norm_np)

    return (
        adj_norm.to(device),
        feat.to(device),
        label,
        adj_label.to(device),
    )


# ---------------------------------------------------------------------------
# Sub-stage 2a: GraphAE
# ---------------------------------------------------------------------------

def train_gae(
    args: argparse.Namespace,
    device: torch.device,
    feat: torch.Tensor,
    adj_norm: torch.Tensor,
    adj_label: torch.Tensor,
    label,
) -> GraphAE:
    """Train the Graph Autoencoder and return the best model."""
    model = GraphAE(
        feat_size=feat.size(1),
        hidden_size=HIDDEN_SIZE,
        dropout=DROPOUT_DM[args.dataset],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR_DM[args.dataset])
    save_path = Path(args.save_dir) / "Graph_ae.pt"

    logger.info("--- Stage 2a: training GraphAE for %d epochs ---", args.ae_epochs)

    for epoch in range(1, args.ae_epochs + 1):
        model.train()
        optimizer.zero_grad()

        struct_hat, feat_hat = model(feat, adj_norm)
        cost, _, _ = reconstruction_loss(adj_label, struct_hat, feat, feat_hat, alpha=args.alpha)
        torch.mean(cost).backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                struct_hat, feat_hat = model(feat, adj_norm)
                cost, struct_loss, feat_loss = reconstruction_loss(
                    adj_label, struct_hat, feat, feat_hat, alpha=args.alpha
                )
            score = cost.detach().cpu().numpy()
            auc = roc_auc_score(label, score)
            logger.info(
                "[GAE] Epoch %3d/%d | AUC: %.4f | struct_loss: %.4f | feat_loss: %.4f",
                epoch, args.ae_epochs, auc, struct_loss.item(), feat_loss.item(),
            )

    torch.save({"state_dict": model.state_dict()}, save_path)
    logger.info("GAE checkpoint saved → %s", save_path)
    return model


# ---------------------------------------------------------------------------
# Sub-stage 2b: MLP Diffusion
# ---------------------------------------------------------------------------

def train_diffusion(
    args: argparse.Namespace,
    ae: GraphAE,
    device: torch.device,
    feat: torch.Tensor,
    adj_norm: torch.Tensor,
    adj_label: torch.Tensor,
    label,
    diff_params,
) -> None:
    """Train the MLP diffusion model on the GraphAE latent space."""
    num_steps = torch.tensor(args.diff_steps, device=device)

    mlp = MLPDiffusion(d_in=HIDDEN_SIZE).to(device)
    optimizer = torch.optim.Adam(mlp.parameters(), lr=args.diff_lr)

    save_path = Path(args.save_dir) / "diffusion.pt"
    logger.info(
        "--- Stage 2b: training MLPDiffusion for %d epochs ---", args.diff_epochs
    )

    for epoch in tqdm(range(args.diff_epochs), desc="Diffusion training"):
        ae.eval()
        with torch.no_grad():
            latents = ae.encode(feat, adj_norm)

        mlp.train()
        optimizer.zero_grad()
        loss = diffusion_loss(
            mlp, latents,
            diff_params.alphas_bar_sqrt,
            diff_params.one_minus_alphas_bar_sqrt,
            num_steps, device,
        )
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            mlp.eval()
            x_seq = p_sample_loop(
                mlp, latents, num_steps,
                diff_params.betas,
                diff_params.one_minus_alphas_bar_sqrt,
                device,
            )
            with torch.no_grad():
                struct_hat, feat_hat = ae.decode(x_seq[-1], adj_norm)
                cost, _, _ = reconstruction_loss(
                    adj_label, struct_hat, feat, feat_hat, alpha=args.alpha
                )
            score = cost.detach().cpu().numpy()
            auc = roc_auc_score(label, score)
            logger.info(
                "[Diffusion] Epoch %4d/%d | loss: %.6f | AUC: %.4f",
                epoch, args.diff_epochs, loss.item(), auc,
            )

    torch.save({"state_dict": mlp.state_dict()}, save_path)
    logger.info("Diffusion checkpoint saved → %s", save_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = _build_parser().parse_args()
    _set_seed(args.seed)

    device = _resolve_device(args.device)
    logger.info("Device: %s", device)

    diff_params = init_diffusion_params(args.timesteps).to(device)

    adj_norm, feat, label, adj_label = _load_data(args.dataset, device)
    logger.info(
        "Dataset '%s' loaded — nodes: %d, features: %d",
        args.dataset, feat.size(0), feat.size(1),
    )

    ae = train_gae(args, device, feat, adj_norm, adj_label, label)
    train_diffusion(args, ae, device, feat, adj_norm, adj_label, label, diff_params)


if __name__ == "__main__":
    main()
