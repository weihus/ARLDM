"""
Phase 1 – Train the PairNorm Graph Autoencoder (GraphPair).

The trained model encodes graph structure and node features into latent
embeddings that are later consumed by the diffusion model (phase 2).

Usage
-----
    python train_gae_pn.py --dataset inj_cora --seed 42 --beta 0.8

The checkpoint is saved to ``<save-dir>/Graph_pair.pt``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
from sklearn.metrics import roc_auc_score

from arldm.config import DROPOUT_PN, LR_PN, MAT_DATASETS, HIDDEN_SIZE
from arldm.dataset import load_dataset, load_mat
from arldm.models import GraphPair
from arldm.utils import reconstruction_loss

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
        description="Phase 1: train the PairNorm Graph Autoencoder (GraphPair).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset", required=True, choices=sorted(DROPOUT_PN),
        help="Target graph dataset.",
    )
    p.add_argument("--seed", type=int, default=42, help="Global random seed.")
    p.add_argument(
        "--beta", type=float, default=0.8,
        help="Attribute-loss weight α ∈ [0, 1].  "
             "0 → structure only;  1 → attribute only.",
    )
    p.add_argument("--epochs", type=int, default=100, help="Number of training epochs.")
    p.add_argument(
        "--save-dir", default=".",
        help="Directory in which to save Graph_pair.pt.",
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
    """Return (adj_norm, feat, label, adj_label) tensors on *device*."""
    if dataset in MAT_DATASETS:
        adj_norm_np, feat_np, label, adj_label_np = load_mat(dataset)
        adj_label = torch.FloatTensor(adj_label_np)
        feat = torch.FloatTensor(feat_np)
        adj_norm = torch.FloatTensor(adj_norm_np)
    else:
        adj_norm_np, feat_t, label, adj_label_t, *_ = load_dataset(dataset)
        adj_label = torch.FloatTensor(adj_label_t) if not isinstance(adj_label_t, torch.Tensor) else adj_label_t.float()
        feat = feat_t.float() if isinstance(feat_t, torch.Tensor) else torch.FloatTensor(feat_t)
        adj_norm = torch.FloatTensor(adj_norm_np)

    return (
        adj_norm.to(device),
        feat.to(device),
        label,
        adj_label.to(device),
    )


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(args: argparse.Namespace) -> None:
    """Run the full phase-1 training loop."""
    device = _resolve_device(args.device)
    logger.info("Device: %s", device)

    adj_norm, feat, label, adj_label = _load_data(args.dataset, device)
    logger.info(
        "Dataset '%s' loaded — nodes: %d, features: %d",
        args.dataset, feat.size(0), feat.size(1),
    )

    model = GraphPair(
        feat_size=feat.size(1),
        hidden_size=HIDDEN_SIZE,
        dropout=DROPOUT_PN[args.dataset],
        dataset=args.dataset,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LR_PN[args.dataset])
    save_path = Path(args.save_dir) / "Graph_pair.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()

        struct_hat, feat_hat = model(feat, adj_norm)
        cost, _, _ = reconstruction_loss(adj_label, struct_hat, feat, feat_hat, alpha=args.beta)
        torch.mean(cost).backward()
        optimizer.step()

        if epoch % 10 == 0:
            model.eval()
            with torch.no_grad():
                struct_hat, feat_hat = model(feat, adj_norm)
                cost, struct_loss, feat_loss = reconstruction_loss(
                    adj_label, struct_hat, feat, feat_hat, alpha=args.beta
                )
            score = cost.detach().cpu().numpy()
            auc = roc_auc_score(label, score)
            logger.info(
                "Epoch %3d/%d | AUC: %.4f | struct_loss: %.4f | feat_loss: %.4f",
                epoch, args.epochs, auc, struct_loss.item(), feat_loss.item(),
            )

    torch.save({"state_dict": model.state_dict()}, save_path)
    logger.info("Checkpoint saved → %s", save_path)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = _build_parser().parse_args()
    _set_seed(args.seed)
    train(args)


if __name__ == "__main__":
    main()
