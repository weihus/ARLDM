"""
Phase 3 – Inference: graph anomaly detection via forward/reverse diffusion.

Algorithm overview
------------------
1. Encode all nodes with the pre-trained GraphPair model.
2. Simultaneously run the forward (noise-adding) and reverse (denoising)
   diffusion processes from step T → 0.
3. At each step, compare the estimated :math:`x_0` from both trajectories
   using cosine similarity.  The first step where the average top-10
   anomaly score drops below the dataset threshold triggers a fusion:

       ``x_fused = sim * forward_x0 + (1 - sim) * reverse_x0``

4. Continue denoising the fused embedding until step 0.
5. Decode the final embedding with GraphPair and compute per-node
   reconstruction loss as the anomaly score.

Usage
-----
    python infer.py --dataset inj_cora --seed 42 --beta 0.8

Results are appended to ``<output-file>`` (default: ``results.txt``).
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from sklearn import metrics
from sklearn.metrics import roc_auc_score
from pygod.metric import eval_average_precision

from arldm.config import (
    ANOMALY_THRESHOLD, HIDDEN_SIZE, MAT_DATASETS, STR_CON_DATASETS,
    init_diffusion_params,
)
from arldm.dataset import load_dataset, load_mat
from arldm.models import GraphPair, MLPDiffusion
from arldm.utils import (
    cosine_anomaly_score, p_sample, q_sample, reconstruction_loss,
)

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
        description="Phase 3: graph anomaly detection via latent diffusion.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dataset", required=True, choices=sorted(ANOMALY_THRESHOLD),
        help="Target graph dataset.",
    )
    p.add_argument("--seed", type=int, default=42, help="Global random seed.")
    p.add_argument(
        "--beta", type=float, default=0.8,
        help="Attribute-loss weight used in the final reconstruction scoring.",
    )
    p.add_argument(
        "--diff-steps", type=int, default=100,
        help="Number of diffusion sampling steps (must match training).",
    )
    p.add_argument(
        "--timesteps", type=int, default=500,
        help="Total noise-schedule timesteps T (must match training).",
    )
    p.add_argument(
        "--checkpoint-dir", default=".",
        help="Directory containing Graph_pair.pt and diffusion.pt.",
    )
    p.add_argument(
        "--output-file", default="results.txt",
        help="File to which per-run results are appended.",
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
    """Return tensors and optional sub-label splits on *device*."""
    if dataset in MAT_DATASETS:
        adj_norm_np, feat_np, label, adj_label_np = load_mat(dataset)
        adj_label = torch.FloatTensor(adj_label_np).to(device)
        feat = torch.FloatTensor(feat_np).to(device)
        adj_norm = torch.FloatTensor(adj_norm_np).to(device)
        return feat, adj_norm, adj_label, label, None, None, None, None, None
    else:
        (
            adj_norm_np, feat_t, label, adj_label_t, _,
            normal_labels, structural_labels, contextual_labels,
            structural_labels_combined, contextual_labels_combined,
        ) = load_dataset(dataset)
        adj_label = adj_label_t.float() if isinstance(adj_label_t, torch.Tensor) else torch.FloatTensor(adj_label_t)
        feat = feat_t.float() if isinstance(feat_t, torch.Tensor) else torch.FloatTensor(feat_t)
        adj_norm = torch.FloatTensor(adj_norm_np)
        return (
            feat.to(device),
            adj_norm.to(device),
            adj_label.to(device),
            label,
            normal_labels, structural_labels, contextual_labels,
            structural_labels_combined, contextual_labels_combined,
        )


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

def run_inference(args: argparse.Namespace) -> None:
    """Execute the full phase-3 anomaly-detection pipeline."""
    device = _resolve_device(args.device)
    logger.info("Device: %s", device)

    ckpt_dir = Path(args.checkpoint_dir)

    # ── Diffusion schedule ────────────────────────────────────────────────
    diff_params = init_diffusion_params(args.timesteps).to(device)

    # ── Data ──────────────────────────────────────────────────────────────
    (
        feat, adj_norm, adj_label, label,
        normal_labels, structural_labels, contextual_labels,
        structural_labels_combined, contextual_labels_combined,
    ) = _load_data(args.dataset, device)

    logger.info(
        "Dataset '%s' loaded — nodes: %d, features: %d",
        args.dataset, feat.size(0), feat.size(1),
    )

    # ── GraphPair encoder ─────────────────────────────────────────────────
    gae_pair = GraphPair(
        feat_size=feat.size(1),
        hidden_size=HIDDEN_SIZE,
        dropout=0.0,          # dropout disabled during inference
        dataset=args.dataset,
    ).to(device)
    ckpt = torch.load(ckpt_dir / "Graph_pair.pt", map_location=device)
    gae_pair.load_state_dict(ckpt["state_dict"])
    gae_pair.eval()

    with torch.no_grad():
        latents = gae_pair.encode(feat, adj_norm)

    logger.info("Latent embeddings computed — shape: %s", tuple(latents.shape))

    # ── MLP diffusion model ───────────────────────────────────────────────
    mlp = MLPDiffusion(d_in=HIDDEN_SIZE).to(device)
    ckpt = torch.load(ckpt_dir / "diffusion.pt", map_location=device)
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.eval()

    # ── Forward / reverse sampling loop ──────────────────────────────────
    anomaly_threshold = ANOMALY_THRESHOLD[args.dataset]
    logger.info("Anomaly cosine threshold: %.4f", anomaly_threshold)

    # Initialise reverse trajectory at step T-1 = 99 (matching training)
    reverse_x = q_sample(
        latents, 99,
        diff_params.alphas_bar_sqrt,
        diff_params.one_minus_alphas_bar_sqrt,
    )

    xf: torch.Tensor | None = None
    best_step: int = 0

    for i in reversed(range(args.diff_steps)):
        # Forward-noised version at step i
        forward_x = q_sample(
            latents, i,
            diff_params.alphas_bar_sqrt,
            diff_params.one_minus_alphas_bar_sqrt,
        )
        # Reverse denoising step
        reverse_x = p_sample(
            mlp, reverse_x, i,
            diff_params.betas,
            diff_params.one_minus_alphas_bar_sqrt,
            device,
        )

        avg_score, similarity, reverse_0, forward_0 = cosine_anomaly_score(
            reverse_x, forward_x, i, mlp, device,
            diff_params.alphas_bar_sqrt,
            diff_params.one_minus_alphas_bar_sqrt,
        )
        logger.debug("Step %3d | avg anomaly score: %.6f", i, avg_score.item())

        if xf is None and torch.abs(avg_score) < anomaly_threshold:
            # Fuse forward and reverse x0 estimates weighted by per-node similarity
            best_step = i
            xf = similarity * forward_0 + (1.0 - similarity) * reverse_0
            logger.info("Fusion triggered at step %d (score=%.4f)", i, avg_score.item())
        elif xf is not None:
            # Continue denoising the fused embedding
            xf = p_sample(
                mlp, xf, i,
                diff_params.betas,
                diff_params.one_minus_alphas_bar_sqrt,
                device,
            )

    if xf is None:
        logger.warning(
            "Threshold never triggered — using final reverse embedding as fallback."
        )
        xf = reverse_x

    # ── Final anomaly scoring ─────────────────────────────────────────────
    with torch.no_grad():
        struct_hat, feat_hat = gae_pair.decode(xf, adj_norm)
        cost, _, _ = reconstruction_loss(adj_label, struct_hat, feat, feat_hat, alpha=args.beta)

    score = cost.detach().cpu().numpy()
    auc = roc_auc_score(label, score)
    ap = eval_average_precision(label, score)
    fpr, tpr, _ = metrics.roc_curve(label, score)

    logger.info(
        "Results — best_step: %d | AUC: %.4f | AP: %.4f",
        best_step, auc, ap,
    )

    # Optional sub-label evaluation for injection datasets
    if args.dataset in STR_CON_DATASETS and normal_labels is not None:
        struct_auc = roc_auc_score(
            structural_labels_combined,
            score[structural_labels | normal_labels],
        )
        ctx_auc = roc_auc_score(
            contextual_labels_combined,
            score[contextual_labels | normal_labels],
        )
        logger.info(
            "Structural AUC: %.4f | Contextual AUC: %.4f", struct_auc, ctx_auc
        )

    # ── Persist results ───────────────────────────────────────────────────
    result_line = (
        f"dataset:{args.dataset},"
        f"beta:{args.beta},"
        f"best_step:{best_step},"
        f"AUC:{auc:.4f},"
        f"AP:{ap:.4f}\n"
    )
    with open(args.output_file, "a") as f:
        f.write(result_line)
    logger.info("Results appended → %s", args.output_file)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = _build_parser().parse_args()
    _set_seed(args.seed)
    run_inference(args)


if __name__ == "__main__":
    main()
