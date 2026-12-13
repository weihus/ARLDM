# ARLDM — Anomaly Detection via Reconstruction-based Latent Diffusion Model

ARLDM detects graph anomalies by combining a **Graph Autoencoder (GAE)** with a **latent diffusion model**. The core idea: normal nodes are reconstructed accurately through both forward-noising and reverse-denoising trajectories, while anomalous nodes exhibit high cosine divergence between the two paths.

---

## Project Structure

```
ARLDM/
├── arldm/                        # Core package
│   ├── config.py                 # All hyper-parameters and diffusion schedule
│   ├── dataset.py                # Dataset loaders (.mat and pygod)
│   ├── models/
│   │   ├── layers.py             # GraphConvolution, PairNorm, PositionalEmbedding
│   │   ├── gae.py                # GraphAE and GraphPair autoencoders
│   │   └── diffusion.py          # MLPDiffusion denoising network
│   └── utils/
│       ├── loss.py               # Reconstruction loss
│       └── diffusion_ops.py      # q_sample, p_sample, diffusion_loss, cosine_anomaly_score
├── train_gae_pn.py               # Phase 1 entry point
├── train_gae_dm.py               # Phase 2 entry point
├── infer.py                      # Phase 3 entry point
├── requirements.txt
└── README.md
```

---

## Pipeline Overview

The pipeline runs in three sequential phases.

```
Phase 1                 Phase 2                      Phase 3
─────────────────────   ──────────────────────────   ───────────────────────────
Train GraphPair (GAE    Train GraphAE on recon-      Load both models.
with PairNorm).         struction loss, then train   Run forward + reverse
Saves Graph_pair.pt.    MLPDiffusion on the GAE      diffusion simultaneously.
                        latent space.                Use cosine divergence for
                        Saves Graph_ae.pt            fusion timing & weights.
                        and diffusion.pt.            Score nodes by recon error.
```

### Phase 1 — PairNorm Graph Autoencoder (`train_gae_pn.py`)

Trains `GraphPair`, a two-layer GCN encoder with **PairNorm** regularisation,
paired with structure and attribute decoders. The model is supervised purely
by reconstruction error on the adjacency matrix and node features.

### Phase 2 — GraphAE + Latent Diffusion (`train_gae_dm.py`)

**Stage 2a** trains a vanilla `GraphAE` (without PairNorm) on the same
reconstruction objective.

**Stage 2b** freezes the `GraphAE` encoder and trains an `MLPDiffusion`
network to learn the latent embedding distribution via a standard DDPM
noise-prediction loss.

### Phase 3 — Inference (`infer.py`)

1. Encode nodes with the Phase-1 `GraphPair` encoder.
2. Run the forward process (adding noise) and the reverse process
   (denoising with `MLPDiffusion`) simultaneously, stepping from *T* → 0.
3. At each step, compute per-node cosine similarity between the two
   estimated `x₀` trajectories. When the mean top-10 divergence drops below
   a dataset-specific threshold, fuse the two trajectories:

   ```
   x_fused = sim · forward_x0 + (1 − sim) · reverse_x0
   ```

4. Continue denoising the fused embedding, then decode with `GraphPair`.
5. Report AUC and AUPRC based on the per-node reconstruction error.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/your-org/ARLDM.git
cd ARLDM

# Create a virtual environment (recommended)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

> **PyTorch Geometric** requires extra index URLs that depend on your CUDA
> version. See https://pytorch-geometric.readthedocs.io/en/latest/install for
> the exact command.

---

## Datasets

Datasets are loaded automatically:

| Dataset | Source | Notes |
|---|---|---|
| `inj_cora` | `pygod.utils.load_data` | Injected contextual + structural anomalies |
| `inj_amazon` | `pygod.utils.load_data` | Injected contextual + structural anomalies |
| `reddit` | `pygod.utils.load_data` | |
| `books` | `pygod.utils.load_data` | |
| `citeseer` | `.mat` file in `datasets/` | Place `citeseer.mat` under `datasets/` |
| `ACM` | `.mat` file in `datasets/` | Place `ACM.mat` under `datasets/` |
| `Flickr` | `.mat` file in `datasets/` | Place `Flickr.mat` under `datasets/` |

For PyGOD datasets no extra setup is required — they are downloaded on first
use. For `.mat` datasets, create a `datasets/` directory and copy the files there.

---

## Usage

All three scripts accept `--help` for a full argument listing.

### Phase 1

```bash
python train_gae_pn.py \
    --dataset inj_cora \
    --seed 42 \
    --beta 0.8 \
    --epochs 100 \
    --save-dir checkpoints/
```

| Argument | Default | Description |
|---|---|---|
| `--dataset` | *(required)* | Dataset name |
| `--seed` | `42` | Global random seed |
| `--beta` | `0.8` | Attribute-loss weight α ∈ \[0,1\] |
| `--epochs` | `100` | Training epochs |
| `--save-dir` | `.` | Checkpoint directory |
| `--device` | auto | PyTorch device string |

### Phase 2

```bash
python train_gae_dm.py \
    --dataset inj_cora \
    --seed 42 \
    --alpha 0.5 \
    --ae-epochs 100 \
    --diff-epochs 1000 \
    --save-dir checkpoints/
```

| Argument | Default | Description |
|---|---|---|
| `--dataset` | *(required)* | Dataset name |
| `--seed` | `42` | Global random seed |
| `--alpha` | `0.5` | Attribute-loss weight for GraphAE |
| `--ae-epochs` | `100` | GraphAE training epochs |
| `--diff-epochs` | `1000` | Diffusion training epochs |
| `--diff-lr` | `1e-3` | Diffusion model learning rate |
| `--diff-steps` | `100` | Sampling steps for evaluation |
| `--timesteps` | `500` | Total noise-schedule steps T |
| `--save-dir` | `.` | Checkpoint directory |
| `--device` | auto | PyTorch device string |

### Phase 3

```bash
python infer.py \
    --dataset inj_cora \
    --seed 42 \
    --beta 0.8 \
    --checkpoint-dir checkpoints/ \
    --output-file results.txt
```

| Argument | Default | Description |
|---|---|---|
| `--dataset` | *(required)* | Dataset name |
| `--seed` | `42` | Global random seed |
| `--beta` | `0.8` | Attribute-loss weight for final scoring |
| `--diff-steps` | `100` | Sampling steps (must match phase 2) |
| `--timesteps` | `500` | Noise-schedule steps (must match phase 2) |
| `--checkpoint-dir` | `.` | Directory with `.pt` checkpoints |
| `--output-file` | `results.txt` | Results are appended here |
| `--device` | auto | PyTorch device string |

---

## Example: full run on `inj_cora`

```bash
# Phase 1
python train_gae_pn.py --dataset inj_cora --seed 42 --beta 0.8 --save-dir ckpt/

# Phase 2
python train_gae_dm.py --dataset inj_cora --seed 42 --alpha 0.5 --save-dir ckpt/

# Phase 3
python infer.py --dataset inj_cora --seed 42 --beta 0.8 \
    --checkpoint-dir ckpt/ --output-file results.txt

cat results.txt
# dataset:inj_cora,beta:0.8,best_step:...,AUC:0.xxxx,AUPRC:0.xxxx
```

---

## Supported Datasets & Default Hyper-parameters

The table below summarises the per-dataset defaults stored in `arldm/config.py`,
together with the fusion thresholds reported in the paper.

| Dataset | Dropout (PN) | LR (PN) | Dropout (DM) | LR (DM) | Threshold (Code) | Threshold (Paper) |
|---|---|---|---|---|---|---|
| `inj_cora` | 0.8 | 1e-3 | 0.6 | 1e-5 | 0.56 | 0.48 |
| `inj_amazon` | 0.6 | 1e-4 | 0.8 | 1e-6 | 0.56 | 0.42 |
| `reddit` | 0.5 | 1e-3 | 0.2 | 1e-6 | 0.52 | 0.56 |
| `books` | 0.8 | 1e-3 | 0.8 | 1e-4 | 0.50 | — |
| `citeseer` | 0.3 | 1e-3 | 0.2 | 1e-5 | 0.36 | 0.38 |
| `ACM` | 0.4 | 1e-4 | 0.6 | 1e-3 | 0.35 | 0.38 |
| `Flickr` | 0.1 | 1e-5 | 0.2 | 1e-3 | 0.42 | 0.42 |

> **Note:** The default fusion thresholds in `arldm/config.py`
> (`ANOMALY_THRESHOLD`) differ from the values reported in the paper for
> `inj_cora`, `inj_amazon`, `reddit`, `citeseer`, and `ACM`. To run with the
> paper thresholds, update `ANOMALY_THRESHOLD` in `arldm/config.py`.

---

## Architecture

```
Input features X  ──► EncoderNorm (GCN × 2 + PairNorm)
                              │
                         Latent Z
                        ╱          ╲
          StructureDecoder     AttributeDecoder
               Â                    X̂
                        │
             Reconstruction Loss
        α·‖X̂−X‖₂ + (1−α)·‖Â−A‖₂   (Phase 1 / 2a)

Latent Z  ──► MLPDiffusion  (Phase 2b)
              learns p(Z) via DDPM

Inference
  forward x_t = √ᾱ_t Z + √(1−ᾱ_t) ε
  reverse x_{t-1} = denoise(x_t, t)
  fusion timing & weights ◄── cosine_divergence(forward_x0, reverse_x0)
  fused latent ──► denoise to t=0 ──► GraphPair decode (Â, X̂)
  anomaly score = β·‖X̂−X‖₂ + (1−β)·‖Â−A‖₂   (reconstruction error)
```

---

## License

This project is released for academic use. Please cite the original work if
you use this code in your research.
