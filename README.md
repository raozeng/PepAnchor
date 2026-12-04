# PepAnchor

**PepAnchor: Interface-Anchored Full-Length Sequence Modeling for Protein–Peptide Interaction and Dual-Chain Binding-Site Prediction**

[![License: MIT](https://img.shields.io/badge/Code%20License-MIT-blue.svg)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data%20%26%20Results-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE_CC_BY_4.0.txt)

PepAnchor is a compact (429,700 trainable parameters) sequence-only PyTorch model that jointly predicts protein–peptide interaction probability and dual-chain residue binding sites across full-length receptors (52–4,911 aa) without atomic coordinates, multiple sequence alignments, or receptor prefix truncation.

![PepAnchor Architecture](figures/fig1_model_architecture.png)

---

## Repository Structure

```text
PepAnchor/
├── code/                     # PyTorch training, ablation, and evaluation scripts
│   ├── prepare_data.py       # Offline preprocessing and optional frozen ESM-2 (650M) encoding
│   ├── dataset.py            # Sequence/site masking, batching, and split loaders
│   ├── model.py              # PepAnchor (429,700 params), 7 sequence baselines, and control branches
│   ├── train.py              # 30-epoch paper protocol (AdamW 3e-4, 4x8 accum) and 100-epoch default
│   ├── test.py               # Dual-scope evaluation, OOF Platt scaling, cluster bootstrap, and perturbation
│   ├── run.py                # Command-line runner
│   └── run_all.sh            # Shell runner for paper, SOTA, dry-run, status, verify, and package commands
├── data/raw/                 # BioLiP2/PepBDB balanced corpus, PepBenchData challenge, and MMseqs2 <=30% splits
├── checkpoints/pepanchor/    # 43 trained PepAnchor and ablation .pth checkpoints (1.90 MB each)
├── results/                  # Archived benchmark metrics (JSON/CSV) and 56-run SOTA logs
├── figures/
│   └── fig1_model_architecture.png  # PepAnchor architecture diagram
├── requirements.txt
├── LICENSE                   # MIT License (code)
├── DATA_LICENSE_CC_BY_4.0.txt
└── CHECKSUMS.sha256          # SHA-256 checksums for all repository files
```

> **Unified SOTA Comparator Checkpoints (56 `.pth` files, ~200 MB compressed):** Provided in the companion release archive `PepAnchor_sota_56runs_checkpoints.tar.gz` (attachable to GitHub Releases `v1.0.0` and Zenodo) covering `CAMP`, `IIDL-PepPI`, `PepBAN`, `PepBCL`, `PepCA`, `SPPIDER-seq`, and `TPepPro` across the 5-fold Protein-Homology and 3-seed Protein-Disjoint benchmarks.

---

## Key Benchmark Results (13 Sequence Models)

| Benchmark Regime | PepAnchor (Ours) | Best Unified SOTA Comparator | Key Finding |
| :--- | :---: | :---: | :--- |
| **Protein-Homology Holdout** (≤30% seq. identity, $n=3,260$, 5-fold) | **0.7885 AUROC / 0.7881 AUPRC** (0.6966 ACC / 0.6653 F1) | 0.7528 AUROC (PepBAN) / 0.7499 AUPRC (IIDL-PepPI) | #1 binary discrimination (+0.036 to +0.055 AUROC; +0.025 to +0.059 ACC/F1) |
| **Protein-Disjoint Holdout** ($n=3,826$, 3-seed matched) | **0.8441 AUROC / 0.8372 AUPRC** (0.7611 ACC / 0.7531 F1) | 0.8325 AUROC (PepBAN) / 0.8284 AUPRC (IIDL-PepPI) | #1 binary discrimination (+0.059 AUROC vs. Native UMPPI) |
| **External Synthetic-Decoy Challenge (External-772)** (<30% seq. identity, $n=772$) | **0.7060 AUROC / 0.6947 AUPRC** (0.6541 ACC / 0.6102 raw F1, 0.6734 calibrated) | 0.6907 AUROC / 0.6870 AUPRC (IIDL-PepPI) | #1 AUROC/AUPRC/ACC among unified SOTA; 81.6% vs. 73.5% calibrated long-receptor recall |
| **Full-Length Receptor Site Recall** ($\mathrm{Rec}_{0.5}^{\mathrm{cov}}$, 100% coverage) | **0.7697 (Prot.-Hom.) / 0.7587 (Prot.-Disj.)** | 0.7376 / 0.7294 (IIDL-PepPI) | Rescues distal C-terminal pockets (TRIM33 5MR8 79.2%, Erbin 3CH8 90.5%) |

---

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

PyTorch 2.1+ with CUDA is recommended for full ESM-2 (650M) extraction and GPU training. CPU execution is supported for dry-run verification and checkpoint loading.

---

## Quickstart

### 1. Local Smoke Test (Dry-Run)

```bash
cd code
bash run_all.sh dry-run
```

### 2. Reproduce Published 30-Epoch Paper Protocol

```bash
cd code
# Extract overlapping 510/384 frozen ESM-2 (650M) embeddings offline from data/raw/
python3 prepare_data.py --mode full --data-root ../data --encode-esm

# Run the exact 30-epoch paper training & evaluation protocol
bash run_all.sh paper
```

### 3. Load Trained PepAnchor `.pth` Checkpoints

```python
import torch

ckpt = torch.load(
    "checkpoints/pepanchor/protein_homology_5fold/fold_1.pth",
    map_location="cpu",
    weights_only=False,
)
print("Settings:", ckpt["model_settings"])
print("Best validation epoch:", ckpt["epoch"])
state_dict = ckpt["model"]
print("Tensor count:", len(state_dict))
```

---

## Licensing & Contact

- **Source code (`code/`)**: Released under the OSI-approved [MIT License](LICENSE).
- **Split manifests, archived results, architecture figure & weights (`data/`, `results/`, `figures/`, `checkpoints/`)**: Released under [Creative Commons Attribution 4.0 International (CC BY 4.0)](DATA_LICENSE_CC_BY_4.0.txt).
- **Contact**: Fang Fang (`fangf.0110@gmail.com`) and Rao Zeng (`rao.zeng@hainnu.edu.cn`).
