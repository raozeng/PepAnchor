# Trained Model Checkpoints (`.pth`)

Every trained PepAnchor checkpoint in `checkpoints/pepanchor/` is 1.90 MB and verified by SHA-256 in `../CHECKSUMS.sha256`.

## Included PepAnchor & Ablation Ensembles (43 `.pth` files)

| Directory | Files | Benchmark Role |
| :--- | :---: | :--- |
| `pepanchor/protein_homology_5fold/` | 5 (`fold_1..5.pth`) | Primary strictly held-out Protein-Homology Holdout (5-fold ensemble: **0.7885 AUROC / 0.7881 AUPRC / 0.6966 ACC / 0.6653 F1 / 0.7697 Rec**) |
| `pepanchor/peptide_homology_5fold/` | 5 (`fold_1..5.pth`) | Peptide-Homology Holdout (5-fold ensemble) |
| `pepanchor/dual_partner_homology_5fold/` | 5 (`fold_1..5.pth`) | Dual-Partner Homology Holdout (5-fold ensemble: **0.7729 AUROC / 0.7597 AUPRC / 0.6997 ACC / 0.6549 F1**) |
| `pepanchor/exact_protein_3seed/` | 3 (`seed_42,43,44.pth`) | Matched 3-Seed Protein-Disjoint Holdout (**0.8441 AUROC / 0.8372 AUPRC / 0.7611 ACC / 0.7531 F1 / 0.7587 Rec**) |
| `pepanchor/exact_protein_5fold/` | 5 (`fold_1..5.pth`) | Five-Fold Protein-Disjoint Confirmation (**0.8420 AUROC / 0.8358 AUPRC / 0.7682 ACC / 0.7590 F1**) |
| `pepanchor/ablations_protein_homology/` | 20 (`window_mean`, `prefix_only`, `pool_baseline`, `no_site_loss`, 5 folds each) | Table 3 Part A core architectural ablations on Protein-Homology |

## Companion Unified SOTA Comparator Checkpoints (56 `.pth` files)

All 56 unified-split SOTA comparator checkpoints (`CAMP`, `IIDL-PepPI`, `PepBAN`, `PepBCL`, `PepCA`, `SPPIDER-seq`, `TPepPro`; 5 Protein-Homology folds + 3 Protein-Disjoint seeds each) are archived in the companion GitHub Release / Zenodo tarball `PepAnchor_sota_56runs_checkpoints.tar.gz` (~200 MB compressed).

Total PepAnchor + ablation checkpoints in repo: **43** (`81.7 MB`).
Total unified SOTA checkpoints in companion archive: **56** (`217.6 MB`).
