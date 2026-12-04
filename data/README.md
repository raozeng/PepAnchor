# Benchmark Data & MMseqs2 Split Manifests

`data/raw/` contains the complete deterministic source tables and MMseqs2 (<=30% sequence identity,
>=80% bilateral coverage, E <= 1e-3) partition manifests used across all manuscript benchmarks:

- `Dataset_all_balanced_new_2`: Class-balanced BioLiP2/PepBDB multi-level corpus (17,978 pairs; 3,972 proteins; 6,603 peptides).
- `protocol_v3_components30_80/`: Protein-Homology, Peptide-Homology, and Dual-Partner Homology <=30% sequence-identity splits.
- `protocol_v3/`: Protein-Disjoint (identical-sequence-disjoint) and diagnostic random-pair splits.
- `protocol_inner/`: Nested inner calibration and site-head control validation splits inside outer fold 1.
- `external_challenge_20261021/`: Unseen <30%-identity External Synthetic-Decoy Challenge (External-772) derived from PepBenchData (772 pairs).
- `affinity_expanded_20261021/` & `protocol_v2/affinity_cleaned.tsv`: Auxiliary Kd negative-control datasets.

To generate preprocessed tensor caches locally:
```bash
cd code
python3 prepare_data.py --mode full --data-root ../data
```
