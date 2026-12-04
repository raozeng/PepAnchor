#!/usr/bin/env python3
"""Dataset verification and preprocessing for PepAnchor.

Builds packed tensors under ./data/processed from ./data/raw (17,978 balanced
protein-peptide pairs, 772 external decoy pairs, and 1,479 affinity pairs),
supports an isolated synthetic dry-run mode under ./data_dry_run, and can
optionally precompute frozen ESM-2 overlapping 510/384 residue embeddings.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch

AMINO_ACID_VOCAB = "ACDEFGHIKLMNPQRSTVWYXBZUO"
AMINO_ACID_SET = set(AMINO_ACID_VOCAB)
AA_TO_IDX = {aa: idx for idx, aa in enumerate(AMINO_ACID_VOCAB)}
PAD_IDX = len(AMINO_ACID_VOCAB)  # 25

# Kyte-Doolittle hydropathy scale
HYDRO = dict(
    zip(
        "ACDEFGHIKLMNPQRSTVWY",
        (
            1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
            1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3,
        ),
    )
)

DEFAULT_ESM_MODEL = "facebook/esm2_t33_650M_UR50D"
ENCODE_WINDOW_SIZE = 510
ENCODE_WINDOW_STRIDE = 384
READOUT_WINDOW_SIZE = 256
READOUT_WINDOW_STRIDE = 192

EXPECTED_RAW_SHA256 = {
    "Dataset_all_balanced_new_2": "dce3757fda7577997dc4ec54a1d35aa6577db1676bdab416197a014fb1c37dd2",
    "affinity_expanded_20261021/affinity.tsv": "389a595c27f380b167215d322302d6ca81963715e316d43f0fe13b1d94da87ab",
    "external_challenge_20261021/positive_only.tsv": "1cb33a87573ce35ff73c078d51e8c476880e0dfa6c9c1ebb055af3d6d903c916",
    "external_challenge_20261021/decoy_challenge.tsv": "28a0727044abb9d5797a362359955cde54027436220c0fe4f18fa53811794353",
}

REQUIRED_RAW_FILES = [
    "Dataset_all_balanced_new_2",
    "protocol_v3/protein.json",
    "protocol_v3/peptide.json",
    "protocol_v3/both.json",
    "protocol_v3/random.json",
    "protocol_v3_components30_80/protein.json",
    "protocol_v3_components30_80/peptide.json",
    "protocol_v3_components30_80/both.json",
    "protocol_v3_components30_80/components.json",
    "protocol_inner/protein_fold1_inner_split.json",
    "protocol_inner/inner_val_calibration_split.json",
    "affinity_expanded_20261021/affinity.tsv",
    "protocol_v2/affinity_cleaned.tsv",
    "external_challenge_20261021/sequence_selection.json",
    "external_challenge_20261021/challenge_audit.json",
    "external_challenge_20261021/PpI_positive.csv",
    "external_challenge_20261021/positive_only.tsv",
    "external_challenge_20261021/decoy_challenge.tsv",
]


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sequence_sha256(seq: str) -> str:
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def build_physchem_table() -> torch.Tensor:
    """Return the (26, 8) float32 residue physicochemical lookup table."""
    rows = []
    for a in AMINO_ACID_VOCAB:
        rows.append(
            [
                HYDRO.get(a, 0.0) / 4.5,
                float(a in "KR") - float(a in "DE"),
                float(a in "FWY"),
                float(a in "STNQ"),
                float(a == "G"),
                float(a == "P"),
                float(a == "C"),
                float(a not in HYDRO),
            ]
        )
    rows.append([0.0] * 8)  # PAD_IDX row
    return torch.tensor(rows, dtype=torch.float32)


def compute_encode_windows(length: int, size: int = ENCODE_WINDOW_SIZE, stride: int = ENCODE_WINDOW_STRIDE) -> List[Tuple[int, int]]:
    """Compute overlapping encoding windows with an end-aligned final window."""
    if length < 1 or size < 1 or not 1 <= stride <= size:
        raise ValueError(f"Invalid encode window params: length={length}, size={size}, stride={stride}")
    last = max(0, length - size)
    starts = sorted(set(range(0, last + 1, stride)) | {last})
    return [(start, min(start + size, length)) for start in starts]


def compute_readout_windows(length: int, size: int = READOUT_WINDOW_SIZE, stride: int = READOUT_WINDOW_STRIDE) -> List[Tuple[int, int]]:
    """Compute overlapping sliding readout windows for MIL aggregation."""
    if length < 1 or size < 1 or not 1 <= stride <= size:
        raise ValueError(f"Invalid readout window params: length={length}, size={size}, stride={stride}")
    return [(start, min(start + size, length)) for start in range(0, length, stride)]


def parse_site_positions(value: str, length: int, label: int) -> Optional[List[int]]:
    """Zero-based binding-site indices; missing values and negative pairs are masked (None)."""
    text = (value or "").strip()
    if label != 1 or text in ("", "-99999", "NoBinding"):
        return None
    positions = sorted({int(v) for v in text.split(",")})
    if not positions or min(positions) < 0 or max(positions) >= length:
        raise ValueError(f"Binding-site index outside [0, {length}): {text}")
    return positions


def read_tsv_records(path: Path, affinity: bool = False) -> List[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if not rows:
        raise ValueError(f"Empty TSV file: {path}")
    for i, row in enumerate(rows):
        row["row_id"] = i
        for key in ("prot_seq", "pep_seq"):
            seq = row.get(key, "")
            if not seq or not set(seq) <= AMINO_ACID_SET:
                raise ValueError(f"Invalid amino-acid sequence in {path} row {i} ({key})")
        if affinity:
            kd = float(row["affinity_molar"])
            if not math.isfinite(kd) or kd <= 0.0:
                raise ValueError(f"Invalid affinity_molar at row {i}: {kd}")
            row["affinity_molar_val"] = kd
            row["delta_g"] = 0.592 * math.log(kd)
        else:
            lbl = int(row["label"])
            if lbl not in (0, 1):
                raise ValueError(f"Invalid binary label at row {i}: {lbl}")
            row["label_int"] = lbl
            row["protein_sites"] = parse_site_positions(row.get("prot_binding_idx", ""), len(row["prot_seq"]), lbl)
            row["peptide_sites"] = parse_site_positions(row.get("binding_idx", ""), len(row["pep_seq"]), lbl)
    return rows


def pack_unique_sequences(sequences: Sequence[str], physchem_table: torch.Tensor) -> dict:
    """Pack unique sequences into compact uint8 flat tokens + offsets + window plans + 8D summaries."""
    unique_seqs = sorted(set(sequences))
    seq_to_idx = {s: idx for idx, s in enumerate(unique_seqs)}
    offsets = [0]
    flat_tokens: List[int] = []
    lengths: List[int] = []
    sha256_list: List[str] = []
    encode_windows: List[List[Tuple[int, int]]] = []
    readout_windows: List[List[Tuple[int, int]]] = []
    physchem_means = torch.zeros((len(unique_seqs), 8), dtype=torch.float32)

    for idx, seq in enumerate(unique_seqs):
        toks = [AA_TO_IDX[ch] for ch in seq]
        flat_tokens.extend(toks)
        offsets.append(len(flat_tokens))
        seq_len = len(seq)
        lengths.append(seq_len)
        sha256_list.append(sequence_sha256(seq))
        encode_windows.append(compute_encode_windows(seq_len, ENCODE_WINDOW_SIZE, ENCODE_WINDOW_STRIDE))
        readout_windows.append(compute_readout_windows(seq_len, READOUT_WINDOW_SIZE, READOUT_WINDOW_STRIDE))
        tok_t = torch.tensor(toks, dtype=torch.long)
        physchem_means[idx] = physchem_table[tok_t].mean(dim=0)

    return {
        "sequences": unique_seqs,
        "seq_to_idx": seq_to_idx,
        "sha256": sha256_list,
        "tokens_flat": torch.tensor(flat_tokens, dtype=torch.uint8),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
        "lengths": torch.tensor(lengths, dtype=torch.int32),
        "encode_windows": encode_windows,
        "readout_windows": readout_windows,
        "physchem_mean": physchem_means,
    }


def load_all_splits(raw_dir: Path, num_rows: int) -> dict:
    """Load exact-entity, MMseqs2 <=30% component-homology, and nested inner split index maps."""
    splits: Dict[str, dict] = {}
    protocol_specs = [
        ("exact_protein", raw_dir / "protocol_v3/protein.json"),
        ("exact_peptide", raw_dir / "protocol_v3/peptide.json"),
        ("exact_both", raw_dir / "protocol_v3/both.json"),
        ("exact_random", raw_dir / "protocol_v3/random.json"),
        ("component_protein", raw_dir / "protocol_v3_components30_80/protein.json"),
        ("component_peptide", raw_dir / "protocol_v3_components30_80/peptide.json"),
        ("component_both", raw_dir / "protocol_v3_components30_80/both.json"),
    ]
    for name, path in protocol_specs:
        proto = json.loads(path.read_text(encoding="utf-8"))
        folds_clean = []
        for f_idx, fold in enumerate(proto["folds"]):
            covered = (
                len(fold["train"])
                + len(fold["val"])
                + len(fold["test"])
                + len(fold["excluded_cross_partition"])
            )
            if covered != num_rows:
                raise ValueError(f"Split {name} fold {f_idx} covers {covered} != {num_rows} rows")
            folds_clean.append(
                {
                    "fold": f_idx,
                    "train": [int(i) for i in fold["train"]],
                    "val": [int(i) for i in fold["val"]],
                    "test": [int(i) for i in fold["test"]],
                    "excluded_cross_partition": [int(i) for i in fold["excluded_cross_partition"]],
                    "auxiliary_train": [int(i) for i in fold.get("auxiliary_train", [])],
                    "auxiliary_val": [int(i) for i in fold.get("auxiliary_val", [])],
                }
            )
        splits[name] = {
            "protocol_id": proto["protocol_id"],
            "scenario": proto["scenario"],
            "isolation": "random_pairs" if proto["scenario"] == "random" else proto["isolation"],
            "seed": int(proto["seed"]),
            "folds": folds_clean,
            "protein_clusters": proto["protein_clusters"],
            "peptide_clusters": proto["peptide_clusters"],
        }

    inner_proto = json.loads((raw_dir / "protocol_inner/protein_fold1_inner_split.json").read_text(encoding="utf-8"))
    inner_cal = json.loads((raw_dir / "protocol_inner/inner_val_calibration_split.json").read_text(encoding="utf-8"))
    inner_f0 = inner_proto["folds"][0]
    splits["nested_inner_fold1"] = {
        "protocol_id": inner_proto["protocol_id"],
        "parent_protocol_id": inner_proto["parent_protocol_id"],
        "stage_a_inner_split_id": inner_proto["stage_a_inner_split_id"],
        "calibration_split_id": inner_cal["calibration_split_id"],
        "train": [int(i) for i in inner_f0["train"]],
        "val": [int(i) for i in inner_f0["val"]],
        "cal_fit": [int(i) for i in inner_cal["cal_fit_rows"]],
        "cal_eval": [int(i) for i in inner_cal["cal_eval_rows"]],
    }
    return splits


def verify_local_raw_files(raw_dir: Path) -> None:
    """Verify that expected raw dataset files exist under data/raw."""
    missing = [rel for rel in REQUIRED_RAW_FILES if not (raw_dir / rel).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing required local raw files in {raw_dir}: {missing}. "
            "Datasets must be bundled locally under ./data/raw/ for offline execution."
        )
    for rel, expected in EXPECTED_RAW_SHA256.items():
        actual = file_sha256(raw_dir / rel)
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {rel}: actual={actual}, expected={expected}")
    total_mb = sum((raw_dir / rel).stat().st_size for rel in REQUIRED_RAW_FILES) / (1024 * 1024)
    print(
        f"[OK] Offline raw dataset verification passed: {len(REQUIRED_RAW_FILES)} files "
        f"({total_mb:.2f} MB) verified in {raw_dir} with exact SHA-256 checksums."
    )


def build_esm_cache_if_requested(
    all_sequences: Sequence[str],
    cache_dir: Path,
    model_name: str,
    device_str: Optional[str],
    local_files_only: bool = True,
    include_510_prefix: bool = True,
) -> None:
    """Optionally precompute frozen ESM-2 overlapping 510/384 residue embeddings on GPU server."""
    from transformers import AutoTokenizer, EsmModel

    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
    model = EsmModel.from_pretrained(model_name, local_files_only=local_files_only).to(device).eval()
    model.requires_grad_(False)

    res_dir = cache_dir / "residues"
    res_dir.mkdir(parents=True, exist_ok=True)
    uniq = sorted(set(all_sequences), key=lambda s: (len(s), s))
    if include_510_prefix:
        # Include 510-aa prefixes for prefix-truncation ablations
        uniq = sorted(
            set(uniq) | {s[:ENCODE_WINDOW_SIZE] for s in uniq if len(s) > ENCODE_WINDOW_SIZE},
            key=lambda s: (len(s), s),
        )

    hidden_size = int(model.config.hidden_size)
    meta = {
        "model_name": model_name,
        "hidden_size": hidden_size,
        "window_size": ENCODE_WINDOW_SIZE,
        "stride": ENCODE_WINDOW_STRIDE,
        "merge": "overlap_mean",
        "dtype": "float16",
        "num_cached_sequences": len(uniq),
    }
    atomic_write_json(cache_dir / "cache_meta.json", meta)

    encoded_new = 0
    for idx, seq in enumerate(uniq, 1):
        sid = sequence_sha256(seq)
        out_pt = res_dir / f"{sid}.pt"
        if out_pt.exists():
            continue
        total = torch.zeros((len(seq), hidden_size), dtype=torch.float32)
        counts = torch.zeros((len(seq), 1), dtype=torch.float32)
        for start, end in compute_encode_windows(len(seq), ENCODE_WINDOW_SIZE, ENCODE_WINDOW_STRIDE):
            enc = tokenizer(seq[start:end], add_special_tokens=True, return_tensors="pt")
            with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                rep = model(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state[0, 1:-1]
            total[start:end] += rep.float().cpu()
            counts[start:end] += 1.0
        atomic_torch_save(out_pt, {"sequence_id": sid, "residues": (total / counts).half()})
        encoded_new += 1
        if encoded_new == 1 or idx % 200 == 0 or idx == len(uniq):
            print(f"[ESM-2 Cache] {idx}/{len(uniq)} checked ({encoded_new} newly encoded, len={len(seq)})", flush=True)
    print(f"[OK] ESM-2 cache ready -> {cache_dir} ({len(uniq)} total sequences, {encoded_new} newly encoded)", flush=True)


def encode_esm_external_only(
    raw_dir: Path,
    proc_dir: Path,
    esm_out_dir: Path,
    model_name: str,
    device_str: Optional[str],
    local_files_only: bool = True,
) -> None:
    """Incrementally encode ONLY External-772 sequences (259 proteins + 360 peptides) into esm_out_dir."""
    ext_pt = proc_dir / "external_challenge.pt"
    if ext_pt.is_file():
        ext_payload = torch.load(ext_pt, map_location="cpu", weights_only=False)
        all_seqs = list(ext_payload["proteins"]["sequences"]) + list(ext_payload["peptides"]["sequences"])
    else:
        ext_raw = raw_dir / "external_challenge_20261021/decoy_challenge.tsv"
        ext_rows = read_tsv_records(ext_raw, affinity=False)
        all_seqs = [r["prot_seq"] for r in ext_rows] + [r["pep_seq"] for r in ext_rows]
    print(
        f"[ESM-2 External] Encoding {len(set(all_seqs))} unique External-772 sequences -> {esm_out_dir} "
        f"(existing server caches untouched)",
        flush=True,
    )
    build_esm_cache_if_requested(
        all_sequences=all_seqs,
        cache_dir=esm_out_dir,
        model_name=model_name,
        device_str=device_str,
        local_files_only=local_files_only,
        include_510_prefix=True,
    )


def preprocess_full(
    raw_dir: Path,
    out_dir: Path,
    encode_esm: bool,
    esm_model: str,
    device_str: Optional[str],
    esm_out_dir: Optional[Path] = None,
    local_files_only: bool = True,
) -> dict:
    """Preprocess the main corpus, external challenge, and auxiliary affinity datasets."""
    verify_local_raw_files(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    physchem_table = build_physchem_table()

    # Main 17,978-pair corpus
    main_raw = raw_dir / "Dataset_all_balanced_new_2"
    main_rows = read_tsv_records(main_raw, affinity=False)
    num_main = len(main_rows)
    if num_main != 17978:
        raise ValueError(f"Expected 17,978 main rows, got {num_main}")

    prot_pack = pack_unique_sequences([r["prot_seq"] for r in main_rows], physchem_table)
    pep_pack = pack_unique_sequences([r["pep_seq"] for r in main_rows], physchem_table)

    p_map = prot_pack["seq_to_idx"]
    q_map = pep_pack["seq_to_idx"]

    pair_prot_idx = torch.tensor([p_map[r["prot_seq"]] for r in main_rows], dtype=torch.int64)
    pair_pep_idx = torch.tensor([q_map[r["pep_seq"]] for r in main_rows], dtype=torch.int64)
    labels = torch.tensor([r["label_int"] for r in main_rows], dtype=torch.float32)
    pair_prot_len = torch.tensor([len(r["prot_seq"]) for r in main_rows], dtype=torch.int32)
    pair_pep_len = torch.tensor([len(r["pep_seq"]) for r in main_rows], dtype=torch.int32)
    protein_sites = [r["protein_sites"] for r in main_rows]
    peptide_sites = [r["peptide_sites"] for r in main_rows]
    has_prot_sites = torch.tensor([s is not None for s in protein_sites], dtype=torch.bool)
    has_pep_sites = torch.tensor([s is not None for s in peptide_sites], dtype=torch.bool)

    splits = load_all_splits(raw_dir, num_main)

    # Sanity-check pair and entity counts
    n_prot = len(prot_pack["sequences"])
    n_pep = len(pep_pack["sequences"])
    n_pos = int((labels == 1).sum().item())
    n_neg = int((labels == 0).sum().item())
    n_psite = int(has_prot_sites.sum().item())
    n_qsite = int(has_pep_sites.sum().item())
    n_gt510 = int((pair_prot_len > 510).sum().item())
    n_gt679 = int((pair_prot_len > 679).sum().item())

    assert (n_prot, n_pep, n_pos, n_neg, n_psite, n_qsite) == (3972, 6603, 8989, 8989, 6575, 6736), (
        f"Unexpected main counts: {(n_prot, n_pep, n_pos, n_neg, n_psite, n_qsite)}"
    )

    umppi_payload = {
        "dataset_name": "umppi_main",
        "mode": "full",
        "vocab": AMINO_ACID_VOCAB,
        "pad_idx": PAD_IDX,
        "aa_physchem_table": physchem_table,
        "encode_window_size": ENCODE_WINDOW_SIZE,
        "encode_window_stride": ENCODE_WINDOW_STRIDE,
        "readout_window_size": READOUT_WINDOW_SIZE,
        "readout_window_stride": READOUT_WINDOW_STRIDE,
        "source_sha256": file_sha256(main_raw),
        "proteins": {k: v for k, v in prot_pack.items() if k != "seq_to_idx"},
        "peptides": {k: v for k, v in pep_pack.items() if k != "seq_to_idx"},
        "pair_protein_idx": pair_prot_idx,
        "pair_peptide_idx": pair_pep_idx,
        "pair_protein_lengths": pair_prot_len,
        "pair_peptide_lengths": pair_pep_len,
        "labels": labels,
        "has_protein_sites": has_prot_sites,
        "has_peptide_sites": has_pep_sites,
        "protein_sites": protein_sites,
        "peptide_sites": peptide_sites,
        "splits": splits,
    }
    atomic_torch_save(out_dir / "umppi_main.pt", umppi_payload)

    # External 772-pair synthetic-decoy challenge
    ext_raw = raw_dir / "external_challenge_20261021/decoy_challenge.tsv"
    ext_rows = read_tsv_records(ext_raw, affinity=False)
    if len(ext_rows) != 772:
        raise ValueError(f"Expected 772 external challenge rows, got {len(ext_rows)}")

    ext_prot_pack = pack_unique_sequences([r["prot_seq"] for r in ext_rows], physchem_table)
    ext_pep_pack = pack_unique_sequences([r["pep_seq"] for r in ext_rows], physchem_table)
    ext_labels = torch.tensor([r["label_int"] for r in ext_rows], dtype=torch.float32)
    ext_prot_len = torch.tensor([len(r["prot_seq"]) for r in ext_rows], dtype=torch.int32)
    ext_pep_len = torch.tensor([len(r["pep_seq"]) for r in ext_rows], dtype=torch.int32)

    ext_n_prot = len(ext_prot_pack["sequences"])
    ext_n_pep = len(ext_pep_pack["sequences"])
    ext_n_pos = int((ext_labels == 1).sum().item())
    ext_n_neg = int((ext_labels == 0).sum().item())
    assert (ext_n_prot, ext_n_pep, ext_n_pos, ext_n_neg) == (259, 360, 386, 386), (
        f"Unexpected external counts: {(ext_n_prot, ext_n_pep, ext_n_pos, ext_n_neg)}"
    )

    ext_payload = {
        "dataset_name": "external_challenge",
        "mode": "full",
        "vocab": AMINO_ACID_VOCAB,
        "pad_idx": PAD_IDX,
        "aa_physchem_table": physchem_table,
        "encode_window_size": ENCODE_WINDOW_SIZE,
        "encode_window_stride": ENCODE_WINDOW_STRIDE,
        "readout_window_size": READOUT_WINDOW_SIZE,
        "readout_window_stride": READOUT_WINDOW_STRIDE,
        "source_sha256": file_sha256(ext_raw),
        "positive_only_sha256": file_sha256(raw_dir / "external_challenge_20261021/positive_only.tsv"),
        "proteins": {k: v for k, v in ext_prot_pack.items() if k != "seq_to_idx"},
        "peptides": {k: v for k, v in ext_pep_pack.items() if k != "seq_to_idx"},
        "pair_protein_idx": torch.tensor([ext_prot_pack["seq_to_idx"][r["prot_seq"]] for r in ext_rows], dtype=torch.int64),
        "pair_peptide_idx": torch.tensor([ext_pep_pack["seq_to_idx"][r["pep_seq"]] for r in ext_rows], dtype=torch.int64),
        "pair_protein_lengths": ext_prot_len,
        "pair_peptide_lengths": ext_pep_len,
        "labels": ext_labels,
        "origins": [r.get("origin", "") for r in ext_rows],
        "source_positive_row": [int(r["source_positive_row"]) for r in ext_rows],
        "source_peptide_row": [int(r["source_peptide_row"]) for r in ext_rows],
    }
    atomic_torch_save(out_dir / "external_challenge.pt", ext_payload)

    # Auxiliary Kd affinity table (1,479 pairs)
    aff_raw = raw_dir / "affinity_expanded_20261021/affinity.tsv"
    aff_rows = read_tsv_records(aff_raw, affinity=True)
    if len(aff_rows) != 1479:
        raise ValueError(f"Expected 1,479 affinity rows, got {len(aff_rows)}")

    aff_prot_pack = pack_unique_sequences([r["prot_seq"] for r in aff_rows], physchem_table)
    aff_pep_pack = pack_unique_sequences([r["pep_seq"] for r in aff_rows], physchem_table)
    aff_payload = {
        "dataset_name": "affinity_auxiliary",
        "mode": "full",
        "role": "pre_registered_negative_control_only",
        "vocab": AMINO_ACID_VOCAB,
        "pad_idx": PAD_IDX,
        "aa_physchem_table": physchem_table,
        "source_sha256": file_sha256(aff_raw),
        "proteins": {k: v for k, v in aff_prot_pack.items() if k != "seq_to_idx"},
        "peptides": {k: v for k, v in aff_pep_pack.items() if k != "seq_to_idx"},
        "pair_protein_idx": torch.tensor([aff_prot_pack["seq_to_idx"][r["prot_seq"]] for r in aff_rows], dtype=torch.int64),
        "pair_peptide_idx": torch.tensor([aff_pep_pack["seq_to_idx"][r["pep_seq"]] for r in aff_rows], dtype=torch.int64),
        "affinity_molar": torch.tensor([r["affinity_molar_val"] for r in aff_rows], dtype=torch.float64),
        "delta_g": torch.tensor([r["delta_g"] for r in aff_rows], dtype=torch.float32),
    }
    atomic_torch_save(out_dir / "affinity_auxiliary.pt", aff_payload)

    # Optional ESM-2 residue embedding extraction
    if encode_esm:
        all_seqs = (
            prot_pack["sequences"]
            + pep_pack["sequences"]
            + ext_prot_pack["sequences"]
            + ext_pep_pack["sequences"]
            + aff_prot_pack["sequences"]
            + aff_pep_pack["sequences"]
        )
        build_esm_cache_if_requested(
            all_seqs,
            esm_out_dir or (out_dir / "esm_cache"),
            esm_model,
            device_str,
            local_files_only=local_files_only,
        )

    # Write dataset manifest
    manifest = {
        "mode": "full",
        "framework": "PepAnchor",
        "truncation_applied": False,
        "encode_window": {"size": ENCODE_WINDOW_SIZE, "stride": ENCODE_WINDOW_STRIDE},
        "readout_window": {"size": READOUT_WINDOW_SIZE, "stride": READOUT_WINDOW_STRIDE},
        "physchem_dim": 8,
        "datasets": [
            {
                "dataset_name": "umppi_main",
                "file": "umppi_main.pt",
                "tensor_compounds": n_pep,
                "tensor_proteins": n_prot,
                "tensor_interactions": num_main,
                "table1_compounds": 6603,
                "table1_proteins": 3972,
                "table1_active": 8989,
                "table1_inactive": 8989,
                "unique_peptides": n_pep,
                "unique_proteins": n_prot,
                "protein_site_annotated_pairs": n_psite,
                "peptide_site_annotated_pairs": n_qsite,
                "pairs_protein_gt_510": n_gt510,
                "pairs_protein_gt_679": n_gt679,
                "min_protein_length": int(pair_prot_len.min().item()),
                "max_protein_length": int(pair_prot_len.max().item()),
                "min_peptide_length": int(pair_pep_len.min().item()),
                "max_peptide_length": int(pair_pep_len.max().item()),
                "splits_included": sorted(splits.keys()),
                "source_sha256": umppi_payload["source_sha256"],
            },
            {
                "dataset_name": "external_challenge",
                "file": "external_challenge.pt",
                "tensor_compounds": ext_n_pep,
                "tensor_proteins": ext_n_prot,
                "tensor_interactions": len(ext_rows),
                "table1_compounds": 360,
                "table1_proteins": 259,
                "table1_active": 386,
                "table1_inactive": 386,
                "unique_peptides": ext_n_pep,
                "unique_proteins": ext_n_prot,
                "long_protein_positive_pairs_gt_510": int(
                    sum(1 for r in ext_rows if r["label_int"] == 1 and len(r["prot_seq"]) > 510)
                ),
                "source_sha256": ext_payload["source_sha256"],
                "positive_only_sha256": ext_payload["positive_only_sha256"],
            },
            {
                "dataset_name": "affinity_auxiliary",
                "file": "affinity_auxiliary.pt",
                "role": "pre_registered_negative_control_only",
                "tensor_compounds": len(aff_pep_pack["sequences"]),
                "tensor_proteins": len(aff_prot_pack["sequences"]),
                "tensor_interactions": len(aff_rows),
                "table1_compounds": 1308,
                "table1_proteins": 1131,
                "table1_active": 1479,
                "table1_inactive": 0,
                "source_sha256": aff_payload["source_sha256"],
            },
        ],
    }
    atomic_write_json(out_dir / "dataset_manifest.json", manifest)
    return manifest


def preprocess_dry_run(out_dir: Path, seed: int = 42) -> dict:
    """Build synthetic tensors in an isolated directory for local smoke tests."""
    # Avoid writing synthetic tensors into ./data/processed
    resolved = out_dir.resolve()
    if resolved.name == "processed" and resolved.parent.name == "data":
        raise ValueError(
            "Refusing to run --mode dry-run into ./data/processed! "
            "Use an isolated directory such as --data-dir ./data_dry_run."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    canon_aa = "ACDEFGHIKLMNPQRSTVWY"
    physchem_table = build_physchem_table()

    # Create 32 synthetic proteins (12 longer than 510 aa to cover multi-window paths)
    proteins = []
    for i in range(32):
        length = rng.randint(540, 720) if i < 12 else rng.randint(64, 240)
        proteins.append("".join(rng.choice(canon_aa) for _ in range(length)))
    peptides = ["".join(rng.choice(canon_aa) for _ in range(rng.randint(8, 28))) for _ in range(40)]

    prot_pack = pack_unique_sequences(proteins, physchem_table)
    pep_pack = pack_unique_sequences(peptides, physchem_table)

    num_pairs = 64
    pair_prot_idx = []
    pair_pep_idx = []
    labels = []
    protein_sites: List[Optional[List[int]]] = []
    peptide_sites: List[Optional[List[int]]] = []
    used_pairs = set()

    for idx in range(num_pairs):
        lbl = 1 if idx < num_pairs // 2 else 0
        while True:
            pi = rng.randrange(len(proteins))
            qi = rng.randrange(len(peptides))
            if (pi, qi) not in used_pairs:
                used_pairs.add((pi, qi))
                break
        pair_prot_idx.append(pi)
        pair_pep_idx.append(qi)
        labels.append(lbl)
        lp = len(prot_pack["sequences"][pi])
        lq = len(pep_pack["sequences"][qi])
        if lbl == 1 and idx % 4 != 3:
            # Sparse protein binding pocket (~4% residues, occasionally C-terminal > 510 aa)
            n_ps = max(3, int(round(0.04 * lp)))
            anchor = rng.randint(max(0, lp - 90), lp - 1) if lp > 510 else rng.randint(0, lp - 1)
            lo = max(0, anchor - n_ps)
            hi = min(lp, lo + n_ps + 6)
            p_pos = sorted(rng.sample(range(lo, hi), min(n_ps, hi - lo)))
            protein_sites.append(p_pos)
            # Dense peptide interface (~60% residues)
            n_qs = max(2, int(round(0.60 * lq)))
            peptide_sites.append(sorted(rng.sample(range(lq), n_qs)))
        else:
            protein_sites.append(None)
            peptide_sites.append(None)

    # Disjoint synthetic splits containing both classes in each partition
    pos_ids = [i for i, y in enumerate(labels) if y == 1]
    neg_ids = [i for i, y in enumerate(labels) if y == 0]
    train_ids = sorted(pos_ids[:20] + neg_ids[:20])
    val_ids = sorted(pos_ids[20:26] + neg_ids[20:26])
    test_ids = sorted(pos_ids[26:] + neg_ids[26:])
    fold_entry = {
        "fold": 0,
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "excluded_cross_partition": [],
        "auxiliary_train": list(range(12)),
        "auxiliary_val": list(range(12, 16)),
    }
    prot_clusters = {sequence_sha256(s): f"pc_{i}" for i, s in enumerate(prot_pack["sequences"])}
    pep_clusters = {sequence_sha256(s): f"qc_{i}" for i, s in enumerate(pep_pack["sequences"])}
    splits = {}
    for sname, scen, iso in [
        ("exact_protein", "protein", "exact_entities"),
        ("component_protein", "protein", "sequence_clusters"),
        ("component_peptide", "peptide", "sequence_clusters"),
        ("component_both", "both", "sequence_clusters"),
        ("exact_random", "random", "random_pairs"),
    ]:
        splits[sname] = {
            "protocol_id": f"dry_run_{sname}",
            "scenario": scen,
            "isolation": iso,
            "seed": seed,
            "folds": [fold_entry],
            "protein_clusters": prot_clusters,
            "peptide_clusters": pep_clusters,
        }
    splits["nested_inner_fold1"] = {
        "protocol_id": "dry_run_inner",
        "train": train_ids[:32],
        "val": train_ids[32:],
        "cal_fit": val_ids[:4],
        "cal_eval": val_ids[4:],
    }

    pair_prot_t = torch.tensor(pair_prot_idx, dtype=torch.int64)
    pair_pep_t = torch.tensor(pair_pep_idx, dtype=torch.int64)
    labels_t = torch.tensor(labels, dtype=torch.float32)

    umppi_dry = {
        "dataset_name": "umppi_main",
        "mode": "dry-run",
        "vocab": AMINO_ACID_VOCAB,
        "pad_idx": PAD_IDX,
        "aa_physchem_table": physchem_table,
        "encode_window_size": ENCODE_WINDOW_SIZE,
        "encode_window_stride": ENCODE_WINDOW_STRIDE,
        "readout_window_size": READOUT_WINDOW_SIZE,
        "readout_window_stride": READOUT_WINDOW_STRIDE,
        "proteins": {k: v for k, v in prot_pack.items() if k != "seq_to_idx"},
        "peptides": {k: v for k, v in pep_pack.items() if k != "seq_to_idx"},
        "pair_protein_idx": pair_prot_t,
        "pair_peptide_idx": pair_pep_t,
        "pair_protein_lengths": prot_pack["lengths"][pair_prot_t],
        "pair_peptide_lengths": pep_pack["lengths"][pair_pep_t],
        "labels": labels_t,
        "has_protein_sites": torch.tensor([s is not None for s in protein_sites], dtype=torch.bool),
        "has_peptide_sites": torch.tensor([s is not None for s in peptide_sites], dtype=torch.bool),
        "protein_sites": protein_sites,
        "peptide_sites": peptide_sites,
        "splits": splits,
    }
    atomic_torch_save(out_dir / "umppi_main.pt", umppi_dry)

    # Synthetic 16-pair external challenge
    ext_prots = ["".join(rng.choice(canon_aa) for _ in range(rng.randint(80, 620))) for _ in range(8)]
    ext_peps = ["".join(rng.choice(canon_aa) for _ in range(rng.randint(8, 24))) for _ in range(8)]
    ep_pack = pack_unique_sequences(ext_prots, physchem_table)
    eq_pack = pack_unique_sequences(ext_peps, physchem_table)
    ext_pi = torch.tensor(list(range(8)) + list(range(8)), dtype=torch.int64)
    ext_qi = torch.tensor(list(range(8)) + [(i + 1) % 8 for i in range(8)], dtype=torch.int64)
    ext_lbl = torch.tensor([1.0] * 8 + [0.0] * 8, dtype=torch.float32)
    ext_dry = {
        "dataset_name": "external_challenge",
        "mode": "dry-run",
        "vocab": AMINO_ACID_VOCAB,
        "pad_idx": PAD_IDX,
        "aa_physchem_table": physchem_table,
        "encode_window_size": ENCODE_WINDOW_SIZE,
        "encode_window_stride": ENCODE_WINDOW_STRIDE,
        "readout_window_size": READOUT_WINDOW_SIZE,
        "readout_window_stride": READOUT_WINDOW_STRIDE,
        "proteins": {k: v for k, v in ep_pack.items() if k != "seq_to_idx"},
        "peptides": {k: v for k, v in eq_pack.items() if k != "seq_to_idx"},
        "pair_protein_idx": ext_pi,
        "pair_peptide_idx": ext_qi,
        "pair_protein_lengths": ep_pack["lengths"][ext_pi],
        "pair_peptide_lengths": eq_pack["lengths"][ext_qi],
        "labels": ext_lbl,
        "origins": ["dry_run_pos"] * 8 + ["dry_run_decoy"] * 8,
    }
    atomic_torch_save(out_dir / "external_challenge.pt", ext_dry)

    # Synthetic 16-pair affinity table
    aff_dry = {
        "dataset_name": "affinity_auxiliary",
        "mode": "dry-run",
        "role": "pre_registered_negative_control_only",
        "vocab": AMINO_ACID_VOCAB,
        "pad_idx": PAD_IDX,
        "aa_physchem_table": physchem_table,
        "proteins": {k: v for k, v in ep_pack.items() if k != "seq_to_idx"},
        "peptides": {k: v for k, v in eq_pack.items() if k != "seq_to_idx"},
        "pair_protein_idx": ext_pi,
        "pair_peptide_idx": ext_qi,
        "affinity_molar": torch.full((16,), 1e-6, dtype=torch.float64),
        "delta_g": torch.full((16,), 0.592 * math.log(1e-6), dtype=torch.float32),
    }
    atomic_torch_save(out_dir / "affinity_auxiliary.pt", aff_dry)

    manifest = {
        "mode": "dry-run",
        "framework": "PepAnchor",
        "seed": seed,
        "datasets": [
            {
                "dataset_name": "umppi_main",
                "file": "umppi_main.pt",
                "tensor_compounds": len(pep_pack["sequences"]),
                "tensor_proteins": len(prot_pack["sequences"]),
                "tensor_interactions": num_pairs,
                "table1_compounds": len(pep_pack["sequences"]),
                "table1_proteins": len(prot_pack["sequences"]),
                "table1_active": num_pairs // 2,
                "table1_inactive": num_pairs // 2,
            },
            {
                "dataset_name": "external_challenge",
                "file": "external_challenge.pt",
                "tensor_compounds": len(eq_pack["sequences"]),
                "tensor_proteins": len(ep_pack["sequences"]),
                "tensor_interactions": 16,
                "table1_compounds": len(eq_pack["sequences"]),
                "table1_proteins": len(ep_pack["sequences"]),
                "table1_active": 8,
                "table1_inactive": 8,
            },
        ],
    }
    atomic_write_json(out_dir / "dataset_manifest.json", manifest)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare PepAnchor datasets (offline full or isolated dry-run).")
    parser.add_argument("--mode", choices=["full", "dry-run"], default="full", help="Preprocessing mode.")
    parser.add_argument("--raw-dir", type=str, default="./data/raw", help="Relative path to bundled raw datasets.")
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Output directory (defaults to ./data/processed for full, ./data_dry_run for dry-run).",
    )
    parser.add_argument(
        "--download-local",
        action="store_true",
        help="Verify bundled local raw datasets exist offline with exact SHA-256 checksums and exit.",
    )
    parser.add_argument(
        "--encode-esm",
        action="store_true",
        help="Optionally extract frozen ESM-2 510/384 overlapping residue embeddings into <esm-out-dir>.",
    )
    parser.add_argument(
        "--encode-esm-external",
        action="store_true",
        help="Incrementally encode ONLY the 259 External-772 proteins + 360 peptides into <esm-out-dir> (~15s on GPU) without touching ./data/processed/*.pt or existing caches.",
    )
    parser.add_argument(
        "--esm-out-dir",
        type=str,
        default=None,
        help="Output directory for ESM-2 cache (defaults to <data-dir>/esm_cache).",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow downloading ESM-2 weights from Hugging Face if not present in local offline cache.",
    )
    parser.add_argument("--esm-model", type=str, default=DEFAULT_ESM_MODEL, help="Local Hugging Face ESM-2 model path/name.")
    parser.add_argument("--device", type=str, default=None, help="Torch device for optional ESM-2 extraction.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for synthetic dry-run generation.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = Path(args.raw_dir)
    if args.download_local:
        verify_local_raw_files(raw_dir)
        return

    if args.encode_esm_external:
        proc_dir = Path(args.data_dir) if args.data_dir else Path("./data/processed")
        esm_dir = Path(args.esm_out_dir) if args.esm_out_dir else (proc_dir / "esm_cache")
        encode_esm_external_only(
            raw_dir=raw_dir,
            proc_dir=proc_dir,
            esm_out_dir=esm_dir,
            model_name=args.esm_model,
            device_str=args.device,
            local_files_only=(not args.allow_download),
        )
        return

    if args.mode == "full":
        out_dir = Path(args.data_dir) if args.data_dir else Path("./data/processed")
        esm_dir = Path(args.esm_out_dir) if args.esm_out_dir else (out_dir / "esm_cache")
        manifest = preprocess_full(
            raw_dir,
            out_dir,
            args.encode_esm,
            args.esm_model,
            args.device,
            esm_out_dir=esm_dir,
            local_files_only=(not args.allow_download),
        )
        print(f"[OK] Full untruncated preprocessing complete -> {out_dir}")
        for ds in manifest["datasets"]:
            print(
                f"  - {ds['dataset_name']}: file={ds['file']} | proteins={ds['tensor_proteins']} "
                f"| peptides={ds['tensor_compounds']} | pairs={ds['tensor_interactions']} "
                f"(active={ds['table1_active']}, inactive={ds['table1_inactive']})"
            )
    else:
        out_dir = Path(args.data_dir) if args.data_dir else Path("./data_dry_run")
        manifest = preprocess_dry_run(out_dir, seed=args.seed)
        print(f"[OK] Isolated dry-run preprocessing complete -> {out_dir}")
        for ds in manifest["datasets"]:
            print(
                f"  - {ds['dataset_name']}: file={ds['file']} | proteins={ds['tensor_proteins']} "
                f"| peptides={ds['tensor_compounds']} | pairs={ds['tensor_interactions']}"
            )


if __name__ == "__main__":
    main()
