#!/usr/bin/env python3
"""PyTorch Dataset, ESM-2 feature cache, and batch collation for PepAnchor.

Loads preprocessed tensors from ./data/processed/*.pt (or ./data_dry_run/*.pt),
attaches optional frozen ESM-2 1280-d residue embeddings with 8-d physicochemical
features, and produces separate sequence-validity and site-supervision masks.
"""

import hashlib
import json
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

AMINO_ACID_VOCAB = "ACDEFGHIKLMNPQRSTVWYXBZUO"
PAD_IDX = len(AMINO_ACID_VOCAB)  # 25
PHYSCHEM_DIM = 8
ESM2_DIM = 1280
ENCODE_WINDOW_SIZE = 510
ENCODE_WINDOW_STRIDE = 384


def sequence_sha256(seq: str) -> str:
    return hashlib.sha256(seq.encode("ascii")).hexdigest()


def resolve_processed_dir(data_dir: Union[str, Path]) -> Path:
    """Resolve directory containing umppi_main.pt without touching ./data/processed."""
    base = Path(data_dir)
    if (base / "umppi_main.pt").is_file():
        return base
    if (base / "processed" / "umppi_main.pt").is_file():
        return base / "processed"
    raise FileNotFoundError(
        f"Could not find umppi_main.pt in '{base}' or '{base / 'processed'}'. "
        "Run `python3 prepare_data.py --mode full` (or `--mode dry-run --data-dir ./data_dry_run`) first."
    )


def load_dataset_payload(data_dir: Union[str, Path], dataset_name: str = "umppi_main") -> dict:
    proc_dir = resolve_processed_dir(data_dir)
    pt_path = proc_dir / f"{dataset_name}.pt"
    if not pt_path.is_file():
        raise FileNotFoundError(f"Missing processed dataset tensor file: {pt_path}")
    return torch.load(pt_path, map_location="cpu", weights_only=False)


def _canonical_json_sha256(obj: dict) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class ESM2FeatureStore:
    """Read-only frozen ESM-2 residue embedding store with LRU caching.

    Accepts a single directory, a list of paths, or a comma-separated string of
    cache directories (e.g. './esm_cache_main,./data/processed/esm_cache').
    Supports cache metadata stored in either `cache.json` or `cache_meta.json`
    alongside `residues/<sha256>.pt`.
    """

    def __init__(self, roots: Union[str, Path, Sequence[Union[str, Path]]]):
        if isinstance(roots, (str, Path)):
            raw_list = [p.strip() for p in str(roots).split(",") if p.strip()]
        else:
            raw_list = [str(p).strip() for p in roots if str(p).strip()]
        if not raw_list:
            raise ValueError("ESM2FeatureStore requires at least one cache root directory.")

        self.roots_info: List[dict] = []
        missing_roots: List[str] = []
        for r_str in raw_list:
            r_path = Path(r_str)
            res_dir = r_path / "residues"
            if not res_dir.is_dir():
                missing_roots.append(str(res_dir))
                continue
            cache_json = r_path / "cache.json"
            meta_json = r_path / "cache_meta.json"
            if cache_json.is_file():
                meta = json.loads(cache_json.read_text(encoding="utf-8"))
                cid = meta.get("cache_id")
                if cid is not None:
                    expected = _canonical_json_sha256({k: v for k, v in meta.items() if k != "cache_id"})
                    if expected != cid:
                        raise ValueError(f"ESM-2 cache.json fingerprint mismatch in {r_path}")
            elif meta_json.is_file():
                meta = json.loads(meta_json.read_text(encoding="utf-8"))
                cid = meta.get("cache_id")
            else:
                meta = {"hidden_size": ESM2_DIM}
                cid = None
            h_size = int(meta.get("hidden_size", ESM2_DIM))
            self.roots_info.append(
                {"root": r_path, "res_dir": res_dir, "metadata": meta, "cache_id": cid, "hidden_size": h_size}
            )

        if not self.roots_info:
            raise FileNotFoundError(
                f"No valid ESM-2 cache residues directories found among: {missing_roots}"
            )
        if missing_roots:
            print(
                f"[INFO] Skipping absent secondary ESM-2 cache dir(s) {missing_roots}; "
                f"active read-only root(s): {[str(r['root']) for r in self.roots_info]}",
                flush=True,
            )

        h_sizes = {r["hidden_size"] for r in self.roots_info}
        if len(h_sizes) != 1:
            raise ValueError(f"Mismatched ESM-2 hidden sizes across cache roots: {h_sizes}")

        self.root = self.roots_info[0]["root"]
        self.res_dir = self.roots_info[0]["res_dir"]
        self.metadata = self.roots_info[0]["metadata"]
        self.cache_id = self.roots_info[0]["cache_id"]
        self.hidden_size = self.roots_info[0]["hidden_size"]

    def _locate(self, sequence: str) -> Optional[Tuple[Path, Optional[str]]]:
        fname = f"{sequence_sha256(sequence)}.pt"
        for info in self.roots_info:
            cand = info["res_dir"] / fname
            if cand.is_file():
                return cand, info["cache_id"]
        return None

    def path_for_sequence(self, sequence: str) -> Path:
        found = self._locate(sequence)
        if found is not None:
            return found[0]
        return self.res_dir / f"{sequence_sha256(sequence)}.pt"

    def has_sequence(self, sequence: str) -> bool:
        return self._locate(sequence) is not None

    def has_sequence_with_cap(self, full_seq: str, cap: Optional[int] = None) -> bool:
        if cap is None or len(full_seq) <= cap:
            return self.has_sequence(full_seq)
        return self.has_sequence(full_seq[:cap]) or self.has_sequence(full_seq)

    def verify_sequences(self, sequences: Sequence[str]) -> Tuple[int, int]:
        uniq = set(sequences)
        found = sum(1 for s in uniq if self.has_sequence(s))
        return found, len(uniq)

    def verify_sequences_with_cap(
        self,
        protein_seqs: Sequence[str],
        peptide_seqs: Sequence[str],
        cap: Optional[int] = None,
    ) -> Tuple[int, int]:
        uniq_p = set(protein_seqs)
        uniq_q = set(peptide_seqs)
        found_p = sum(1 for s in uniq_p if self.has_sequence_with_cap(s, cap))
        found_q = sum(1 for s in uniq_q if self.has_sequence(s))
        return found_p + found_q, len(uniq_p) + len(uniq_q)

    @lru_cache(maxsize=128)
    def get(self, sequence: str) -> torch.Tensor:
        located = self._locate(sequence)
        if located is None:
            raise FileNotFoundError(
                f"Missing cached ESM-2 tensor for sequence len={len(sequence)} ({sequence[:16]}...) "
                f"in {[str(r['root']) for r in self.roots_info]}"
            )
        pt_path, expected_cid = located
        item = torch.load(pt_path, map_location="cpu", weights_only=True)
        x = item["residues"]
        if expected_cid is not None and item.get("cache_id") is not None:
            if item["cache_id"] != expected_cid:
                raise ValueError(f"Stale ESM-2 cache_id in {pt_path}")
        if item.get("sequence_id") is not None and item["sequence_id"] != sequence_sha256(sequence):
            raise ValueError(f"Corrupt sequence_id in {pt_path}")
        if tuple(x.shape) != (len(sequence), self.hidden_size) or not torch.isfinite(x).all():
            raise ValueError(
                f"Corrupt ESM-2 tensor shape/values in {pt_path}: got {tuple(x.shape)}, expected ({len(sequence)}, {self.hidden_size})"
            )
        return x

    def get_for_sequence(self, full_seq: str, cap: Optional[int] = None) -> torch.Tensor:
        """Load full-length or prefix-capped residue embeddings.

        Uses the full sequence when `cap` is None or `len(full_seq) <= cap`.
        When capped, prefers a separately encoded `full_seq[:cap]` entry if present
        and falls back to slicing `full_seq[:cap]`.
        """
        if cap is None or len(full_seq) <= cap:
            return self.get(full_seq)
        prefix = full_seq[:cap]
        if self.has_sequence(prefix):
            return self.get(prefix)
        if self.has_sequence(full_seq):
            return self.get(full_seq)[:cap]
        raise FileNotFoundError(
            f"Missing cached ESM-2 tensor for sequence len={len(full_seq)} (or prefix len={cap}) "
            f"in {[str(r['root']) for r in self.roots_info]}"
        )


def auto_detect_esm_cache(data_dir: Union[str, Path], esm_cache_arg: Optional[str] = None) -> Optional[ESM2FeatureStore]:
    """Resolve optional ESM-2 cache path(s), returning None when unavailable."""
    if esm_cache_arg is not None:
        cleaned = str(esm_cache_arg).strip()
        if cleaned.lower() in ("", "none", "off", "false"):
            return None
        return ESM2FeatureStore(cleaned)
    proc_dir = resolve_processed_dir(data_dir)
    default_cache = proc_dir / "esm_cache"
    if (default_cache / "residues").is_dir() and any((default_cache / "residues").glob("*.pt")):
        return ESM2FeatureStore(default_cache)
    return None


def get_split_indices(payload: dict, split_name: str = "component_protein", fold: int = 0) -> dict:
    """Retrieve train/val/test and optional calibration/auxiliary row index lists from payload."""
    splits = payload.get("splits", {})
    if split_name not in splits:
        raise KeyError(f"Unknown split '{split_name}'. Available splits: {sorted(splits.keys())}")
    sp = splits[split_name]

    if split_name == "nested_inner_fold1":
        # Nested inner split lives inside outer fold-1 dev; test defaults to cal_eval
        return {
            "split_name": split_name,
            "fold": 0,
            "protocol_id": sp.get("protocol_id", "nested_inner_fold1"),
            "train": list(sp["train"]),
            "val": list(sp["val"]),
            "test": list(sp.get("cal_eval", sp["val"])),
            "cal_fit": list(sp.get("cal_fit", [])),
            "cal_eval": list(sp.get("cal_eval", [])),
            "auxiliary_train": [],
            "auxiliary_val": [],
            "protein_clusters": splits.get("exact_protein", {}).get("protein_clusters", {}),
            "peptide_clusters": splits.get("exact_protein", {}).get("peptide_clusters", {}),
        }

    folds = sp["folds"]
    if not 0 <= fold < len(folds):
        raise ValueError(f"Fold {fold} out of range for split '{split_name}' (has {len(folds)} fold(s)).")
    f_entry = folds[fold]
    return {
        "split_name": split_name,
        "fold": int(fold),
        "protocol_id": sp.get("protocol_id", split_name),
        "train": list(f_entry["train"]),
        "val": list(f_entry["val"]),
        "test": list(f_entry["test"]),
        "cal_fit": [],
        "cal_eval": [],
        "auxiliary_train": list(f_entry.get("auxiliary_train", [])),
        "auxiliary_val": list(f_entry.get("auxiliary_val", [])),
        "protein_clusters": sp.get("protein_clusters", {}),
        "peptide_clusters": sp.get("peptide_clusters", {}),
    }


def compute_site_pos_weight(
    payload: dict,
    indices: Sequence[int],
    side: str = "protein",
    gamma: float = 1.0,
) -> float:
    """Compute chain-asymmetric positive class weight from training-split residue counts."""
    if gamma == 0.0:
        return 1.0
    if side not in ("protein", "peptide"):
        raise ValueError(f"Invalid side '{side}'; expected 'protein' or 'peptide'")
    site_key = "protein_sites" if side == "protein" else "peptide_sites"
    len_key = "pair_protein_lengths" if side == "protein" else "pair_peptide_lengths"
    sites_all = payload.get(site_key)
    if sites_all is None:
        return 1.0
    lengths_all = payload[len_key]
    positive = 0
    negative = 0
    for idx in indices:
        s = sites_all[idx]
        if s is not None:
            pos_n = len(s)
            tot_n = int(lengths_all[idx].item())
            positive += pos_n
            negative += max(0, tot_n - pos_n)
    if positive == 0:
        return 1.0
    ratio = negative / max(positive, 1)
    return float(min(20.0, max(1.0, ratio ** gamma)))


def build_auxiliary_targets(
    aff_payload: dict,
    indices: Sequence[int],
    mode: str = "real",
    seed: int = 42,
) -> Tuple[Dict[int, float], dict]:
    """Standardize auxiliary delta_g targets with optional seed-matched shuffled negative control."""
    if mode not in ("real", "shuffled"):
        raise ValueError(f"Invalid auxiliary_labels mode: {mode}")
    delta_g = aff_payload["delta_g"]
    values = [float(delta_g[i].item()) for i in indices]
    if mode == "shuffled":
        if len(set(values)) >= 2:
            random.Random(seed).shuffle(values)
    mean = float(np.mean(values)) if values else 0.0
    scale = max(float(np.std(values)) if values else 1.0, 1e-6)
    targets = {int(i): (float(v) - mean) / scale for i, v in zip(indices, values)}
    meta = {
        "mode": mode,
        "seed": int(seed),
        "mean": mean,
        "scale": scale,
        "count": len(indices),
    }
    return targets, meta


class ProteinPeptidePairDataset(Dataset):
    """PyTorch Dataset over packed full-length receptor-peptide interaction pairs.

    Supports both:
      - Precomputed frozen ESM-2 residue embeddings (when esm_store is supplied)
      - Direct AA integer tokens + deterministic 8D physicochemical descriptors
        (when esm_store is None, enabling offline/dry-run and token-encoder training)
    """

    def __init__(
        self,
        payload: dict,
        indices: Sequence[int],
        full_protein: bool = True,
        max_protein_len: Optional[int] = None,
        esm_store: Optional[ESM2FeatureStore] = None,
        affinity_targets: Optional[Dict[int, float]] = None,
        is_affinity: bool = False,
    ):
        self.payload = payload
        self.indices = [int(i) for i in indices]
        self.full_protein = bool(full_protein)
        # Explicit full_protein=False caps receptors at 510 aa
        if not self.full_protein:
            self.effective_max_protein_len: Optional[int] = (
                min(ENCODE_WINDOW_SIZE, max_protein_len)
                if max_protein_len is not None
                else ENCODE_WINDOW_SIZE
            )
        else:
            self.effective_max_protein_len = max_protein_len

        self.esm_store = esm_store
        self.affinity_targets = affinity_targets
        self.is_affinity = bool(is_affinity)

        self.prot_pack = payload["proteins"]
        self.pep_pack = payload["peptides"]
        self.pair_prot_idx = payload["pair_protein_idx"]
        self.pair_pep_idx = payload["pair_peptide_idx"]
        self.physchem_table = payload["aa_physchem_table"]
        self.labels = payload.get("labels")
        self.delta_g = payload.get("delta_g")
        self.protein_sites = payload.get("protein_sites")
        self.peptide_sites = payload.get("peptide_sites")

    def __len__(self) -> int:
        return len(self.indices)

    def _slice_tokens(self, pack: dict, seq_idx: int, max_len: Optional[int] = None) -> torch.Tensor:
        start = int(pack["offsets"][seq_idx].item())
        end = int(pack["offsets"][seq_idx + 1].item())
        if max_len is not None:
            end = min(end, start + max_len)
        return pack["tokens_flat"][start:end].to(torch.long)

    def __getitem__(self, offset: int) -> dict:
        row_id = self.indices[offset]
        pi = int(self.pair_prot_idx[row_id].item())
        qi = int(self.pair_pep_idx[row_id].item())

        p_seq_full = self.prot_pack["sequences"][pi]
        q_seq_full = self.pep_pack["sequences"][qi]
        p_full_len = len(p_seq_full)
        q_full_len = len(q_seq_full)

        cap = self.effective_max_protein_len
        p_seq_eff = p_seq_full[:cap] if cap is not None else p_seq_full
        p_eff_len = len(p_seq_eff)

        p_tokens = self._slice_tokens(self.prot_pack, pi, max_len=cap)
        q_tokens = self._slice_tokens(self.pep_pack, qi, max_len=None)
        p_phys = self.physchem_table[p_tokens]
        q_phys = self.physchem_table[q_tokens]

        p_true_sites = self.protein_sites[row_id] if self.protein_sites is not None else None
        q_true_sites = self.peptide_sites[row_id] if self.peptide_sites is not None else None

        p_site_target = torch.full((p_eff_len,), -1.0, dtype=torch.float32)
        if p_true_sites is not None:
            p_site_target.zero_()
            for pos in p_true_sites:
                if pos < p_eff_len:
                    p_site_target[pos] = 1.0

        q_site_target = torch.full((q_full_len,), -1.0, dtype=torch.float32)
        if q_true_sites is not None:
            q_site_target.zero_()
            for pos in q_true_sites:
                if pos < q_full_len:
                    q_site_target[pos] = 1.0

        label = -1.0 if (self.is_affinity or self.labels is None) else float(self.labels[row_id].item())
        if self.affinity_targets is not None and row_id in self.affinity_targets:
            dg_val = float(self.affinity_targets[row_id])
        elif self.delta_g is not None:
            dg_val = float(self.delta_g[row_id].item())
        else:
            dg_val = 0.0

        item = {
            "row_id": row_id,
            "p_tokens": p_tokens,
            "q_tokens": q_tokens,
            "p_phys": p_phys,
            "q_phys": q_phys,
            "p_sites": p_site_target,
            "q_sites": q_site_target,
            "p_full_len": p_full_len,
            "q_full_len": q_full_len,
            "p_true_sites": p_true_sites,
            "q_true_sites": q_true_sites,
            "label": label,
            "delta_g": dg_val,
            "prot_sha256": self.prot_pack["sha256"][pi],
            "pep_sha256": self.pep_pack["sha256"][qi],
        }
        if self.esm_store is not None:
            item["p"] = self.esm_store.get_for_sequence(p_seq_full, cap=cap).float()
            item["q"] = self.esm_store.get(q_seq_full).float()
        return item


def collate_pairs(items: List[dict]) -> dict:
    """Collate variable-length receptor-peptide pairs with sequence and site masks."""
    batch = {
        "row_id": torch.tensor([r["row_id"] for r in items], dtype=torch.long),
        "label": torch.tensor([r["label"] for r in items], dtype=torch.float32),
        "delta_g": torch.tensor([r["delta_g"] for r in items], dtype=torch.float32),
        "p_full_len": [int(r["p_full_len"]) for r in items],
        "q_full_len": [int(r["q_full_len"]) for r in items],
        "p_true_sites": [r["p_true_sites"] for r in items],
        "q_true_sites": [r["q_true_sites"] for r in items],
        "prot_sha256": [r["prot_sha256"] for r in items],
        "pep_sha256": [r["pep_sha256"] for r in items],
    }
    has_esm = "p" in items[0]
    for prefix in ("p", "q"):
        lengths = torch.tensor([len(r[prefix + "_tokens"]) for r in items], dtype=torch.long)
        max_len = int(lengths.max().item())
        batch[prefix + "_mask"] = torch.arange(max_len)[None, :] < lengths[:, None]
        batch[prefix + "_tokens"] = pad_sequence(
            [r[prefix + "_tokens"] for r in items], batch_first=True, padding_value=PAD_IDX
        )
        batch[prefix + "_phys"] = pad_sequence(
            [r[prefix + "_phys"] for r in items], batch_first=True, padding_value=0.0
        )
        batch[prefix + "_sites"] = pad_sequence(
            [r[prefix + "_sites"] for r in items], batch_first=True, padding_value=-1.0
        )
        if has_esm:
            batch[prefix] = pad_sequence(
                [r[prefix] for r in items], batch_first=True, padding_value=0.0
            )
    return batch


def get_dataloaders(
    data_dir: Union[str, Path] = "./data",
    split_name: str = "component_protein",
    fold: int = 0,
    batch_size: int = 4,
    eval_batch_size: Optional[int] = None,
    full_protein: bool = True,
    max_protein_len: Optional[int] = None,
    esm_cache: Optional[str] = None,
    seed: int = 42,
    num_workers: int = 0,
    site_pos_gamma: float = 1.0,
    auxiliary_weight: float = 0.0,
    auxiliary_labels: str = "real",
    include_external: bool = False,
    site_only_train: bool = False,
    require_protein_sites: bool = False,
    require_peptide_sites: bool = False,
) -> dict:
    """Build deterministic DataLoaders + split metadata for PepAnchor & all comparators."""
    proc_dir = resolve_processed_dir(data_dir)
    main_payload = load_dataset_payload(proc_dir, "umppi_main")
    split_info = get_split_indices(main_payload, split_name=split_name, fold=fold)
    esm_store = auto_detect_esm_cache(proc_dir, esm_cache)
    eval_bs = int(eval_batch_size or max(batch_size, 8))

    # Optional site-only training filter (validation and test splits remain unchanged)
    train_indices = list(split_info["train"])
    if site_only_train and (require_protein_sites or require_peptide_sites):
        p_sites_all = main_payload.get("protein_sites")
        q_sites_all = main_payload.get("peptide_sites")
        filtered = []
        for idx in train_indices:
            has_p = (p_sites_all is not None and p_sites_all[idx] is not None)
            has_q = (q_sites_all is not None and q_sites_all[idx] is not None)
            if (require_protein_sites and has_p) or (require_peptide_sites and has_q):
                filtered.append(idx)
        if filtered:
            train_indices = filtered

    # Validate ESM cache coverage if enabled (with prefix-cap fallback for 679/800/1200 baselines)
    use_esm = False
    input_dim = ESM2_DIM
    cap = (
        min(ENCODE_WINDOW_SIZE, max_protein_len)
        if (not full_protein and max_protein_len is not None)
        else (ENCODE_WINDOW_SIZE if not full_protein else max_protein_len)
    )
    if esm_store is not None:
        needed_prots = set()
        needed_peps = set()
        for idx in train_indices + split_info["val"] + split_info["test"]:
            pi = int(main_payload["pair_protein_idx"][idx].item())
            qi = int(main_payload["pair_peptide_idx"][idx].item())
            needed_prots.add(main_payload["proteins"]["sequences"][pi])
            needed_peps.add(main_payload["peptides"]["sequences"][qi])
        found, total = esm_store.verify_sequences_with_cap(list(needed_prots), list(needed_peps), cap=cap)
        if found == total:
            use_esm = True
            input_dim = esm_store.hidden_size
        elif esm_cache is not None and str(esm_cache).strip().lower() not in ("", "none", "off", "false"):
            raise FileNotFoundError(
                f"ESM-2 cache '{esm_cache}' is incomplete for split '{split_name}' fold {fold}: "
                f"found {found}/{total} sequences (cap={cap}). Run `python3 prepare_data.py --mode full --encode-esm` first."
            )
        else:
            esm_store = None

    def _make_loader(ds: Dataset, bs: int, shuffle: bool, gen_seed: int) -> DataLoader:
        gen = torch.Generator().manual_seed(int(gen_seed))
        return DataLoader(
            ds,
            batch_size=bs,
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=gen,
            collate_fn=collate_pairs,
        )

    train_ds = ProteinPeptidePairDataset(
        main_payload,
        train_indices,
        full_protein=full_protein,
        max_protein_len=max_protein_len,
        esm_store=esm_store,
    )
    val_ds = ProteinPeptidePairDataset(
        main_payload,
        split_info["val"],
        full_protein=full_protein,
        max_protein_len=max_protein_len,
        esm_store=esm_store,
    )
    test_ds = ProteinPeptidePairDataset(
        main_payload,
        split_info["test"],
        full_protein=full_protein,
        max_protein_len=max_protein_len,
        esm_store=esm_store,
    )

    train_loader = _make_loader(train_ds, batch_size, shuffle=True, gen_seed=seed)
    val_loader = _make_loader(val_ds, eval_bs, shuffle=False, gen_seed=11)
    test_loader = _make_loader(test_ds, eval_bs, shuffle=False, gen_seed=13)

    cal_fit_loader = None
    cal_eval_loader = None
    if split_info["cal_fit"] and split_info["cal_eval"]:
        cal_fit_loader = _make_loader(
            ProteinPeptidePairDataset(
                main_payload,
                split_info["cal_fit"],
                full_protein=full_protein,
                max_protein_len=max_protein_len,
                esm_store=esm_store,
            ),
            eval_bs,
            shuffle=False,
            gen_seed=17,
        )
        cal_eval_loader = _make_loader(
            ProteinPeptidePairDataset(
                main_payload,
                split_info["cal_eval"],
                full_protein=full_protein,
                max_protein_len=max_protein_len,
                esm_store=esm_store,
            ),
            eval_bs,
            shuffle=False,
            gen_seed=19,
        )

    # Optional auxiliary Kd loaders for negative-control experiments
    aux_train_loader = None
    aux_val_loader = None
    aux_meta = None
    if auxiliary_weight > 0.0 and (proc_dir / "affinity_auxiliary.pt").is_file():
        aff_payload = load_dataset_payload(proc_dir, "affinity_auxiliary")
        n_aff = int(aff_payload["pair_protein_idx"].shape[0])
        aux_train_ids = [i for i in split_info["auxiliary_train"] if 0 <= i < n_aff]
        aux_val_ids = [i for i in split_info["auxiliary_val"] if 0 <= i < n_aff]
        if not aux_train_ids:
            # Fallback deterministic 80/20 split of auxiliary table if split lacks explicit auxiliary lists
            rng_aux = random.Random(seed + 1009 * (fold + 1))
            all_aux = list(range(n_aff))
            rng_aux.shuffle(all_aux)
            cut = max(1, int(0.8 * n_aff))
            aux_train_ids, aux_val_ids = all_aux[:cut], all_aux[cut:]
        aux_targets, aux_meta = build_auxiliary_targets(
            aff_payload,
            aux_train_ids,
            mode=auxiliary_labels,
            seed=seed + 1009 * (fold + 1),
        )
        aux_train_ds = ProteinPeptidePairDataset(
            aff_payload,
            aux_train_ids,
            full_protein=full_protein,
            max_protein_len=max_protein_len,
            esm_store=esm_store if use_esm else None,
            affinity_targets=aux_targets,
            is_affinity=True,
        )
        aux_val_ds = ProteinPeptidePairDataset(
            aff_payload,
            aux_val_ids,
            full_protein=full_protein,
            max_protein_len=max_protein_len,
            esm_store=esm_store if use_esm else None,
            is_affinity=True,
        )
        aux_train_loader = _make_loader(aux_train_ds, batch_size, shuffle=True, gen_seed=seed + 1)
        aux_val_loader = _make_loader(aux_val_ds, eval_bs, shuffle=False, gen_seed=12)

    external_loader = None
    if include_external and (proc_dir / "external_challenge.pt").is_file():
        ext_payload = load_dataset_payload(proc_dir, "external_challenge")
        ext_n = int(ext_payload["labels"].shape[0])
        ext_esm = esm_store
        if ext_esm is not None:
            f_ext, t_ext = ext_esm.verify_sequences_with_cap(
                ext_payload["proteins"]["sequences"],
                ext_payload["peptides"]["sequences"],
                cap=cap,
            )
            if f_ext < t_ext:
                print(
                    f"[WARN] External-772 ESM-2 cache incomplete ({f_ext}/{t_ext} sequences found); "
                    "skipping external_challenge evaluation for this run. To enable External-772 evaluation "
                    "without touching your existing cache, run (~15s on GPU): "
                    "`python3 prepare_data.py --mode full --encode-esm-external` and pass "
                    "`ESM_CACHE_DIR=<existing_cache>,./data/processed/esm_cache`.",
                    flush=True,
                )
                ext_esm = None
        if (not use_esm) or (ext_esm is not None):
            ext_ds = ProteinPeptidePairDataset(
                ext_payload,
                list(range(ext_n)),
                full_protein=full_protein,
                max_protein_len=max_protein_len,
                esm_store=ext_esm if use_esm else None,
            )
            external_loader = _make_loader(ext_ds, eval_bs, shuffle=False, gen_seed=23)

    p_pos_weight = compute_site_pos_weight(main_payload, split_info["train"], side="protein", gamma=site_pos_gamma)
    q_pos_weight = compute_site_pos_weight(main_payload, split_info["train"], side="peptide", gamma=site_pos_gamma)

    return {
        "train_loader": train_loader,
        "val_loader": val_loader,
        "test_loader": test_loader,
        "cal_fit_loader": cal_fit_loader,
        "cal_eval_loader": cal_eval_loader,
        "aux_train_loader": aux_train_loader,
        "aux_val_loader": aux_val_loader,
        "aux_meta": aux_meta,
        "external_loader": external_loader,
        "main_payload": main_payload,
        "split_info": split_info,
        "use_esm_cache": use_esm,
        "input_dim": input_dim,
        "protein_pos_weight": p_pos_weight,
        "peptide_pos_weight": q_pos_weight,
        "effective_max_protein_len": train_ds.effective_max_protein_len,
        "train_filtered_count": len(train_indices),
    }


def extract_shallow_pair_features(
    payload: dict,
    indices: Sequence[int],
    esm_store: Optional[ESM2FeatureStore] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build mean-pooled pair descriptors [p, q, p*q, |p-q|] for ExtraTrees & L2-LogReg baselines.

    When ESM-2 cache is available, produces the exact 4 * (1280 + 8) = 5,152-d summary vector.
    When running offline without ESM-2 cache, produces deterministic AA-composition (25-d) +
    8D physicochemical + log-length (1-d) = 34-d per chain -> 136-d pair summary vector.
    """
    prot_pack = payload["proteins"]
    pep_pack = payload["peptides"]
    pair_pi = payload["pair_protein_idx"]
    pair_qi = payload["pair_peptide_idx"]
    labels = payload["labels"]

    prot_cache: Dict[int, np.ndarray] = {}
    pep_cache: Dict[int, np.ndarray] = {}

    def _chain_vec(pack: dict, idx: int, cache: Dict[int, np.ndarray]) -> np.ndarray:
        if idx in cache:
            return cache[idx]
        phys_mean = pack["physchem_mean"][idx].numpy().astype(np.float32)
        seq = pack["sequences"][idx]
        if esm_store is not None and esm_store.has_sequence(seq):
            emb_mean = esm_store.get(seq).float().mean(dim=0).numpy().astype(np.float32)
            vec = np.concatenate([emb_mean, phys_mean], axis=0)
        else:
            start = int(pack["offsets"][idx].item())
            end = int(pack["offsets"][idx + 1].item())
            toks = pack["tokens_flat"][start:end].numpy()
            comp = np.bincount(toks, minlength=len(AMINO_ACID_VOCAB)).astype(np.float32)
            comp /= max(1.0, float(len(toks)))
            log_len = np.array([np.log1p(float(len(toks))) / 10.0], dtype=np.float32)
            vec = np.concatenate([comp, phys_mean, log_len], axis=0)
        cache[idx] = vec
        return vec

    feats = []
    ys = []
    for row_id in indices:
        pi = int(pair_pi[row_id].item())
        qi = int(pair_qi[row_id].item())
        pv = _chain_vec(prot_pack, pi, prot_cache)
        qv = _chain_vec(pep_pack, qi, pep_cache)
        pair_v = np.concatenate([pv, qv, pv * qv, np.abs(pv - qv)], axis=0)
        feats.append(pair_v)
        ys.append(int(labels[row_id].item()))

    return np.asarray(feats, dtype=np.float32), np.asarray(ys, dtype=np.int64)
