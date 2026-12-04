#!/usr/bin/env python3
"""Training loop, checkpoint resume, progress logging, and evaluation handoff.

Supports sample-weighted gradient accumulation, linear warmup with cosine decay,
gradient norm clipping, CUDA AMP mixed precision, task- and epoch-level resume,
and persistence of best validation checkpoints to checkpoints/best.pth.
"""

import argparse
import json
import math
import os
import random
import threading
import time
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None

import numpy as np
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.nn import functional as F

from dataset import (
    auto_detect_esm_cache,
    extract_shallow_pair_features,
    get_dataloaders,
    get_split_indices,
    load_dataset_payload,
    resolve_processed_dir,
)
from model import (
    SHALLOW_MODEL_NAMES,
    build_model,
    canonical_model_name,
    classification_objective,
    count_parameters,
    merge_auxiliary_gradients,
    model_inputs,
    resolve_ablation_config,
)
from test import (
    atomic_write_json,
    compute_binary_metrics,
    compute_perturbation_faithfulness,
    evaluate_model,
    fit_temperature_scaling,
    now_iso,
    save_binary_predictions_npz,
    save_site_predictions_npz,
)


def default_training_config(mode: str = "full") -> dict:
    """Default training configuration (100 epochs in full mode; see paper_protocol_config for 30-epoch runs)."""
    return {
        "mode": mode,
        "epochs": 2 if mode == "dry-run" else 100,
        "batch_size": 8 if mode == "dry-run" else 4,
        "accumulation_steps": 1 if mode == "dry-run" else 8,
        "learning_rate": 3e-4,
        "weight_decay": 1e-2,
        "warmup_epochs": 1 if mode == "dry-run" else 3,
        "max_grad_norm": 1.0,
        "patience": 0,
        "min_delta": 1e-4,
        "auxiliary_weight": 0.0,
        "auxiliary_mode": "aligned",
        "auxiliary_labels": "real",
        "protein_site_weight": 0.1,
        "peptide_site_weight": 0.1,
        "site_pos_gamma": 1.0,
        "hidden_dim": 128,
        "heads": 4,
        "dropout": 0.15,
        "window_size": 256,
        "window_stride": 192,
        "token_embed_dim": 32 if mode == "dry-run" else 64,
    }


def paper_protocol_config() -> dict:
    """30-epoch training protocol used in the paper (AdamW lr=3e-4, wd=1e-2, 4x8 accum, patience=0)."""
    cfg = default_training_config(mode="full")
    cfg["epochs"] = 30
    return cfg


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def atomic_torch_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


@contextmanager
def _file_lock(lock_path: Path):
    """Advisory POSIX flock serializing concurrent multi-shard checkpoint updates."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    if fcntl is None:
        yield
        return
    with lock_path.open("a+") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def capture_rng_state(loaders: Dict[str, object]) -> dict:
    np_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "loaders": {
            k: ldr.generator.get_state()
            for k, ldr in loaders.items()
            if ldr is not None and getattr(ldr, "generator", None) is not None
        },
    }


def restore_rng_state(state: dict, loaders: Dict[str, object]) -> None:
    random.setstate(state["python"])
    a, b, c, d, e = state["numpy"]
    np.random.set_state((a, np.array(b, dtype=np.uint32), c, d, e))
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])
    for k, ldr in loaders.items():
        if k in state.get("loaders", {}) and ldr is not None and getattr(ldr, "generator", None) is not None:
            ldr.generator.set_state(state["loaders"][k])


def update_progress_status(
    base_dir: Path,
    exp_id: str,
    epoch: int,
    total_epochs: int,
    best_val_metric: float,
    metric_name: str,
    device_str: str,
    task_index: int = 1,
    total_tasks: int = 1,
    completed_tasks: int = 0,
    started_at: Optional[float] = None,
    state: str = "running",
    shard_index: Optional[int] = None,
    num_shards: int = 1,
) -> None:
    elapsed = (time.monotonic() - started_at) if started_at is not None else 0.0
    frac = max(1e-6, float(epoch) / max(1, total_epochs))
    eta = max(0.0, elapsed * (1.0 - frac) / frac) if epoch > 0 else None
    payload = {
        "state": state,
        "current_task": exp_id,
        "task_index": int(task_index),
        "completed_tasks": int(completed_tasks),
        "total_tasks": int(total_tasks),
        "epoch": int(epoch),
        "total_epochs": int(total_epochs),
        "best_val_metric": float(best_val_metric) if math.isfinite(best_val_metric) else None,
        "selection_metric": metric_name,
        "device": device_str,
        "elapsed_sec": round(elapsed, 2),
        "eta_task_sec": round(eta, 2) if eta is not None else None,
        "updated_at": now_iso(),
    }
    if num_shards > 1 and shard_index is not None:
        payload["shard_index"] = int(shard_index)
        payload["num_shards"] = int(num_shards)
        status_name = f"progress_status_shard{int(shard_index)}.json"
    else:
        status_name = "progress_status.json"
    atomic_write_json(base_dir / "results" / "logs" / status_name, payload)


def _select_validation_score(val_metrics: dict, task_caps: dict) -> Tuple[float, str]:
    if task_caps.get("binary", True) and val_metrics.get("AUROC") is not None:
        return float(val_metrics["AUROC"]), "AUROC"
    if task_caps.get("binary", True) and val_metrics.get("AUPRC") is not None:
        return float(val_metrics["AUPRC"]), "AUPRC"
    if val_metrics.get("Prot_Full_AP") is not None:
        return float(val_metrics["Prot_Full_AP"]), "Prot_Full_AP"
    if val_metrics.get("Prot_PredictedScope_AP") is not None:
        return float(val_metrics["Prot_PredictedScope_AP"]), "Prot_PredictedScope_AP"
    if val_metrics.get("Pep_Site_AP") is not None:
        return float(val_metrics["Pep_Site_AP"]), "Pep_Site_AP"
    return 0.0, "fallback"


def _maybe_update_global_best_pth(
    ckpt_dir: Path,
    ckpt_payload: dict,
    model_name: str,
    ablation: str,
    split_name: str,
    val_score: float,
) -> None:
    """Save checkpoints/best_<split>.pth and checkpoints/best.pth.

    Prefers full-mode checkpoints over dry-run checkpoints so smoke-test files
    do not overwrite trained weights.
    """
    is_flagship = (canonical_model_name(model_name) == "pepanchor" and ablation == "full_model")
    cur_full = (ckpt_payload.get("mode") == "full")
    split_best = ckpt_dir / f"best_{split_name}.pth"
    global_best = ckpt_dir / "best.pth"

    def _should_replace(target_path: Path) -> bool:
        if not target_path.is_file():
            return True
        try:
            prev = torch.load(target_path, map_location="cpu", weights_only=False)
            prev_full = (prev.get("mode") == "full")
            if cur_full and not prev_full:
                return True
            if not cur_full and prev_full:
                return False
            prev_flagship = (canonical_model_name(prev.get("model_name", "")) == "pepanchor" and prev.get("ablation") == "full_model")
            if is_flagship and not prev_flagship:
                return True
            if not is_flagship and prev_flagship:
                return False
            return float(val_score) >= float(prev.get("best_val_score", -1.0))
        except Exception:
            return True

    with _file_lock(ckpt_dir / ".best_pth.lock"):
        if _should_replace(split_best):
            atomic_torch_save(split_best, ckpt_payload)
        if _should_replace(global_best):
            atomic_torch_save(global_best, ckpt_payload)


def train_shallow_experiment(
    model_name: str,
    data_dir: str = "./data",
    base_dir: Path = Path("."),
    split_name: str = "component_protein",
    fold: int = 0,
    seed: int = 42,
    esm_cache: Optional[str] = None,
    mode: str = "full",
    force_rerun: bool = False,
) -> dict:
    """Train and evaluate shallow and diagnostic baselines (ExtraTrees, L2-LogReg, entity shortcut)."""
    exp_id = f"{model_name}__full_model__{split_name}__f{fold}__s{seed}"
    run_json = base_dir / "results" / "runs" / f"{exp_id}.json"
    if run_json.is_file() and not force_rerun:
        try:
            cached = json.loads(run_json.read_text(encoding="utf-8"))
            if cached.get("status") == "completed" and cached.get("mode") == mode:
                print(f"[RESUME-SKIP] {exp_id} already completed (mode={mode})", flush=True)
                return cached
        except Exception:
            pass

    t0 = time.monotonic()
    proc_dir = resolve_processed_dir(data_dir)
    payload = load_dataset_payload(proc_dir, "umppi_main")
    split_info = get_split_indices(payload, split_name=split_name, fold=fold)
    esm_store = auto_detect_esm_cache(proc_dir, esm_cache)

    external_metrics = None
    preds_bin_dir = base_dir / "results" / "preds_binary"

    def _build_shallow_pred_dict(pay: dict, idxs, probs_arr: np.ndarray) -> dict:
        p_clip = np.clip(np.asarray(probs_arr, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        logits_arr = np.log(p_clip / (1.0 - p_clip))
        pi_arr_local = pay["pair_protein_idx"]
        shas_all = pay["proteins"]["sha256"]
        lens_all = pay["pair_protein_lengths"]
        y_all = pay["labels"]
        return {
            "row_id": [int(i) for i in idxs],
            "label": [float(y_all[i].item()) for i in idxs],
            "logit": logits_arr.tolist(),
            "probability": p_clip.tolist(),
            "calibrated_probability": p_clip.tolist(),
            "p_full_len": [int(lens_all[i].item()) for i in idxs],
            "prot_sha256": [shas_all[int(pi_arr_local[i].item())] for i in idxs],
        }

    if model_name == "entity_frequency_shortcut":
        # Sequence-blind receptor positive-rate predictor (Bernett et al., 2024)
        pi_arr = payload["pair_protein_idx"]
        y_arr = payload["labels"]
        pos_cnt: Dict[int, int] = defaultdict(int)
        tot_cnt: Dict[int, int] = defaultdict(int)
        for idx in split_info["train"]:
            p_id = int(pi_arr[idx].item())
            tot_cnt[p_id] += 1
            if int(y_arr[idx].item()) == 1:
                pos_cnt[p_id] += 1

        def _score_indices(idxs):
            ys, ps = [], []
            for idx in idxs:
                p_id = int(pi_arr[idx].item())
                ys.append(int(y_arr[idx].item()))
                # Smoothed receptor positive-rate predictor (alpha=1.0 yields 0.5 on unseen proteins)
                rate = (pos_cnt[p_id] + 1.0) / (tot_cnt[p_id] + 2.0)
                ps.append(1.0 - rate)
            return compute_binary_metrics(ys, ps), np.asarray(ps, dtype=np.float64)

        val_metrics, _ = _score_indices(split_info["val"])
        test_metrics, test_probs = _score_indices(split_info["test"])
        save_binary_predictions_npz(
            preds_bin_dir / f"{exp_id}_test.npz",
            _build_shallow_pred_dict(payload, split_info["test"], test_probs),
            mode=mode,
            exp_id=exp_id,
        )
    else:
        X_tr, y_tr = extract_shallow_pair_features(payload, split_info["train"], esm_store=esm_store)
        X_va, y_va = extract_shallow_pair_features(payload, split_info["val"], esm_store=esm_store)
        X_te, y_te = extract_shallow_pair_features(payload, split_info["test"], esm_store=esm_store)

        if model_name == "frozen_esm2_extratrees":
            clf = ExtraTreesClassifier(
                n_estimators=50 if mode == "dry-run" else 300,
                random_state=seed,
                n_jobs=-1,
            )
        elif model_name == "frozen_esm2_l2_logreg":
            clf = make_pipeline(
                StandardScaler(),
                LogisticRegression(C=1.0, max_iter=500, random_state=seed),
            )
        else:
            raise ValueError(f"Unsupported shallow model: {model_name}")

        clf.fit(X_tr, y_tr)
        val_probs = clf.predict_proba(X_va)[:, 1]
        test_probs = clf.predict_proba(X_te)[:, 1]
        val_metrics = compute_binary_metrics(y_va, val_probs)
        test_metrics = compute_binary_metrics(y_te, test_probs)
        save_binary_predictions_npz(
            preds_bin_dir / f"{exp_id}_test.npz",
            _build_shallow_pred_dict(payload, split_info["test"], test_probs),
            mode=mode,
            exp_id=exp_id,
        )

        # Evaluate External-772 challenge when available and feature dimensionality matches
        if (proc_dir / "external_challenge.pt").is_file():
            ext_payload = load_dataset_payload(proc_dir, "external_challenge")
            ext_n = int(ext_payload["labels"].shape[0])
            ext_ids = list(range(ext_n))
            ext_ok = True
            if esm_store is not None:
                f_ext, t_ext = esm_store.verify_sequences_with_cap(
                    ext_payload["proteins"]["sequences"],
                    ext_payload["peptides"]["sequences"],
                    cap=None,
                )
                if f_ext < t_ext:
                    print(
                        f"[WARN] Shallow model {model_name}: External-772 ESM-2 cache incomplete ({f_ext}/{t_ext}); "
                        "skipping external_challenge evaluation.",
                        flush=True,
                    )
                    ext_ok = False
            if ext_ok:
                X_ext, y_ext = extract_shallow_pair_features(ext_payload, ext_ids, esm_store=esm_store)
                if X_ext.shape[1] == X_tr.shape[1]:
                    ext_probs = clf.predict_proba(X_ext)[:, 1]
                    external_metrics = compute_binary_metrics(y_ext, ext_probs)
                    save_binary_predictions_npz(
                        preds_bin_dir / f"{exp_id}_external.npz",
                        _build_shallow_pred_dict(ext_payload, ext_ids, ext_probs),
                        mode=mode,
                        exp_id=exp_id,
                    )

    for m in (val_metrics, test_metrics):
        for sk in ("Prot_Full_AP", "Prot_Visible679_AP", "Prot_Visible510_AP", "Pep_Site_AP", "Cov_res", "Cov_site", "Rec_0.5_cov"):
            m.setdefault(sk, None)

    record = {
        "exp_id": exp_id,
        "status": "completed",
        "mode": mode,
        "model": model_name,
        "ablation": "full_model",
        "split": split_name,
        "fold": int(fold),
        "seed": int(seed),
        "use_esm_cache": esm_store is not None,
        "best_epoch": 1,
        "epochs_completed": 1,
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "external_metrics": external_metrics,
        "faithfulness": None,
        "checkpoint": None,
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "completed_at": now_iso(),
    }
    atomic_write_json(run_json, record)
    print(
        f"[DONE] {exp_id} | Val AUROC={val_metrics.get('AUROC')} | Test AUROC={test_metrics.get('AUROC')} "
        f"| elapsed={record['elapsed_sec']}s",
        flush=True,
    )
    return record


def train_experiment(
    model_name: str = "pepanchor",
    ablation: str = "full_model",
    data_dir: str = "./data",
    base_dir: Path = Path("."),
    split_name: str = "component_protein",
    fold: int = 0,
    seed: int = 42,
    mode: str = "full",
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    accumulation_steps: Optional[int] = None,
    learning_rate: Optional[float] = None,
    weight_decay: Optional[float] = None,
    warmup_epochs: Optional[int] = None,
    patience: Optional[int] = None,
    esm_cache: Optional[str] = None,
    device_str: str = "auto",
    amp: bool = True,
    force_rerun: bool = False,
    overrides: Optional[dict] = None,
    task_index: int = 1,
    total_tasks: int = 1,
    completed_tasks: int = 0,
    shard_index: Optional[int] = None,
    num_shards: int = 1,
) -> dict:
    """Train, validate, calibrate, and independently evaluate a single experiment configuration."""
    model_name = canonical_model_name(model_name)
    if model_name in SHALLOW_MODEL_NAMES:
        return train_shallow_experiment(
            model_name=model_name,
            data_dir=data_dir,
            base_dir=base_dir,
            split_name=split_name,
            fold=fold,
            seed=seed,
            esm_cache=esm_cache,
            mode=mode,
            force_rerun=force_rerun,
        )

    exp_id = f"{model_name}__{ablation}__{split_name}__f{fold}__s{seed}"
    run_json = base_dir / "results" / "runs" / f"{exp_id}.json"
    ckpt_dir = base_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    cfg = default_training_config(mode=mode)
    abl_cfg = resolve_ablation_config(ablation=ablation, overrides=overrides)
    cfg.update(abl_cfg)
    if epochs is not None:
        cfg["epochs"] = int(epochs)
    if batch_size is not None:
        cfg["batch_size"] = int(batch_size)
    if accumulation_steps is not None:
        cfg["accumulation_steps"] = int(accumulation_steps)
    if learning_rate is not None:
        cfg["learning_rate"] = float(learning_rate)
    if weight_decay is not None:
        cfg["weight_decay"] = float(weight_decay)
    if warmup_epochs is not None:
        cfg["warmup_epochs"] = int(warmup_epochs)
    if patience is not None:
        cfg["patience"] = int(patience)

    # Skip completed runs of the same mode (do not reuse dry-run outputs in full mode)
    expected_epochs = int(cfg["epochs"])
    expected_patience = int(cfg["patience"])
    if run_json.is_file() and not force_rerun:
        try:
            cached = json.loads(run_json.read_text(encoding="utf-8"))
            same_mode = (cached.get("mode") == mode)
            epochs_ok = (
                mode == "dry-run"
                or int(cached.get("epochs_completed", 0)) >= expected_epochs
                or expected_patience > 0
            )
            if cached.get("status") == "completed" and same_mode and epochs_ok:
                print(
                    f"[RESUME-SKIP] {exp_id} already completed "
                    f"(mode={mode}, epochs={cached.get('epochs_completed')}, best_epoch={cached.get('best_epoch')})",
                    flush=True,
                )
                return cached
        except Exception:
            pass

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_str == "auto" else device_str
    )

    # Determine model-specific max_protein_len prior to building dataloaders
    seed_everything(seed)
    probe_model, resolved_model_cfg = build_model(
        model_name=model_name,
        ablation=ablation,
        input_dim=1280,
        hidden_dim=int(cfg["hidden_dim"]),
        heads=int(cfg["heads"]),
        dropout=float(cfg["dropout"]),
        use_esm_cache=True,
        token_embed_dim=int(cfg["token_embed_dim"]),
        seed=seed,
        overrides=cfg,
    )
    max_prot_len = resolved_model_cfg.get("max_protein_len")
    full_prot = bool(resolved_model_cfg.get("full_protein", True))
    aux_weight = float(resolved_model_cfg.get("auxiliary_weight", 0.0))
    probe_caps = getattr(probe_model, "task_capabilities", {"binary": True, "protein_site": True, "peptide_site": True})
    include_ext = bool(resolved_model_cfg.get("binary_weight", 0.0) > 0.0)
    site_only_train = not bool(probe_caps.get("binary", True))
    req_p_sites = bool(probe_caps.get("protein_site", False))
    req_q_sites = bool(probe_caps.get("peptide_site", False))
    del probe_model

    dl = get_dataloaders(
        data_dir=data_dir,
        split_name=split_name,
        fold=fold,
        batch_size=int(cfg["batch_size"]),
        full_protein=full_prot,
        max_protein_len=max_prot_len,
        esm_cache=esm_cache,
        seed=seed,
        site_pos_gamma=float(cfg["site_pos_gamma"]),
        auxiliary_weight=aux_weight,
        auxiliary_labels=str(cfg.get("auxiliary_labels", "real")),
        include_external=include_ext,
        site_only_train=site_only_train,
        require_protein_sites=req_p_sites,
        require_peptide_sites=req_q_sites,
    )

    seed_everything(seed)
    model, resolved_cfg = build_model(
        model_name=model_name,
        ablation=ablation,
        input_dim=int(dl["input_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
        heads=int(cfg["heads"]),
        dropout=float(cfg["dropout"]),
        use_esm_cache=bool(dl["use_esm_cache"]),
        token_embed_dim=int(cfg["token_embed_dim"]),
        seed=seed,
        overrides=cfg,
    )
    model = model.to(device)
    trainable_params, total_params = count_parameters(model)

    train_loader = dl["train_loader"]
    val_loader = dl["val_loader"]
    test_loader = dl["test_loader"]
    aux_train_loader = dl["aux_train_loader"]
    aux_val_loader = dl["aux_val_loader"]
    aux_meta = dl["aux_meta"]
    p_pos_weight = float(dl["protein_pos_weight"])
    q_pos_weight = float(dl["peptide_pos_weight"])

    acc_steps = max(1, int(cfg["accumulation_steps"]))
    total_epochs = int(cfg["epochs"])
    updates_per_epoch = max(1, math.ceil(len(train_loader) / acc_steps))
    total_updates = updates_per_epoch * total_epochs
    warmup_updates = min(int(cfg["warmup_epochs"]) * updates_per_epoch, max(0, total_updates - 1))

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["learning_rate"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    def lr_lambda(step: int) -> float:
        if warmup_updates > 0 and step < warmup_updates:
            return float(max(1, step)) / float(warmup_updates)
        progress = min(1.0, float(step - warmup_updates) / float(max(1, total_updates - warmup_updates)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    # Disable AMP when auxiliary autograd.grad cosine merging is active to keep exact fp32 cosines
    use_amp = bool(amp and device.type == "cuda" and aux_weight == 0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    loaders_for_rng = {"train": train_loader}
    if aux_train_loader is not None:
        loaders_for_rng["aux"] = aux_train_loader

    resume_ckpt = ckpt_dir / f"last_resume_{exp_id}.pt"
    best_exp_ckpt = ckpt_dir / f"best_{exp_id}.pth"

    start_epoch = 1
    history = []
    best_score = -1.0
    best_epoch = 0
    best_val_metrics = None
    best_state_dict = None
    stale_epochs = 0
    stopping_best = -1.0

    # Resume from saved epoch checkpoint if matching mode exists
    if resume_ckpt.is_file() and not force_rerun:
        try:
            saved = torch.load(resume_ckpt, map_location="cpu", weights_only=False)
            if (
                saved.get("exp_id") == exp_id
                and saved.get("mode") == mode
                and int(saved.get("total_epochs", 0)) == total_epochs
            ):
                model.load_state_dict(saved["model_state_dict"])
                optimizer.load_state_dict(saved["optimizer_state_dict"])
                scheduler.load_state_dict(saved["scheduler_state_dict"])
                if use_amp and saved.get("scaler_state_dict"):
                    scaler.load_state_dict(saved["scaler_state_dict"])
                history = saved.get("history", [])
                best_score = float(saved.get("best_score", -1.0))
                best_epoch = int(saved.get("best_epoch", 0))
                best_val_metrics = saved.get("best_val_metrics")
                best_state_dict = saved.get("best_state_dict")
                stale_epochs = int(saved.get("stale_epochs", 0))
                stopping_best = float(saved.get("stopping_best", -1.0))
                start_epoch = int(saved["epoch"]) + 1
                if saved.get("rng_state"):
                    restore_rng_state(saved["rng_state"], loaders_for_rng)
                print(f"[EPOCH-RESUME] {exp_id} resuming from epoch {start_epoch}/{total_epochs}", flush=True)
        except Exception as exc:
            print(f"[WARN] Could not resume {resume_ckpt.name} ({exc}); restarting from epoch 1.", flush=True)

    task_caps = getattr(model, "task_capabilities", {"binary": True, "protein_site": True, "peptide_site": True})
    bin_w = float(resolved_cfg.get("binary_weight", 1.0))
    prot_w = float(resolved_cfg.get("protein_site_weight", 0.1))
    pep_w = float(resolved_cfg.get("peptide_site_weight", 0.1))
    cl_w = float(resolved_cfg.get("contrastive_weight", 0.0))
    aux_mode = str(cfg.get("auxiliary_mode", "aligned"))

    print(
        f"[START] {exp_id} | mode={mode} | epochs={total_epochs} | batches/epoch={len(train_loader)} "
        f"| esm_cache={dl['use_esm_cache']} | params={trainable_params:,}/{total_params:,} "
        f"| pos_w=(p:{p_pos_weight:.2f}, q:{q_pos_weight:.2f}) | device={device}",
        flush=True,
    )

    for epoch in range(start_epoch, total_epochs + 1):
        ep_t0 = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        sums = {"BCE": 0.0, "ProteinSiteLoss": 0.0, "PeptideSiteLoss": 0.0, "ContrastiveLoss": 0.0}
        seen = 0
        aux_stats = []
        aux_iter = iter(aux_train_loader) if (aux_weight > 0.0 and aux_train_loader is not None) else None

        # Iterate over all training mini-batches
        num_batches = len(train_loader)
        ds_len = len(train_loader.dataset)
        for step, batch in enumerate(train_loader, 1):
            window_first = ((step - 1) // acc_steps) * acc_steps
            window_samples = min(int(cfg["batch_size"]) * acc_steps, max(1, ds_len - window_first * int(cfg["batch_size"])))
            inputs = model_inputs(batch, device)

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(**inputs)
                loss, parts = classification_objective(
                    out,
                    batch,
                    protein_weight=prot_w,
                    peptide_weight=pep_w,
                    protein_positive_weight=p_pos_weight,
                    peptide_positive_weight=q_pos_weight,
                    binary_weight=bin_w,
                    contrastive_weight=cl_w,
                )

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at {exp_id} epoch {epoch} step {step}")

            n = int(batch["label"].shape[0])
            scaled_loss = loss * (float(n) / float(window_samples))
            if use_amp:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            for k, v in parts.items():
                sums[k] += v * n
            seen += n

            if step % acc_steps == 0 or step == num_batches:
                if aux_iter is not None and hasattr(model, "affinity_head"):
                    try:
                        aux_batch = next(aux_iter)
                    except StopIteration:
                        aux_iter = iter(aux_train_loader)
                        aux_batch = next(aux_iter)
                    aux_out = model(**model_inputs(aux_batch, device))
                    aux_loss = F.smooth_l1_loss(
                        aux_out["affinity"].float(), aux_batch["delta_g"].to(device).float()
                    )
                    if not torch.isfinite(aux_loss):
                        raise FloatingPointError(f"Non-finite auxiliary loss at {exp_id} epoch {epoch}")
                    aux_stats.append(merge_auxiliary_gradients(aux_loss, model, weight=aux_weight, mode=aux_mode))

                if use_amp:
                    scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], float(cfg["max_grad_norm"])
                )
                if not torch.isfinite(grad_norm):
                    optimizer.zero_grad(set_to_none=True)
                    if use_amp:
                        scaler.update()
                    continue

                if use_amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

        # Evaluate full validation split
        val_metrics, _ = evaluate_model(model, val_loader, device=device, amp=use_amp)
        val_score, sel_metric = _select_validation_score(val_metrics, task_caps)

        aux_val_metrics = None
        if aux_weight > 0.0 and aux_val_loader is not None and aux_meta is not None:
            aux_val_metrics, _ = evaluate_model(
                model, aux_val_loader, device=device, amp=False, affinity_meta=aux_meta
            )

        ep_rec = {
            "epoch": epoch,
            "train_loss": {k: v / max(1, seen) for k, v in sums.items()},
            "val_score": val_score,
            "selection_metric": sel_metric,
            "val_AUROC": val_metrics.get("AUROC"),
            "val_AUPRC": val_metrics.get("AUPRC"),
            "val_Prot_Full_AP": val_metrics.get("Prot_Full_AP"),
            "val_Pep_Site_AP": val_metrics.get("Pep_Site_AP"),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "aux_gate_mean": float(np.mean([s["AuxGate"] for s in aux_stats])) if aux_stats else None,
            "aux_val": aux_val_metrics,
            "epoch_sec": round(time.monotonic() - ep_t0, 2),
        }
        history.append(ep_rec)

        if val_score > best_score or best_state_dict is None:
            best_score = val_score
            best_epoch = epoch
            best_val_metrics = val_metrics
            best_state_dict = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if val_score > stopping_best + float(cfg["min_delta"]):
            stopping_best = val_score
            stale_epochs = 0
        else:
            stale_epochs += 1

        # Save epoch-level resume checkpoint & best checkpoint atomically
        resume_payload = {
            "exp_id": exp_id,
            "mode": mode,
            "epoch": epoch,
            "total_epochs": total_epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if use_amp else None,
            "rng_state": capture_rng_state(loaders_for_rng),
            "history": history,
            "best_score": best_score,
            "best_epoch": best_epoch,
            "best_val_metrics": best_val_metrics,
            "best_state_dict": best_state_dict,
            "stale_epochs": stale_epochs,
            "stopping_best": stopping_best,
        }
        atomic_torch_save(resume_ckpt, resume_payload)

        best_ckpt_payload = {
            "exp_id": exp_id,
            "model_name": model_name,
            "ablation": ablation,
            "split": split_name,
            "fold": int(fold),
            "seed": int(seed),
            "mode": mode,
            "best_epoch": best_epoch,
            "best_val_score": float(best_score),
            "selection_metric": sel_metric,
            "use_esm_cache": bool(dl["use_esm_cache"]),
            "input_dim": int(dl["input_dim"]),
            "config": resolved_cfg,
            "model_state_dict": best_state_dict,
            "saved_at": now_iso(),
        }
        atomic_torch_save(best_exp_ckpt, best_ckpt_payload)
        _maybe_update_global_best_pth(ckpt_dir, best_ckpt_payload, model_name, ablation, split_name, best_score)

        update_progress_status(
            base_dir=base_dir,
            exp_id=exp_id,
            epoch=epoch,
            total_epochs=total_epochs,
            best_val_metric=best_score,
            metric_name=sel_metric,
            device_str=str(device),
            task_index=task_index,
            total_tasks=total_tasks,
            completed_tasks=completed_tasks,
            started_at=t0,
            state="running",
            shard_index=shard_index,
            num_shards=num_shards,
        )

        if epoch == 1 or epoch % 10 == 0 or epoch == total_epochs:
            print(
                f"  [{exp_id}] ep={epoch}/{total_epochs} | {sel_metric}={val_score:.4f} "
                f"(best={best_score:.4f}@{best_epoch}) | lr={ep_rec['lr']:.2e} | {ep_rec['epoch_sec']}s",
                flush=True,
            )

        if int(cfg["patience"]) > 0 and stale_epochs >= int(cfg["patience"]):
            print(f"  [EARLY-STOP] {exp_id} at epoch {epoch} (patience={cfg['patience']})", flush=True)
            break

    # Best-checkpoint calibration and holdout evaluation
    model.load_state_dict(best_state_dict)
    model.to(device).eval()

    # Fit post-hoc temperature scaling on calibration/validation split only
    cal_loader = dl["cal_fit_loader"] if dl["cal_fit_loader"] is not None else val_loader
    cal_metrics_raw, cal_preds = evaluate_model(model, cal_loader, device=device, amp=use_amp)
    temperature = 1.0
    if task_caps.get("binary", True) and cal_preds["logit"]:
        temperature = fit_temperature_scaling(cal_preds["logit"], cal_preds["label"])

    # Update saved best checkpoints with fitted temperature
    sel_metric_final = _select_validation_score(best_val_metrics or {}, task_caps)[1]
    best_ckpt_payload = {
        "exp_id": exp_id,
        "model_name": model_name,
        "ablation": ablation,
        "split": split_name,
        "fold": int(fold),
        "seed": int(seed),
        "mode": mode,
        "best_epoch": best_epoch,
        "best_val_score": float(best_score),
        "selection_metric": sel_metric_final,
        "use_esm_cache": bool(dl["use_esm_cache"]),
        "input_dim": int(dl["input_dim"]),
        "config": resolved_cfg,
        "model_state_dict": best_state_dict,
        "temperature": float(temperature),
        "saved_at": now_iso(),
    }
    atomic_torch_save(best_exp_ckpt, best_ckpt_payload)
    _maybe_update_global_best_pth(ckpt_dir, best_ckpt_payload, model_name, ablation, split_name, best_score)

    boot_reps = 0 if mode == "dry-run" else 2000
    test_metrics, test_preds = evaluate_model(
        model,
        test_loader,
        device=device,
        amp=use_amp,
        temperature=temperature,
        protein_clusters=dl["split_info"].get("protein_clusters"),
        bootstrap_replicates=boot_reps,
    )

    preds_bin_dir = base_dir / "results" / "preds_binary"
    preds_site_dir = base_dir / "results" / "preds_sites"
    if task_caps.get("binary", True):
        # Save validation OOF predictions for holdout-blind OOF Platt scaling in aggregate_results()
        if cal_preds.get("row_id"):
            save_binary_predictions_npz(preds_bin_dir / f"{exp_id}_val.npz", cal_preds, mode=mode, exp_id=exp_id)
        save_binary_predictions_npz(preds_bin_dir / f"{exp_id}_test.npz", test_preds, mode=mode, exp_id=exp_id)
    if task_caps.get("protein_site", False) or task_caps.get("peptide_site", False):
        save_site_predictions_npz(preds_site_dir / f"{exp_id}_test.npz", test_preds, mode=mode, exp_id=exp_id)

    external_metrics = None
    if dl["external_loader"] is not None:
        external_metrics, ext_preds = evaluate_model(
            model,
            dl["external_loader"],
            device=device,
            amp=use_amp,
            temperature=temperature,
        )
        if task_caps.get("binary", True):
            save_binary_predictions_npz(preds_bin_dir / f"{exp_id}_external.npz", ext_preds, mode=mode, exp_id=exp_id)

    faithfulness = None
    if model_name == "pepanchor" and ablation == "full_model":
        faithfulness = compute_perturbation_faithfulness(
            model,
            val_loader.dataset,
            device=device,
            max_examples=4 if mode == "dry-run" else 40,
            fraction=0.10,
            random_repeats=3 if mode == "dry-run" else 10,
            seed=seed,
        )

    record = {
        "exp_id": exp_id,
        "status": "completed",
        "mode": mode,
        "model": model_name,
        "ablation": ablation,
        "split": split_name,
        "fold": int(fold),
        "seed": int(seed),
        "use_esm_cache": bool(dl["use_esm_cache"]),
        "input_dim": int(dl["input_dim"]),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "protein_pos_weight": p_pos_weight,
        "peptide_pos_weight": q_pos_weight,
        "temperature": float(temperature),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_val_score": float(best_score),
        "selection_metric": _select_validation_score(best_val_metrics, task_caps)[1],
        "val_metrics": best_val_metrics,
        "test_metrics": test_metrics,
        "external_metrics": external_metrics,
        "faithfulness": faithfulness,
        "checkpoint": f"checkpoints/{best_exp_ckpt.name}",
        "config": resolved_cfg,
        "history_tail": history[-5:],
        "elapsed_sec": round(time.monotonic() - t0, 2),
        "completed_at": now_iso(),
    }
    atomic_write_json(run_json, record)

    # Remove temporary epoch-resume file after run finishes
    if resume_ckpt.is_file():
        try:
            resume_ckpt.unlink()
        except OSError:
            pass

    print(
        f"[DONE] {exp_id} | best_ep={best_epoch} | Test AUROC={test_metrics.get('AUROC')} "
        f"| Test AUPRC={test_metrics.get('AUPRC')} | ProtFullAP={test_metrics.get('Prot_Full_AP')} "
        f"| Cov_res={test_metrics.get('Cov_res')} | {record['elapsed_sec']}s",
        flush=True,
    )
    return record


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PepAnchor Standalone Single-Run Trainer.")
    parser.add_argument("--mode", choices=["full", "dry-run"], default="full")
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--base-dir", type=str, default=".")
    parser.add_argument("--esm-cache", type=str, default=None)
    parser.add_argument("--model", type=str, default="pepanchor")
    parser.add_argument("--ablation", type=str, default="full_model")
    parser.add_argument("--split", type=str, default="component_protein")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--accumulation-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--window-readout", choices=["mil", "mean"], default=None)
    parser.add_argument("--site-head", choices=["linear", "pointwise_k1", "local_cnn_k5", "residual_k1", "residual_k5"], default=None)
    parser.add_argument("--site-pos-gamma", type=float, default=None)
    parser.add_argument("--matching-residual", choices=["none", "ordinary", "uot"], default=None)
    parser.add_argument("--auxiliary-weight", type=float, default=0.0)
    parser.add_argument("--auxiliary-mode", choices=["aligned", "fixed", "projected"], default="aligned")
    parser.add_argument("--auxiliary-labels", choices=["real", "shuffled"], default="real")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--force-rerun", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    overrides = {}
    if args.window_readout is not None:
        overrides["window_readout"] = args.window_readout
    if args.site_head is not None:
        overrides["site_head"] = args.site_head
    if args.site_pos_gamma is not None:
        overrides["site_pos_gamma"] = args.site_pos_gamma
    if args.matching_residual is not None:
        overrides["matching_residual"] = args.matching_residual
    if args.auxiliary_weight > 0.0:
        overrides["auxiliary_weight"] = args.auxiliary_weight
        overrides["auxiliary_mode"] = args.auxiliary_mode
        overrides["auxiliary_labels"] = args.auxiliary_labels

    train_experiment(
        model_name=args.model,
        ablation=args.ablation,
        data_dir=args.data_dir,
        base_dir=Path(args.base_dir),
        split_name=args.split,
        fold=args.fold,
        seed=args.seed,
        mode=args.mode,
        epochs=args.epochs,
        batch_size=args.batch_size,
        accumulation_steps=args.accumulation_steps,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        patience=args.patience,
        esm_cache=args.esm_cache,
        device_str=args.device,
        amp=(not args.no_amp),
        force_rerun=args.force_rerun,
        overrides=overrides,
    )


if __name__ == "__main__":
    main()
