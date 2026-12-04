#!/usr/bin/env python3
"""Evaluation metrics, dual-scope site coverage, calibration, and result packaging.

Computes binary discrimination (AUROC, AUPRC, ACC, BalancedAccuracy, F1, MCC, BCE),
calibration (Brier score, 15-bin ECE15, temperature and OOF Platt scaling),
non-imputing dual-scope binding-site metrics (Prot_Full_AP, Prot_Macro_AP,
Prot_Visible679_AP, Prot_Visible510_AP, Pep_Site_AP, Cov_res, Cov_site, Rec_0.5_cov),
representation perturbation drops, cluster-bootstrap CIs, and result bundling.
"""

import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import tarfile
import threading
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)

from dataset import get_dataloaders, load_dataset_payload, resolve_processed_dir
from model import SOTA_PAPER_PROVENANCE, build_model, model_inputs


def now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).astimezone().isoformat()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _sanitize_json_obj(obj):
    """Recursively replace NaN/Inf floats with None for valid JSON output."""
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json_obj(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json_obj(v) for v in obj]
    return obj


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_json_obj(payload)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(clean, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(np.asarray(x, dtype=np.float64), -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _logit_np(p: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


# Classification, calibration, and bootstrap metrics

def compute_ece15(labels: Sequence[float], probabilities: Sequence[float], n_bins: int = 15) -> float:
    """Compute 15-bin top-label Expected Calibration Error (ECE15)."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        return 0.0
    conf = np.where(p >= 0.5, p, 1.0 - p)
    pred = (p >= 0.5).astype(np.int64)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(correct[in_bin].mean()) - float(conf[in_bin].mean()))
    return float(ece)


def compute_binary_metrics(labels: Sequence[float], probabilities: Sequence[float]) -> dict:
    """Compute binary classification and calibration metrics at threshold 0.5."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p) or len(y) == 0:
        raise ValueError("Invalid binary prediction arrays")
    if not np.isfinite(p).all():
        raise ValueError("Non-finite predicted probabilities encountered")
    p = np.clip(p, 0.0, 1.0)
    preds = (p >= 0.5).astype(np.int64)
    both = len(np.unique(y)) == 2
    auroc = float(roc_auc_score(y, p)) if both else None
    auprc = float(average_precision_score(y, p)) if both else None
    acc = float(accuracy_score(y, preds))
    bal_acc = float(balanced_accuracy_score(y, preds)) if both else acc
    f1 = float(f1_score(y, preds, zero_division=0))
    mcc = float(matthews_corrcoef(y, preds)) if both else 0.0
    bce = float(log_loss(y, np.clip(p, 1e-7, 1.0 - 1e-7), labels=[0, 1]))
    brier = float(np.mean((p - y.astype(np.float64)) ** 2))
    ece15 = compute_ece15(y, p, n_bins=15)
    return {
        "AUROC": auroc,
        "AUPRC": auprc,
        "AP": auprc,
        "ACC": acc,
        "BalancedAccuracy": bal_acc,
        "F1": f1,
        "MCC": mcc,
        "BCE": bce,
        "Brier": brier,
        "ECE15": ece15,
        "N": int(len(y)),
        "Positives": int(y.sum()),
    }


def compute_affinity_metrics(labels: Sequence[float], predictions: Sequence[float]) -> dict:
    a = np.asarray(labels, dtype=np.float64)
    b = np.asarray(predictions, dtype=np.float64)
    if len(a) == 0:
        return {"RMSE": None, "MAE": None, "Pearson": None}
    rmse = float(np.sqrt(np.mean((a - b) ** 2)))
    mae = float(np.mean(np.abs(a - b)))
    pearson = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.ptp(a) > 0 and np.ptp(b) > 0 else None
    return {"RMSE": rmse, "MAE": mae, "Pearson": pearson}


def fit_temperature_scaling(
    logits: Sequence[float],
    labels: Sequence[float],
    bounds: Tuple[float, float] = (0.05, 20.0),
) -> float:
    """Cluster-disjoint single-scalar temperature scaling minimizing NLL on calibration split."""
    z = np.asarray(logits, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(z) < 2 or len(np.unique(y)) < 2:
        return 1.0

    def nll(temp: float) -> float:
        p = np.clip(_sigmoid_np(z / temp), 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    # Coarse log-grid search followed by golden-section refinement
    grid = np.geomspace(bounds[0], bounds[1], 121)
    losses = [nll(float(t)) for t in grid]
    best_idx = int(np.argmin(losses))
    lo = float(grid[max(0, best_idx - 1)])
    hi = float(grid[min(len(grid) - 1, best_idx + 1)])
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(40):
        c = hi - phi * (hi - lo)
        d = lo + phi * (hi - lo)
        if nll(c) < nll(d):
            hi = d
        else:
            lo = c
    return float(0.5 * (lo + hi))


def fit_platt_scaling(
    logits: Sequence[float],
    labels: Sequence[float],
    a_bounds: Tuple[float, float] = (0.01, 1.0),
    b_bounds: Tuple[float, float] = (-5.0, 5.0),
) -> Tuple[float, float]:
    """Bounded OOF Platt scaling (a in [0.01, 1.0], b in [-5.0, 5.0]) via torch LBFGS."""
    z = torch.tensor(np.asarray(logits, dtype=np.float64), dtype=torch.float64)
    y = torch.tensor(np.asarray(labels, dtype=np.float64), dtype=torch.float64)
    if len(z) < 2 or len(torch.unique(y)) < 2:
        return 1.0, 0.0

    raw_a = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    raw_b = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([raw_a, raw_b], lr=0.5, max_iter=60)

    def _params():
        a = a_bounds[0] + (a_bounds[1] - a_bounds[0]) * torch.sigmoid(raw_a)
        b = b_bounds[0] + (b_bounds[1] - b_bounds[0]) * torch.sigmoid(raw_b)
        return a, b

    def closure():
        opt.zero_grad()
        a, b = _params()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(a * z + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        a_opt, b_opt = _params()
    return float(a_opt.item()), float(b_opt.item())


def cluster_bootstrap_ci(
    labels: Sequence[float],
    probabilities: Sequence[float],
    groups: Sequence[str],
    metric: str = "AUROC",
    seed: int = 42,
    replicates: int = 2000,
) -> dict:
    """Cluster-level bootstrap 95% confidence interval (receptor family or entity cluster)."""
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probabilities, dtype=np.float64)
    g = np.asarray(groups)
    unique = np.unique(g)
    if len(unique) < 2 or len(np.unique(y)) < 2:
        return {"ci95": None, "valid_replicates": 0, "group_count": int(len(unique))}
    by_group = [np.flatnonzero(g == u) for u in unique]
    rng = np.random.default_rng(seed)
    vals = []
    fn = roc_auc_score if metric == "AUROC" else average_precision_score
    for _ in range(replicates):
        chosen = rng.integers(0, len(by_group), size=len(by_group))
        idx = np.concatenate([by_group[c] for c in chosen])
        if len(np.unique(y[idx])) == 2:
            vals.append(float(fn(y[idx], p[idx])))
    if not vals:
        return {"ci95": None, "valid_replicates": 0, "group_count": int(len(unique))}
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return {
        "ci95": [float(lo), float(hi)],
        "valid_replicates": len(vals),
        "group_count": int(len(unique)),
    }


def paired_cluster_bootstrap_test(
    labels: Sequence[float],
    probs_ref: Sequence[float],
    probs_cand: Sequence[float],
    groups: Sequence[str],
    metric: str = "AUROC",
    seed: int = 42,
    replicates: int = 2000,
) -> dict:
    """Paired cluster-bootstrap difference, 95% CI, and two-sided bootstrap p-value."""
    y = np.asarray(labels, dtype=np.int64)
    pr = np.asarray(probs_ref, dtype=np.float64)
    pc = np.asarray(probs_cand, dtype=np.float64)
    g = np.asarray(groups)
    unique = np.unique(g)
    if len(unique) < 2 or len(np.unique(y)) < 2:
        return {"diff": None, "ci95": None, "p_value": None, "valid_replicates": 0}
    fn = roc_auc_score if metric == "AUROC" else average_precision_score
    obs_diff = float(fn(y, pc) - fn(y, pr))
    by_group = [np.flatnonzero(g == u) for u in unique]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(replicates):
        chosen = rng.integers(0, len(by_group), size=len(by_group))
        idx = np.concatenate([by_group[c] for c in chosen])
        if len(np.unique(y[idx])) == 2:
            diffs.append(float(fn(y[idx], pc[idx]) - fn(y[idx], pr[idx])))
    if not diffs:
        return {"diff": obs_diff, "ci95": None, "p_value": None, "valid_replicates": 0}
    arr = np.asarray(diffs, dtype=np.float64)
    lo, hi = np.quantile(arr, [0.025, 0.975])
    # Two-sided bootstrap p-value testing H0: diff == 0
    p_pos = float(np.mean(arr >= 0.0))
    p_neg = float(np.mean(arr <= 0.0))
    p_val = float(min(1.0, 2.0 * min(p_pos, p_neg)))
    return {
        "diff": obs_diff,
        "ci95": [float(lo), float(hi)],
        "p_value": p_val,
        "valid_replicates": len(diffs),
        "group_count": int(len(unique)),
    }


# Model inference and dual-scope site evaluation

@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    amp: bool = False,
    temperature: float = 1.0,
    platt_params: Optional[Tuple[float, float]] = None,
    protein_clusters: Optional[Dict[str, str]] = None,
    bootstrap_replicates: int = 0,
    affinity_meta: Optional[dict] = None,
) -> Tuple[dict, dict]:
    """Evaluate a model across all loader batches with dual-scope site metrics."""
    model.eval()
    caps = getattr(model, "task_capabilities", {"binary": True, "protein_site": True, "peptide_site": True})

    row_ids: List[int] = []
    labels: List[float] = []
    logits_list: List[float] = []
    full_lens: List[int] = []
    prot_shas: List[str] = []
    aff_labels: List[float] = []
    aff_preds: List[float] = []

    # Dual-scope site accumulators (no zero-imputation for truncated tails)
    prot_site_row_ids: List[int] = []
    prot_site_full_lens: List[int] = []
    prot_site_total_true: List[int] = []
    prot_pred_y: List[np.ndarray] = []
    prot_pred_p: List[np.ndarray] = []
    prot_vis679_y: List[np.ndarray] = []
    prot_vis679_p: List[np.ndarray] = []
    prot_vis510_y: List[np.ndarray] = []
    prot_vis510_p: List[np.ndarray] = []
    prot_macro_aps: List[float] = []

    pep_site_row_ids: List[int] = []
    pep_site_y: List[np.ndarray] = []
    pep_site_p: List[np.ndarray] = []

    total_full_res = 0
    covered_res = 0
    total_true_sites = 0
    covered_true_sites = 0
    tp_at_05 = 0

    amp_enabled = bool(amp and device.type == "cuda")
    for batch in loader:
        inputs = model_inputs(batch, device)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            out = model(**inputs)

        bsz = int(batch["row_id"].shape[0])
        batch_row_ids = batch["row_id"].tolist()
        row_ids.extend(batch_row_ids)
        full_lens.extend(batch["p_full_len"])
        prot_shas.extend(batch["prot_sha256"])

        if affinity_meta is not None:
            aff_labels.extend(batch["delta_g"].tolist())
            aff_pred = out["affinity"].float().cpu() * affinity_meta["scale"] + affinity_meta["mean"]
            aff_preds.extend(aff_pred.tolist())
            continue

        labels.extend(batch["label"].tolist())
        logits_list.extend(out["logits"].float().cpu().tolist())

        # Receptor dual-scope site accumulation
        if caps.get("protein_site", False):
            p_site_probs = out["protein_sites"].float().sigmoid().cpu().numpy()
            p_lens = batch["p_mask"].sum(dim=-1).tolist()
            for i in range(bsz):
                true_sites = batch["p_true_sites"][i]
                if true_sites is None:
                    continue
                fl = int(batch["p_full_len"][i])
                pl = int(p_lens[i])
                probs_i = p_site_probs[i, :pl]
                y_i = np.zeros(pl, dtype=np.int64)
                in_scope = [pos for pos in true_sites if pos < pl]
                if in_scope:
                    y_i[in_scope] = 1

                total_full_res += fl
                covered_res += pl
                total_true_sites += len(true_sites)
                covered_true_sites += len(in_scope)
                tp_at_05 += sum(1 for pos in in_scope if probs_i[pos] >= 0.5)

                prot_site_row_ids.append(int(batch_row_ids[i]))
                prot_site_full_lens.append(fl)
                prot_site_total_true.append(len(true_sites))
                prot_pred_y.append(y_i)
                prot_pred_p.append(probs_i)
                if len(in_scope) > 0 and len(in_scope) < pl:
                    prot_macro_aps.append(float(average_precision_score(y_i, probs_i)))

                v679 = min(pl, 679)
                prot_vis679_y.append(y_i[:v679])
                prot_vis679_p.append(probs_i[:v679])

                v510 = min(pl, 510)
                prot_vis510_y.append(y_i[:v510])
                prot_vis510_p.append(probs_i[:v510])

        # Peptide site accumulation
        if caps.get("peptide_site", False):
            q_site_probs = out["peptide_sites"].float().sigmoid().cpu().numpy()
            q_lens = batch["q_mask"].sum(dim=-1).tolist()
            for i in range(bsz):
                true_q = batch["q_true_sites"][i]
                if true_q is None:
                    continue
                ql = int(q_lens[i])
                probs_q = q_site_probs[i, :ql]
                y_q = np.zeros(ql, dtype=np.int64)
                in_q = [pos for pos in true_q if pos < ql]
                if in_q:
                    y_q[in_q] = 1
                pep_site_row_ids.append(int(batch_row_ids[i]))
                pep_site_y.append(y_q)
                pep_site_p.append(probs_q)

    if affinity_meta is not None:
        return compute_affinity_metrics(aff_labels, aff_preds), {
            "row_id": row_ids,
            "delta_g": aff_labels,
            "prediction": aff_preds,
        }

    logits_np = np.asarray(logits_list, dtype=np.float64)
    raw_probs = _sigmoid_np(logits_np)
    if platt_params is not None:
        a, b = platt_params
        cal_probs = _sigmoid_np(a * logits_np + b)
    elif temperature != 1.0:
        cal_probs = _sigmoid_np(logits_np / temperature)
    else:
        cal_probs = raw_probs

    metrics = {}
    if caps.get("binary", True) and len(labels) > 0:
        bin_raw = compute_binary_metrics(labels, raw_probs)
        metrics.update(bin_raw)
        if platt_params is not None or temperature != 1.0:
            bin_cal = compute_binary_metrics(labels, cal_probs)
            metrics["Brier_calibrated"] = bin_cal["Brier"]
            metrics["ECE15_calibrated"] = bin_cal["ECE15"]
            metrics["Calibration_Temperature"] = float(temperature)
            if platt_params is not None:
                metrics["Calibration_Platt"] = [float(platt_params[0]), float(platt_params[1])]

        # Length-stratified binary metrics (boundaries 510 and 679 aa)
        lens_arr = np.asarray(full_lens, dtype=np.int64)
        y_arr = np.asarray(labels, dtype=np.int64)
        strat = {}
        for bnd in (510, 679):
            for tag, mask_arr in ((f"le_{bnd}", lens_arr <= bnd), (f"gt_{bnd}", lens_arr > bnd)):
                cnt = int(mask_arr.sum())
                if cnt > 0:
                    m_sub = compute_binary_metrics(y_arr[mask_arr], raw_probs[mask_arr])
                    strat[tag] = {
                        "N": cnt,
                        "AUROC": m_sub["AUROC"],
                        "AUPRC": m_sub["AUPRC"],
                        "F1": m_sub["F1"],
                    }
        metrics["length_stratified"] = strat

        if bootstrap_replicates > 0 and len(np.unique(y_arr)) == 2:
            groups = [
                protein_clusters.get(sha, sha) if protein_clusters else sha
                for sha in prot_shas
            ]
            metrics["bootstrap_AUROC"] = cluster_bootstrap_ci(
                y_arr, raw_probs, groups, metric="AUROC", replicates=bootstrap_replicates
            )
            metrics["bootstrap_AUPRC"] = cluster_bootstrap_ci(
                y_arr, raw_probs, groups, metric="AUPRC", replicates=bootstrap_replicates
            )
    else:
        metrics.update(
            {
                "AUROC": None,
                "AUPRC": None,
                "AP": None,
                "ACC": None,
                "BalancedAccuracy": None,
                "F1": None,
                "MCC": None,
                "Brier": None,
                "ECE15": None,
                "N": int(len(labels)),
            }
        )

    # Dual-scope receptor & peptide binding-site metrics
    if prot_pred_y:
        cov_res = float(covered_res / max(1, total_full_res))
        cov_site = float(covered_true_sites / max(1, total_true_sites))
        rec_cov = float(tp_at_05 / max(1, total_true_sites))
        y_all = np.concatenate(prot_pred_y)
        p_all = np.concatenate(prot_pred_p)
        pred_scope_ap = float(average_precision_score(y_all, p_all)) if len(np.unique(y_all)) == 2 else None

        y_679 = np.concatenate(prot_vis679_y)
        p_679 = np.concatenate(prot_vis679_p)
        vis679_ap = float(average_precision_score(y_679, p_679)) if len(np.unique(y_679)) == 2 else None

        y_510 = np.concatenate(prot_vis510_y)
        p_510 = np.concatenate(prot_vis510_p)
        vis510_ap = float(average_precision_score(y_510, p_510)) if len(np.unique(y_510)) == 2 else None

        # Report Prot_Full_AP only when the model covers all receptor residues
        metrics["Prot_Full_AP"] = pred_scope_ap if cov_res >= 0.999999 else None
        metrics["Prot_PredictedScope_AP"] = pred_scope_ap
        metrics["Prot_Macro_AP"] = float(np.mean(prot_macro_aps)) if prot_macro_aps else None
        metrics["Prot_Visible679_AP"] = vis679_ap
        metrics["Prot_Visible510_AP"] = vis510_ap
        metrics["Cov_res"] = cov_res
        metrics["Cov_site"] = cov_site
        metrics["Rec_0.5_cov"] = rec_cov
    else:
        metrics["Prot_Full_AP"] = None
        metrics["Prot_PredictedScope_AP"] = None
        metrics["Prot_Macro_AP"] = None
        metrics["Prot_Visible679_AP"] = None
        metrics["Prot_Visible510_AP"] = None
        metrics["Cov_res"] = None
        metrics["Cov_site"] = None
        metrics["Rec_0.5_cov"] = None

    if pep_site_y:
        yq_all = np.concatenate(pep_site_y)
        pq_all = np.concatenate(pep_site_p)
        metrics["Pep_Site_AP"] = float(average_precision_score(yq_all, pq_all)) if len(np.unique(yq_all)) == 2 else None
    else:
        metrics["Pep_Site_AP"] = None

    protein_site_pack = None
    if prot_pred_y:
        p_offsets = np.zeros(len(prot_pred_y) + 1, dtype=np.int64)
        for idx_s, arr_s in enumerate(prot_pred_y):
            p_offsets[idx_s + 1] = p_offsets[idx_s] + len(arr_s)
        protein_site_pack = {
            "row_id": np.asarray(prot_site_row_ids, dtype=np.int64),
            "p_full_len": np.asarray(prot_site_full_lens, dtype=np.int32),
            "total_true_sites": np.asarray(prot_site_total_true, dtype=np.int32),
            "offsets": p_offsets,
            "probs": np.concatenate(prot_pred_p).astype(np.float16),
            "targets": np.concatenate(prot_pred_y).astype(np.uint8),
        }

    peptide_site_pack = None
    if pep_site_y:
        q_offsets = np.zeros(len(pep_site_y) + 1, dtype=np.int64)
        for idx_s, arr_s in enumerate(pep_site_y):
            q_offsets[idx_s + 1] = q_offsets[idx_s] + len(arr_s)
        peptide_site_pack = {
            "row_id": np.asarray(pep_site_row_ids, dtype=np.int64),
            "offsets": q_offsets,
            "probs": np.concatenate(pep_site_p).astype(np.float16),
            "targets": np.concatenate(pep_site_y).astype(np.uint8),
        }

    predictions = {
        "row_id": row_ids,
        "label": labels,
        "logit": logits_list,
        "probability": raw_probs.tolist(),
        "calibrated_probability": cal_probs.tolist(),
        "p_full_len": full_lens,
        "prot_sha256": prot_shas,
        "protein_site_pack": protein_site_pack,
        "peptide_site_pack": peptide_site_pack,
    }
    return metrics, predictions


# Representation perturbation analysis

@torch.no_grad()
def compute_perturbation_faithfulness(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    max_examples: int = 20,
    fraction: float = 0.10,
    random_repeats: int = 10,
    seed: int = 42,
) -> dict:
    """Measure pair-logit drop when masking top-10% predicted binding residues vs. random masks."""
    from dataset import collate_pairs

    model.eval()
    caps = getattr(model, "task_capabilities", {"binary": True, "protein_site": True, "peptide_site": True})
    if not (caps.get("binary", False) and caps.get("protein_site", False)):
        return {"Delta_ell_high": None, "Delta_ell_rand": None, "Delta_ell_excess": None, "audited_pairs": 0}

    pos_deltas_high, pos_deltas_rand = [], []
    neg_deltas_high, neg_deltas_rand = [], []
    pos_pep_high, pos_pep_rand = [], []
    neg_pep_high, neg_pep_rand = [], []

    n_total = len(dataset)
    pos_offsets = [idx for idx in range(n_total) if float(dataset.payload["labels"][dataset.indices[idx]].item()) == 1.0]
    neg_offsets = [idx for idx in range(n_total) if float(dataset.payload["labels"][dataset.indices[idx]].item()) == 0.0]
    half = max(1, max_examples // 2)
    selected = pos_offsets[:half] + neg_offsets[:half]

    for off in selected:
        item = dataset[off]
        batch = collate_pairs([item])
        inputs = model_inputs(batch, device)

        # Obtain base residue embeddings (supports both precomputed ESM-2 and offline token bridge)
        if "p" in inputs and "q" in inputs:
            p_emb, q_emb = inputs["p"], inputs["q"]
        elif getattr(model, "token_bridge", None) is not None:
            p_emb = model.token_bridge(inputs["p_tokens"], inputs["p_mask"])
            q_emb = model.token_bridge(inputs["q_tokens"], inputs["q_mask"])
        else:
            continue

        base_in = {
            "p": p_emb,
            "q": q_emb,
            "p_phys": inputs["p_phys"],
            "q_phys": inputs["q_phys"],
            "p_mask": inputs["p_mask"],
            "q_mask": inputs["q_mask"],
        }
        orig_out = model(**base_in)
        orig_logit = float(orig_out["logits"][0].item())

        # Receptor chain (c = p) perturbation
        p_scores = orig_out["protein_sites"][0].float().sigmoid().cpu()
        n_res = int(p_scores.shape[0])
        k = max(1, math.ceil(n_res * fraction))
        order = torch.argsort(p_scores, descending=True, stable=True)

        high_pos = order[:k].to(device)
        ch_high = dict(base_in)
        ch_high["p"] = p_emb.clone()
        ch_high["p_phys"] = inputs["p_phys"].clone()
        ch_high["p"][:, high_pos] = 0.0
        ch_high["p_phys"][:, high_pos] = 0.0
        d_high = orig_logit - float(model(**ch_high)["logits"][0].item())

        gen = torch.Generator().manual_seed(seed + int(item["row_id"]) * 1009)
        r_vals = []
        for _ in range(random_repeats):
            r_pos = torch.randperm(n_res, generator=gen)[:k].to(device)
            ch_r = dict(base_in)
            ch_r["p"] = p_emb.clone()
            ch_r["p_phys"] = inputs["p_phys"].clone()
            ch_r["p"][:, r_pos] = 0.0
            ch_r["p_phys"][:, r_pos] = 0.0
            r_vals.append(orig_logit - float(model(**ch_r)["logits"][0].item()))
        d_rand = float(np.mean(r_vals))

        # Peptide chain (c = q) perturbation
        dq_high, dq_rand = None, None
        if caps.get("peptide_site", False) and orig_out.get("peptide_sites") is not None:
            q_scores = orig_out["peptide_sites"][0].float().sigmoid().cpu()
            n_q = int(q_scores.shape[0])
            kq = max(1, math.ceil(n_q * fraction))
            q_order = torch.argsort(q_scores, descending=True, stable=True)
            q_high_pos = q_order[:kq].to(device)
            ch_qh = dict(base_in)
            ch_qh["q"] = q_emb.clone()
            ch_qh["q_phys"] = inputs["q_phys"].clone()
            ch_qh["q"][:, q_high_pos] = 0.0
            ch_qh["q_phys"][:, q_high_pos] = 0.0
            dq_high = orig_logit - float(model(**ch_qh)["logits"][0].item())

            gen_q = torch.Generator().manual_seed(seed + int(item["row_id"]) * 2027)
            rq_vals = []
            for _ in range(random_repeats):
                rq_pos = torch.randperm(n_q, generator=gen_q)[:kq].to(device)
                ch_qr = dict(base_in)
                ch_qr["q"] = q_emb.clone()
                ch_qr["q_phys"] = inputs["q_phys"].clone()
                ch_qr["q"][:, rq_pos] = 0.0
                ch_qr["q_phys"][:, rq_pos] = 0.0
                rq_vals.append(orig_logit - float(model(**ch_qr)["logits"][0].item()))
            dq_rand = float(np.mean(rq_vals))

        if item["label"] == 1.0:
            pos_deltas_high.append(d_high)
            pos_deltas_rand.append(d_rand)
            if dq_high is not None and dq_rand is not None:
                pos_pep_high.append(dq_high)
                pos_pep_rand.append(dq_rand)
        else:
            neg_deltas_high.append(d_high)
            neg_deltas_rand.append(d_rand)
            if dq_high is not None and dq_rand is not None:
                neg_pep_high.append(dq_high)
                neg_pep_rand.append(dq_rand)

    pos_h = float(np.mean(pos_deltas_high)) if pos_deltas_high else None
    pos_r = float(np.mean(pos_deltas_rand)) if pos_deltas_rand else None
    neg_h = float(np.mean(neg_deltas_high)) if neg_deltas_high else None
    neg_r = float(np.mean(neg_deltas_rand)) if neg_deltas_rand else None
    pos_qh = float(np.mean(pos_pep_high)) if pos_pep_high else None
    pos_qr = float(np.mean(pos_pep_rand)) if pos_pep_rand else None
    neg_qh = float(np.mean(neg_pep_high)) if neg_pep_high else None
    neg_qr = float(np.mean(neg_pep_rand)) if neg_pep_rand else None
    return {
        "Delta_ell_high": pos_h,
        "Delta_ell_rand": pos_r,
        "Delta_ell_excess": (pos_h - pos_r) if (pos_h is not None and pos_r is not None) else None,
        "Delta_ell_excess_negative": (neg_h - neg_r) if (neg_h is not None and neg_r is not None) else None,
        "Delta_ell_peptide_high": pos_qh,
        "Delta_ell_peptide_rand": pos_qr,
        "Delta_ell_peptide_excess": (pos_qh - pos_qr) if (pos_qh is not None and pos_qr is not None) else None,
        "Delta_ell_peptide_excess_negative": (neg_qh - neg_qr) if (neg_qh is not None and neg_qr is not None) else None,
        "audited_positive_pairs": len(pos_deltas_high),
        "audited_negative_pairs": len(neg_deltas_high),
    }


# Aggregation, table export, verification, and packaging

def _mean_std(vals: List[Optional[float]]) -> Tuple[Optional[float], Optional[float]]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return None, None
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0
    return mean, std


def _fmt_ms(mean: Optional[float], std: Optional[float], digits: int = 4) -> str:
    if mean is None:
        return "N/A"
    if std is None or std == 0.0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} +/- {std:.{digits}f}"


def _read_checkpoint_mode(ckpt_path: Path) -> str:
    try:
        loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        if isinstance(loaded, dict):
            return str(loaded.get("mode", "unknown"))
    except Exception:
        pass
    return "unknown"


def _read_run_json_mode(json_path: Path) -> str:
    try:
        rec = json.loads(json_path.read_text(encoding="utf-8"))
        if isinstance(rec, dict):
            return str(rec.get("mode", "unknown"))
    except Exception:
        pass
    return "unknown"


def _read_npz_mode(npz_path: Path) -> str:
    try:
        with np.load(npz_path, allow_pickle=False) as d:
            if "mode" in d:
                return str(d["mode"].item())
    except Exception:
        pass
    return "unknown"


def save_binary_predictions_npz(path: Path, preds: dict, mode: str, exp_id: str) -> None:
    """Persist lightweight binary test/external predictions (~20 KB) for ensemble & bootstrap tests."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    try:
        np.savez_compressed(
            tmp,
            mode=np.asarray(str(mode)),
            exp_id=np.asarray(str(exp_id)),
            row_id=np.asarray(preds["row_id"], dtype=np.int64),
            label=np.asarray(preds["label"], dtype=np.int8),
            logit=np.asarray(preds["logit"], dtype=np.float32),
            probability=np.asarray(preds["probability"], dtype=np.float32),
            calibrated_probability=np.asarray(preds["calibrated_probability"], dtype=np.float32),
            p_full_len=np.asarray(preds["p_full_len"], dtype=np.int32),
            prot_sha256=np.asarray(preds["prot_sha256"], dtype="U64"),
        )
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def save_site_predictions_npz(path: Path, preds: dict, mode: str, exp_id: str) -> None:
    """Save compact float16 site predictions for multi-fold ensemble AP computation."""
    p_pack = preds.get("protein_site_pack")
    q_pack = preds.get("peptide_site_pack")
    if p_pack is None and q_pack is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "mode": np.asarray(str(mode)),
        "exp_id": np.asarray(str(exp_id)),
        "has_protein": np.asarray(p_pack is not None, dtype=np.bool_),
        "has_peptide": np.asarray(q_pack is not None, dtype=np.bool_),
    }
    if p_pack is not None:
        for k, v in p_pack.items():
            arrays[f"p_{k}"] = v
    if q_pack is not None:
        for k, v in q_pack.items():
            arrays[f"q_{k}"] = v
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _compute_ensemble_binary_metrics(
    npz_paths: List[Path],
    bootstrap_replicates: int = 0,
    oof_npz_paths: Optional[List[Path]] = None,
) -> Optional[dict]:
    """Average predicted probabilities across completed folds/seeds and apply holdout-blind OOF Platt scaling."""
    valid_paths = [p for p in npz_paths if p.is_file()]
    if not valid_paths:
        return None
    ref_row_ids = None
    ref_labels = None
    ref_shas = None
    prob_stack: List[np.ndarray] = []
    cal_stack: List[np.ndarray] = []

    for p in valid_paths:
        try:
            with np.load(p, allow_pickle=False) as d:
                rids = d["row_id"].astype(np.int64)
                order = np.argsort(rids)
                rids_s = rids[order]
                lbls_s = d["label"].astype(np.int64)[order]
                probs_s = d["probability"].astype(np.float64)[order]
                cals_s = d["calibrated_probability"].astype(np.float64)[order] if "calibrated_probability" in d else probs_s
                shas_s = d["prot_sha256"][order] if "prot_sha256" in d else None
        except Exception:
            continue
        if ref_row_ids is None:
            ref_row_ids = rids_s
            ref_labels = lbls_s
            ref_shas = shas_s
        elif len(rids_s) != len(ref_row_ids) or not np.array_equal(rids_s, ref_row_ids):
            continue
        prob_stack.append(probs_s)
        cal_stack.append(cals_s)

    if not prob_stack or ref_labels is None or len(ref_labels) == 0:
        return None
    ens_prob = np.mean(np.stack(prob_stack, axis=0), axis=0)
    ens_cal = np.mean(np.stack(cal_stack, axis=0), axis=0)
    res = compute_binary_metrics(ref_labels, ens_prob)
    res["num_ensemble_members"] = len(prob_stack)
    cal_m = compute_binary_metrics(ref_labels, ens_cal)
    res["Brier_calibrated"] = cal_m["Brier"]
    res["ECE15_calibrated"] = cal_m["ECE15"]

    # Fit development OOF Platt scaling on clipped OOF logits (1e-7)
    if oof_npz_paths:
        oof_probs_all, oof_labels_all = [], []
        for op in oof_npz_paths:
            if not op.is_file():
                continue
            try:
                with np.load(op, allow_pickle=False) as od:
                    oof_probs_all.append(od["probability"].astype(np.float64))
                    oof_labels_all.append(od["label"].astype(np.int64))
            except Exception:
                continue
        if oof_probs_all:
            oof_p = np.concatenate(oof_probs_all, axis=0)
            oof_y = np.concatenate(oof_labels_all, axis=0)
            a_opt, b_opt = fit_platt_scaling(_logit_np(oof_p, eps=1e-7), oof_y)
            platt_prob = _sigmoid_np(a_opt * _logit_np(ens_prob, eps=1e-7) + b_opt)
            platt_m = compute_binary_metrics(ref_labels, platt_prob)
            res["platt_a"] = float(a_opt)
            res["platt_b"] = float(b_opt)
            res["Brier_oof_platt"] = platt_m["Brier"]
            res["ECE15_oof_platt"] = platt_m["ECE15"]

    if bootstrap_replicates > 0 and ref_shas is not None and len(np.unique(ref_labels)) == 2:
        groups = [str(s) for s in ref_shas.tolist()]
        res["bootstrap_AUROC"] = cluster_bootstrap_ci(
            ref_labels, ens_prob, groups, metric="AUROC", replicates=bootstrap_replicates
        )
        res["bootstrap_AUPRC"] = cluster_bootstrap_ci(
            ref_labels, ens_prob, groups, metric="AUPRC", replicates=bootstrap_replicates
        )
    return res


def _compute_ensemble_site_metrics(npz_paths: List[Path]) -> Optional[dict]:
    """Average residue site probabilities across folds/seeds and compute dual-scope AP."""
    valid_paths = [p for p in npz_paths if p.is_file()]
    if not valid_paths:
        return None

    p_ref_rids = None
    p_ref_offsets = None
    p_ref_targets = None
    p_ref_full_lens = None
    p_ref_total_true = None
    p_prob_sum = None
    p_members = 0

    q_ref_rids = None
    q_ref_offsets = None
    q_ref_targets = None
    q_prob_sum = None
    q_members = 0

    def _canonicalize_pack(rids, offsets, probs, targets, extra=None):
        order = np.argsort(rids)
        rids_s = rids[order]
        new_offsets = np.zeros(len(order) + 1, dtype=np.int64)
        p_chunks, t_chunks = [], []
        for k_idx, orig_i in enumerate(order):
            s0, s1 = int(offsets[orig_i]), int(offsets[orig_i + 1])
            p_chunks.append(probs[s0:s1].astype(np.float32))
            t_chunks.append(targets[s0:s1].astype(np.uint8))
            new_offsets[k_idx + 1] = new_offsets[k_idx] + (s1 - s0)
        out_extra = [arr[order] for arr in (extra or [])]
        return rids_s, new_offsets, np.concatenate(p_chunks), np.concatenate(t_chunks), out_extra

    for p in valid_paths:
        try:
            with np.load(p, allow_pickle=False) as d:
                if bool(d["has_protein"].item()):
                    rids_s, offs_s, pr_s, tg_s, ex_s = _canonicalize_pack(
                        d["p_row_id"], d["p_offsets"], d["p_probs"], d["p_targets"],
                        [d["p_p_full_len"], d["p_total_true_sites"]],
                    )
                    if p_ref_rids is None:
                        p_ref_rids, p_ref_offsets, p_ref_targets = rids_s, offs_s, tg_s
                        p_ref_full_lens, p_ref_total_true = ex_s[0], ex_s[1]
                        p_prob_sum = pr_s.astype(np.float64)
                        p_members = 1
                    elif np.array_equal(rids_s, p_ref_rids) and np.array_equal(offs_s, p_ref_offsets):
                        p_prob_sum += pr_s.astype(np.float64)
                        p_members += 1

                if bool(d["has_peptide"].item()):
                    qr_s, qo_s, qp_s, qt_s, _ = _canonicalize_pack(
                        d["q_row_id"], d["q_offsets"], d["q_probs"], d["q_targets"]
                    )
                    if q_ref_rids is None:
                        q_ref_rids, q_ref_offsets, q_ref_targets = qr_s, qo_s, qt_s
                        q_prob_sum = qp_s.astype(np.float64)
                        q_members = 1
                    elif np.array_equal(qr_s, q_ref_rids) and np.array_equal(qo_s, q_ref_offsets):
                        q_prob_sum += qp_s.astype(np.float64)
                        q_members += 1
        except Exception:
            continue

    if p_members == 0 and q_members == 0:
        return None

    out: dict = {
        "Prot_Full_AP": None,
        "Prot_PredictedScope_AP": None,
        "Prot_Macro_AP": None,
        "Prot_Visible679_AP": None,
        "Prot_Visible510_AP": None,
        "Pep_Site_AP": None,
        "Cov_res": None,
        "Cov_site": None,
        "Rec_0.5_cov": None,
        "num_site_ensemble_members": max(p_members, q_members),
    }
    if p_members > 0 and p_prob_sum is not None:
        p_ens = p_prob_sum / float(p_members)
        y_all = p_ref_targets.astype(np.int64)
        total_full_res = int(np.sum(p_ref_full_lens))
        covered_res = int(len(y_all))
        total_true = int(np.sum(p_ref_total_true))
        covered_true = int(np.sum(y_all))
        tp_05 = int(np.sum((y_all == 1) & (p_ens >= 0.5)))

        cov_res = float(covered_res / max(1, total_full_res))
        cov_site = float(covered_true / max(1, total_true))
        rec_cov = float(tp_05 / max(1, total_true))
        pred_ap = float(average_precision_score(y_all, p_ens)) if len(np.unique(y_all)) == 2 else None

        vis679_y, vis679_p, vis510_y, vis510_p, macro_aps = [], [], [], [], []
        for i in range(len(p_ref_rids)):
            s0, s1 = int(p_ref_offsets[i]), int(p_ref_offsets[i + 1])
            yi = y_all[s0:s1]
            pi = p_ens[s0:s1]
            pos_n = int(yi.sum())
            if 0 < pos_n < len(yi):
                macro_aps.append(float(average_precision_score(yi, pi)))
            v679 = min(len(yi), 679)
            vis679_y.append(yi[:v679])
            vis679_p.append(pi[:v679])
            v510 = min(len(yi), 510)
            vis510_y.append(yi[:v510])
            vis510_p.append(pi[:v510])

        y679 = np.concatenate(vis679_y)
        p679 = np.concatenate(vis679_p)
        y510 = np.concatenate(vis510_y)
        p510 = np.concatenate(vis510_p)
        out["Prot_Full_AP"] = pred_ap if cov_res >= 0.999999 else None
        out["Prot_PredictedScope_AP"] = pred_ap
        out["Prot_Macro_AP"] = float(np.mean(macro_aps)) if macro_aps else None
        out["Prot_Visible679_AP"] = float(average_precision_score(y679, p679)) if len(np.unique(y679)) == 2 else None
        out["Prot_Visible510_AP"] = float(average_precision_score(y510, p510)) if len(np.unique(y510)) == 2 else None
        out["Cov_res"] = cov_res
        out["Cov_site"] = cov_site
        out["Rec_0.5_cov"] = rec_cov

    if q_members > 0 and q_prob_sum is not None:
        q_ens = q_prob_sum / float(q_members)
        yq_all = q_ref_targets.astype(np.int64)
        out["Pep_Site_AP"] = float(average_precision_score(yq_all, q_ens)) if len(np.unique(yq_all)) == 2 else None
    return out


def _fmt_opt(val: Optional[float], digits: int = 4) -> str:
    if val is None or not math.isfinite(float(val)):
        return "N/A"
    return f"{float(val):.{digits}f}"


def aggregate_results(base_dir: Path, mode: str = "full") -> dict:
    """Aggregate per-run JSON files into results/metrics_summary.json and CSV tables.

    Full runs are aggregated separately from dry-run runs; falls back to dry-run
    outputs only when no full runs are present.
    """
    results_dir = base_dir / "results"
    runs_dir = results_dir / "runs"
    tables_dir = results_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    full_records: List[dict] = []
    dry_records: List[dict] = []
    if runs_dir.is_dir():
        for p in sorted(runs_dir.glob("*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                if rec.get("status") != "completed":
                    continue
                rec_mode = str(rec.get("mode", "full"))
                if rec_mode == "dry-run":
                    dry_records.append(rec)
                else:
                    full_records.append(rec)
            except Exception:
                continue

    if mode == "dry-run":
        run_records = dry_records
        effective_mode = "dry-run"
    elif full_records:
        run_records = full_records
        effective_mode = "full"
    elif dry_records:
        run_records = dry_records
        effective_mode = "dry-run"
    else:
        run_records = []
        effective_mode = "full"

    grouped: Dict[Tuple[str, str, str], List[dict]] = defaultdict(list)
    for rec in run_records:
        key = (str(rec["model"]), str(rec.get("ablation", "full_model")), str(rec["split"]))
        grouped[key].append(rec)

    metric_keys = [
        "AUROC", "AUPRC", "ACC", "F1", "MCC", "Brier", "ECE15",
        "Prot_Full_AP", "Prot_PredictedScope_AP", "Prot_Visible679_AP", "Prot_Visible510_AP",
        "Pep_Site_AP", "Cov_res", "Cov_site", "Rec_0.5_cov",
    ]
    preds_bin_dir = results_dir / "preds_binary"
    preds_site_dir = results_dir / "preds_sites"
    ens_boot = 2000 if effective_mode == "full" else 0

    summary_groups = []
    for (model_name, ablation, split_name), recs in sorted(grouped.items()):
        entry = {
            "model": model_name,
            "ablation": ablation,
            "split": split_name,
            "num_runs": len(recs),
            "seeds": sorted({int(r["seed"]) for r in recs}),
            "folds": sorted({int(r["fold"]) for r in recs}),
            "test_metrics": {},
            "val_metrics": {},
            "external_metrics": {},
            "ensemble_test_metrics": {},
            "ensemble_external_metrics": {},
        }
        for mk in metric_keys:
            m_t, s_t = _mean_std([r.get("test_metrics", {}).get(mk) for r in recs])
            entry["test_metrics"][mk] = {"mean": m_t, "std": s_t}
            m_v, s_v = _mean_std([r.get("val_metrics", {}).get(mk) for r in recs])
            entry["val_metrics"][mk] = {"mean": m_v, "std": s_v}
            ext_vals = [r.get("external_metrics", {}).get(mk) for r in recs if r.get("external_metrics")]
            if ext_vals:
                m_e, s_e = _mean_std(ext_vals)
                entry["external_metrics"][mk] = {"mean": m_e, "std": s_e}

        # Multi-fold / multi-seed probability ensemble from saved predictions
        bin_val_paths = [preds_bin_dir / f"{r['exp_id']}_val.npz" for r in recs]
        bin_test_paths = [preds_bin_dir / f"{r['exp_id']}_test.npz" for r in recs]
        bin_ext_paths = [preds_bin_dir / f"{r['exp_id']}_external.npz" for r in recs]
        site_test_paths = [preds_site_dir / f"{r['exp_id']}_test.npz" for r in recs]

        ens_bin_test = _compute_ensemble_binary_metrics(
            bin_test_paths, bootstrap_replicates=ens_boot, oof_npz_paths=bin_val_paths
        )
        ens_site_test = _compute_ensemble_site_metrics(site_test_paths)
        ens_test_merged = {}
        if ens_bin_test:
            ens_test_merged.update(ens_bin_test)
        if ens_site_test:
            ens_test_merged.update(ens_site_test)
        entry["ensemble_test_metrics"] = ens_test_merged

        ens_bin_ext = _compute_ensemble_binary_metrics(
            bin_ext_paths, bootstrap_replicates=ens_boot, oof_npz_paths=bin_val_paths
        )
        entry["ensemble_external_metrics"] = ens_bin_ext or {}

        faith_vals = [
            r.get("faithfulness", {}).get("Delta_ell_excess")
            for r in recs
            if r.get("faithfulness")
        ]
        if any(v is not None for v in faith_vals):
            mf, sf = _mean_std(faith_vals)
            entry["faithfulness_Delta_ell_excess"] = {"mean": mf, "std": sf}

        summary_groups.append(entry)

    # Write structured CSV tables
    def _write_csv(path: Path, fieldnames: List[str], rows: List[dict]) -> None:
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            with tmp.open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            tmp.replace(path)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise

    sota_rows, abl_rows, site_rows, neg_rows = [], [], [], []
    neg_prefixes = ("stage_b_", "aux_kd_", "netsurfp3_", "uot_")
    for g in summary_groups:
        tm = g["test_metrics"]
        row_common = {
            "model": g["model"],
            "ablation": g["ablation"],
            "split": g["split"],
            "n_runs": g["num_runs"],
            "AUROC": _fmt_ms(tm["AUROC"]["mean"], tm["AUROC"]["std"]),
            "AUPRC": _fmt_ms(tm["AUPRC"]["mean"], tm["AUPRC"]["std"]),
            "ACC": _fmt_ms(tm["ACC"]["mean"], tm["ACC"]["std"]),
            "F1": _fmt_ms(tm["F1"]["mean"], tm["F1"]["std"]),
            "MCC": _fmt_ms(tm["MCC"]["mean"], tm["MCC"]["std"]),
            "Brier": _fmt_ms(tm["Brier"]["mean"], tm["Brier"]["std"]),
            "ECE15": _fmt_ms(tm["ECE15"]["mean"], tm["ECE15"]["std"]),
            "Prot_Full_AP": _fmt_ms(tm["Prot_Full_AP"]["mean"], tm["Prot_Full_AP"]["std"]),
            "Prot_Visible679_AP": _fmt_ms(tm["Prot_Visible679_AP"]["mean"], tm["Prot_Visible679_AP"]["std"]),
            "Pep_Site_AP": _fmt_ms(tm["Pep_Site_AP"]["mean"], tm["Pep_Site_AP"]["std"]),
            "Cov_res": _fmt_ms(tm["Cov_res"]["mean"], tm["Cov_res"]["std"]),
            "Cov_site": _fmt_ms(tm["Cov_site"]["mean"], tm["Cov_site"]["std"]),
            "Rec_0.5_cov": _fmt_ms(tm["Rec_0.5_cov"]["mean"], tm["Rec_0.5_cov"]["std"]),
        }
        if g["ablation"] == "full_model":
            sota_rows.append(row_common)
        if g["model"] in ("pepanchor", "fullpepmil") and not g["ablation"].startswith(neg_prefixes):
            abl_rows.append(row_common)
        if g["ablation"].startswith(neg_prefixes):
            neg_rows.append(row_common)
        if tm["Prot_Visible510_AP"]["mean"] is not None or tm["Pep_Site_AP"]["mean"] is not None:
            site_rows.append(row_common)

    fields = [
        "model", "ablation", "split", "n_runs",
        "AUROC", "AUPRC", "ACC", "F1", "MCC", "Brier", "ECE15",
        "Prot_Full_AP", "Prot_Visible679_AP", "Pep_Site_AP",
        "Cov_res", "Cov_site", "Rec_0.5_cov",
    ]
    _write_csv(tables_dir / "main_sota_comparison.csv", fields, sota_rows)
    _write_csv(tables_dir / "ablation_study.csv", fields, abl_rows)
    _write_csv(tables_dir / "dual_scope_site_coverage.csv", fields, site_rows)
    _write_csv(tables_dir / "negative_controls.csv", fields, neg_rows)

    # Export SOTA comparator summary CSV and JSON
    by_model_split: Dict[Tuple[str, str], dict] = {}
    for g in summary_groups:
        if g["ablation"] == "full_model":
            by_model_split[(g["model"], g["split"])] = g

    preferred_order = [
        "pepanchor",
        "umppi_baseline",
        "pepnn_seq",
        "camp",
        "pepbcl",
        "pepca",
        "tpeppro",
        "pepban",
        "iidl_peppi",
        "sppider_seq",
        "frozen_esm2_extratrees",
        "frozen_esm2_l2_logreg",
        "entity_frequency_shortcut",
    ]
    present_models = sorted({m for (m, _) in by_model_split.keys()})
    ordered_models = [m for m in preferred_order if m in present_models] + [
        m for m in present_models if m not in preferred_order
    ]

    def _pick_metric(group: Optional[dict], key: str, prefer_ens: bool = True, external: bool = False) -> Optional[float]:
        if not group:
            return None
        if external:
            if prefer_ens and group.get("ensemble_external_metrics", {}).get(key) is not None:
                return group["ensemble_external_metrics"][key]
            return group.get("external_metrics", {}).get(key, {}).get("mean")
        if prefer_ens and group.get("ensemble_test_metrics", {}).get(key) is not None:
            return group["ensemble_test_metrics"][key]
        return group.get("test_metrics", {}).get(key, {}).get("mean")

    def _pick_site_ap(group: Optional[dict]) -> Optional[float]:
        v = _pick_metric(group, "Prot_Full_AP", prefer_ens=True)
        if v is not None:
            return v
        return _pick_metric(group, "Prot_PredictedScope_AP", prefer_ens=True)

    table2_rows: List[dict] = []
    sota_summary_entries: List[dict] = []
    for m_name in ordered_models:
        prov = SOTA_PAPER_PROVENANCE.get(
            m_name,
            {
                "display_name": m_name,
                "citation": "N/A",
                "year": None,
                "venue": "N/A",
                "official_repo": "N/A",
                "tasks": "N/A",
                "length_cap": "N/A",
                "protocol_note": "",
            },
        )
        g_hom = by_model_split.get((m_name, "component_protein"))
        g_ex = by_model_split.get((m_name, "exact_protein"))
        g_ext_src = g_hom if (g_hom and (g_hom.get("ensemble_external_metrics") or g_hom.get("external_metrics"))) else g_ex

        hom_auroc_ens = _pick_metric(g_hom, "AUROC")
        hom_auprc_ens = _pick_metric(g_hom, "AUPRC")
        hom_site_ap_ens = _pick_site_ap(g_hom)
        hom_rec05_ens = _pick_metric(g_hom, "Rec_0.5_cov")
        hom_pep_ap_ens = _pick_metric(g_hom, "Pep_Site_AP")
        hom_cov_res = _pick_metric(g_hom, "Cov_res")
        hom_cov_site = _pick_metric(g_hom, "Cov_site")

        ex_auroc_ens = _pick_metric(g_ex, "AUROC")
        ex_auprc_ens = _pick_metric(g_ex, "AUPRC")
        ex_vis679_ens = _pick_metric(g_ex, "Prot_Visible679_AP")
        ex_site_ap_ens = _pick_site_ap(g_ex)
        ex_rec05_ens = _pick_metric(g_ex, "Rec_0.5_cov")

        ext_auroc_ens = _pick_metric(g_ext_src, "AUROC", external=True)
        ext_auprc_ens = _pick_metric(g_ext_src, "AUPRC", external=True)

        hom_auroc_ms = _fmt_ms(
            g_hom["test_metrics"]["AUROC"]["mean"] if g_hom else None,
            g_hom["test_metrics"]["AUROC"]["std"] if g_hom else None,
        )
        ex_auroc_ms = _fmt_ms(
            g_ex["test_metrics"]["AUROC"]["mean"] if g_ex else None,
            g_ex["test_metrics"]["AUROC"]["std"] if g_ex else None,
        )

        table2_rows.append(
            {
                "model": m_name,
                "display_name": prov["display_name"],
                "tasks": prov["tasks"],
                "cap": prov["length_cap"],
                "ProtHom_n_runs": g_hom["num_runs"] if g_hom else 0,
                "ProtHom_AUROC_ens": _fmt_opt(hom_auroc_ens),
                "ProtHom_AUPRC_ens": _fmt_opt(hom_auprc_ens),
                "ProtHom_SiteAP_ens": _fmt_opt(hom_site_ap_ens),
                "ProtHom_Rec05Cov_ens": _fmt_opt(hom_rec05_ens),
                "ProtHom_PepSiteAP_ens": _fmt_opt(hom_pep_ap_ens),
                "ProtHom_CovRes": _fmt_opt(hom_cov_res),
                "ProtHom_CovSite": _fmt_opt(hom_cov_site),
                "ExactProt_n_runs": g_ex["num_runs"] if g_ex else 0,
                "ExactProt_AUROC_ens": _fmt_opt(ex_auroc_ens),
                "ExactProt_AUPRC_ens": _fmt_opt(ex_auprc_ens),
                "ExactProt_Vis679AP_ens": _fmt_opt(ex_vis679_ens),
                "ExactProt_SiteAP_ens": _fmt_opt(ex_site_ap_ens),
                "ExactProt_Rec05Cov_ens": _fmt_opt(ex_rec05_ens),
                "Ext772_AUROC_ens": _fmt_opt(ext_auroc_ens),
                "Ext772_AUPRC_ens": _fmt_opt(ext_auprc_ens),
                "ProtHom_AUROC_mean_sd": hom_auroc_ms,
                "ExactProt_AUROC_mean_sd": ex_auroc_ms,
            }
        )
        sota_summary_entries.append(
            {
                "model": m_name,
                "provenance": prov,
                "component_protein": {
                    "num_runs": g_hom["num_runs"] if g_hom else 0,
                    "ensemble": g_hom.get("ensemble_test_metrics") if g_hom else None,
                    "single_run_mean_sd": g_hom.get("test_metrics") if g_hom else None,
                },
                "exact_protein": {
                    "num_runs": g_ex["num_runs"] if g_ex else 0,
                    "ensemble": g_ex.get("ensemble_test_metrics") if g_ex else None,
                    "single_run_mean_sd": g_ex.get("test_metrics") if g_ex else None,
                },
                "external_772": {
                    "source_split": g_ext_src["split"] if g_ext_src else None,
                    "ensemble": g_ext_src.get("ensemble_external_metrics") if g_ext_src else None,
                    "single_run_mean_sd": g_ext_src.get("external_metrics") if g_ext_src else None,
                },
            }
        )

    table2_fields = [
        "model", "display_name", "tasks", "cap",
        "ProtHom_n_runs", "ProtHom_AUROC_ens", "ProtHom_AUPRC_ens", "ProtHom_SiteAP_ens",
        "ProtHom_Rec05Cov_ens", "ProtHom_PepSiteAP_ens", "ProtHom_CovRes", "ProtHom_CovSite",
        "ExactProt_n_runs", "ExactProt_AUROC_ens", "ExactProt_AUPRC_ens", "ExactProt_Vis679AP_ens",
        "ExactProt_SiteAP_ens", "ExactProt_Rec05Cov_ens",
        "Ext772_AUROC_ens", "Ext772_AUPRC_ens",
        "ProtHom_AUROC_mean_sd", "ExactProt_AUROC_mean_sd",
    ]
    _write_csv(tables_dir / "table2_sota_fillin.csv", table2_fields, table2_rows)
    atomic_write_json(
        results_dir / "sota_pending_summary.json",
        {
            "framework": "PepAnchor",
            "mode": effective_mode,
            "generated_at": now_iso(),
            "models": sota_summary_entries,
        },
    )

    summary = {
        "framework": "PepAnchor",
        "mode": effective_mode,
        "generated_at": now_iso(),
        "total_completed_runs": len(run_records),
        "groups": summary_groups,
        "runs": [
            {
                "exp_id": r["exp_id"],
                "mode": r.get("mode", effective_mode),
                "model": r["model"],
                "ablation": r.get("ablation", "full_model"),
                "split": r["split"],
                "fold": r["fold"],
                "seed": r["seed"],
                "best_epoch": r.get("best_epoch"),
                "checkpoint": r.get("checkpoint"),
                "test_metrics": {k: r.get("test_metrics", {}).get(k) for k in metric_keys},
            }
            for r in run_records
        ],
    }
    atomic_write_json(results_dir / "metrics_summary.json", summary)
    return summary


def verify_results(base_dir: Path, mode: str = "full") -> dict:
    """Verify experiment outputs for finite metrics and presence of checkpoints/best.pth."""
    results_dir = base_dir / "results"
    ckpt_dir = base_dir / "checkpoints"
    checks = []
    errors = []

    summary_path = results_dir / "metrics_summary.json"
    summary_ok = False
    completed_runs = 0
    effective_mode = mode
    if not summary_path.is_file():
        errors.append("Missing results/metrics_summary.json")
    else:
        try:
            raw_text = summary_path.read_text(encoding="utf-8")
            if "NaN" in raw_text or "Infinity" in raw_text:
                errors.append("results/metrics_summary.json contains NaN or Infinity")
            else:
                sdata = json.loads(raw_text)
                effective_mode = str(sdata.get("mode", mode))
                completed_runs = int(sdata.get("total_completed_runs", 0))
                if completed_runs < 1:
                    errors.append("results/metrics_summary.json reports 0 completed runs")
                else:
                    summary_ok = True
                    checks.append(
                        f"results/metrics_summary.json verified "
                        f"(mode={effective_mode}, {completed_runs} completed runs, 0 NaN/Inf)"
                    )
        except Exception as exc:
            errors.append(f"Invalid results/metrics_summary.json: {exc}")

    best_pth = ckpt_dir / "best.pth"
    best_pth_ok = False
    best_pth_sha = None
    best_pth_mode = None
    if not best_pth.is_file() or best_pth.stat().st_size == 0:
        errors.append("Missing or empty mandatory checkpoint: checkpoints/best.pth")
    else:
        try:
            loaded = torch.load(best_pth, map_location="cpu", weights_only=False)
            if not isinstance(loaded, dict) or "model_state_dict" not in loaded:
                errors.append("checkpoints/best.pth does not contain 'model_state_dict'")
            else:
                best_pth_mode = str(loaded.get("mode", "unknown"))
                if effective_mode == "full" and best_pth_mode != "full":
                    errors.append(
                        f"checkpoints/best.pth has mode='{best_pth_mode}' while metrics_summary.json has mode='full' "
                        "(stale dry-run checkpoint cannot pass full-mode verification)"
                    )
                else:
                    best_pth_ok = True
                    best_pth_sha = file_sha256(best_pth)
                    checks.append(
                        f"checkpoints/best.pth verified (mode={best_pth_mode}, "
                        f"{best_pth.stat().st_size / 1024:.1f} KB, sha256={best_pth_sha[:12]}...)"
                    )
        except Exception as exc:
            errors.append(f"Failed to load checkpoints/best.pth: {exc}")

    best_ckpts = []
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.glob("*best*.pth")):
            c_mode = _read_checkpoint_mode(p)
            if effective_mode == "full" and c_mode == "dry-run":
                continue
            best_ckpts.append(p.name)

    tables = sorted(p.name for p in (results_dir / "tables").glob("*.csv")) if (results_dir / "tables").is_dir() else []
    if not tables:
        errors.append("Missing exported CSV tables in results/tables/")
    else:
        checks.append(f"Exported tables verified: {tables}")

    report = {
        "framework": "PepAnchor",
        "mode": effective_mode,
        "verified_at": now_iso(),
        "passed": len(errors) == 0,
        "best_pth_exists": best_pth_ok,
        "best_pth_mode": best_pth_mode,
        "best_pth_sha256": best_pth_sha,
        "metrics_summary_valid": summary_ok,
        "completed_runs": completed_runs,
        "checkpoints_verified": best_ckpts,
        "tables_verified": tables,
        "checks": checks,
        "errors": errors,
    }
    atomic_write_json(results_dir / "integrity_report.json", report)
    if errors:
        print(f"[VERIFY FAILED] {errors}")
    else:
        print(
            f"[VERIFY PASSED] mode={effective_mode} | {len(checks)} checks passed "
            f"| best.pth={best_pth_ok} | runs={completed_runs}"
        )
    return report


def package_results(base_dir: Path, output_name: str = "experiment_results_bundle.tar.gz") -> Path:
    """Archive best checkpoints and result files into experiment_results_bundle.tar.gz."""
    results_dir = base_dir / "results"
    ckpt_dir = base_dir / "checkpoints"
    best_pth = ckpt_dir / "best.pth"
    if not best_pth.is_file() or best_pth.stat().st_size == 0:
        raise FileNotFoundError(
            "Cannot package experiment_results_bundle.tar.gz: mandatory checkpoints/best.pth is missing!"
        )
    if not (results_dir / "metrics_summary.json").is_file():
        aggregate_results(base_dir)
    if not (results_dir / "integrity_report.json").is_file():
        verify_results(base_dir)

    summary_data = json.loads((results_dir / "metrics_summary.json").read_text(encoding="utf-8"))
    effective_mode = str(summary_data.get("mode", "full"))
    if effective_mode == "full":
        best_mode = _read_checkpoint_mode(best_pth)
        if best_mode != "full":
            raise ValueError(
                f"Refusing to package full-mode bundle with mode='{best_mode}' checkpoints/best.pth!"
            )

    tar_path = base_dir / output_name
    tmp_tar = base_dir / f"{output_name}.{os.getpid()}.{threading.get_ident()}.tmp"
    bundled: List[str] = []

    try:
        with tarfile.open(tmp_tar, "w:gz") as tf:
            # 1. Include checkpoints/best.pth and checkpoints/*best*.pth
            seen = set()
            for ckpt in [best_pth] + sorted(ckpt_dir.glob("*best*.pth")):
                if ckpt.is_file() and ckpt.name not in seen:
                    if effective_mode == "full" and _read_checkpoint_mode(ckpt) == "dry-run":
                        continue
                    arc = f"checkpoints/{ckpt.name}"
                    tf.add(ckpt, arcname=arc)
                    bundled.append(arc)
                    seen.add(ckpt.name)

            # 2. Core JSON summaries & integrity report
            for rel in ("metrics_summary.json", "integrity_report.json", "sota_pending_summary.json"):
                fp = results_dir / rel
                if fp.is_file():
                    arc = f"results/{rel}"
                    tf.add(fp, arcname=arc)
                    bundled.append(arc)

            # 3. Include tables, logs, per-run JSONs, and binary prediction arrays (exclude large site arrays)
            for subdir in ("tables", "logs", "runs", "preds_binary"):
                sd = results_dir / subdir
                if sd.is_dir():
                    for fp in sorted(sd.rglob("*")):
                        if fp.is_file() and not fp.name.startswith("."):
                            if subdir == "runs" and fp.suffix == ".json" and effective_mode == "full":
                                if _read_run_json_mode(fp) == "dry-run":
                                    continue
                            if subdir == "preds_binary" and fp.suffix == ".npz" and effective_mode == "full":
                                if _read_npz_mode(fp) == "dry-run":
                                    continue
                            arc = str(fp.relative_to(base_dir))
                            tf.add(fp, arcname=arc)
                            bundled.append(arc)

        tmp_tar.replace(tar_path)
    except Exception:
        tmp_tar.unlink(missing_ok=True)
        raise
    sha = file_sha256(tar_path)
    (base_dir / (output_name + ".sha256")).write_text(f"{sha}  {output_name}\n", encoding="utf-8")
    size_mb = tar_path.stat().st_size / (1024 * 1024)
    print(
        f"[PACKAGED] {tar_path.name} (mode={effective_mode}, {size_mb:.2f} MB, "
        f"{len(bundled)} files, sha256={sha[:12]}...)"
    )
    return tar_path


# CLI entrypoint

def evaluate_checkpoint_cli(args: argparse.Namespace) -> None:
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    saved = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model_name = saved["model_name"]
    ablation = saved.get("ablation", "full_model")
    cfg = saved.get("config", {})
    use_esm = bool(saved.get("use_esm_cache", False))
    input_dim = int(saved.get("input_dim", 1280))

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    model, _ = build_model(
        model_name=model_name,
        ablation=ablation,
        input_dim=input_dim,
        hidden_dim=int(cfg.get("hidden_dim", 128)),
        heads=int(cfg.get("heads", 4)),
        dropout=float(cfg.get("dropout", 0.15)),
        use_esm_cache=use_esm,
        token_embed_dim=int(cfg.get("token_embed_dim", 64)),
        seed=int(saved.get("seed", 42)),
        overrides=cfg,
    )
    model.load_state_dict(saved["model_state_dict"])
    model.to(device).eval()

    dl = get_dataloaders(
        data_dir=args.data_dir,
        split_name=args.split or saved.get("split", "component_protein"),
        fold=args.fold if args.fold is not None else int(saved.get("fold", 0)),
        batch_size=args.batch_size,
        full_protein=bool(cfg.get("full_protein", True)),
        max_protein_len=cfg.get("max_protein_len"),
        esm_cache=args.esm_cache if use_esm else "none",
        include_external=args.external,
    )
    target_loader = dl["external_loader"] if (args.external and dl["external_loader"] is not None) else dl["test_loader"]
    metrics, _ = evaluate_model(
        model,
        target_loader,
        device=device,
        amp=(device.type == "cuda"),
        temperature=float(saved.get("temperature", 1.0)),
        protein_clusters=dl["split_info"].get("protein_clusters"),
        bootstrap_replicates=args.bootstrap,
    )
    print(json.dumps(_sanitize_json_obj(metrics), indent=2, ensure_ascii=False))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PepAnchor Independent Evaluation, Verification & Packaging.")
    parser.add_argument("--base-dir", type=str, default=".", help="Working package root directory.")
    parser.add_argument("--data-dir", type=str, default="./data", help="Relative data directory.")
    parser.add_argument("--esm-cache", type=str, default=None, help="Optional precomputed ESM-2 cache path.")
    parser.add_argument("--mode", choices=["full", "dry-run"], default="full", help="Evaluation/verification mode.")
    parser.add_argument("--checkpoint", type=str, default=None, help="Evaluate a specific checkpoint file.")
    parser.add_argument("--split", type=str, default=None, help="Split name when evaluating a checkpoint.")
    parser.add_argument("--fold", type=int, default=None, help="Fold index when evaluating a checkpoint.")
    parser.add_argument("--batch-size", type=int, default=8, help="Evaluation batch size.")
    parser.add_argument("--bootstrap", type=int, default=0, help="Optional cluster-bootstrap replicates.")
    parser.add_argument("--external", action="store_true", help="Evaluate checkpoint on external challenge split.")
    parser.add_argument("--device", type=str, default="auto", help="Torch device.")
    parser.add_argument("--aggregate", action="store_true", help="Aggregate results/runs/*.json -> metrics_summary.json & tables.")
    parser.add_argument("--verify", action="store_true", help="Verify checkpoints/best.pth & metrics_summary.json -> integrity_report.json.")
    parser.add_argument("--package", action="store_true", help="Bundle checkpoints/best.pth & results/ into experiment_results_bundle.tar.gz.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    if args.checkpoint:
        evaluate_checkpoint_cli(args)
    if args.aggregate:
        aggregate_results(base_dir, mode=args.mode)
    if args.verify:
        report = verify_results(base_dir, mode=args.mode)
        if not report["passed"]:
            raise SystemExit(1)
    if args.package:
        package_results(base_dir)


if __name__ == "__main__":
    main()
