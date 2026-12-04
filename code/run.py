#!/usr/bin/env python3
"""Command-line runner for PepAnchor training, evaluation, and result packaging.

Supports single-run execution (--model, --ablation, --split, --fold, --seed),
benchmark suites (--suite full_matrix / core / sota_pending), synthetic smoke
tests (--dry-run), and aggregation/verification/packaging utilities.
"""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

from model import ABLATION_PRESETS, NEURAL_MODEL_REGISTRY, SHALLOW_MODEL_NAMES, canonical_model_name
from test import aggregate_results, atomic_write_json, now_iso, package_results, verify_results
from train import train_experiment

CORE_ABLATIONS = [
    "full_model",
    "wo_module1_prefix510",
    "wo_module2_site_loss",
    "wo_module2_sites",
    "wo_module2_site_pool",
    "wo_module2_pool_baseline",
    "wo_module3_window_mean",
    "wo_physchem",
]

NEGATIVE_CONTROL_ABLATIONS = [
    "stage_b_p2_k1",
    "stage_b_p2_k5",
    "stage_b_p3_gamma05",
    "stage_b_p3_gamma00",
    "uot_scalar_residual",
    "uot_ordinary_residual",
    "aux_kd_aligned",
    "aux_kd_shuffled",
    "netsurfp3_real",
]

PENDING_TABLE2_SOTA = [
    "camp",
    "pepbcl",
    "pepca",
    "tpeppro",
    "pepban",
    "iidl_peppi",
    "sppider_seq",
]

RUNNABLE_SOTA_BASELINES = [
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


def parse_csv_list(val: str) -> List[str]:
    return [x.strip() for x in val.split(",") if x.strip()]


def build_dry_run_tasks() -> List[Tuple[str, str, str, int, int]]:
    """Build a 2-epoch smoke-test queue covering PepAnchor, ablations, controls, and baselines."""
    tasks: List[Tuple[str, str, str, int, int]] = []
    # 1. PepAnchor and core ablations
    for abl in CORE_ABLATIONS:
        tasks.append(("pepanchor", abl, "component_protein", 0, 42))
    # 2. Negative-control extensions
    for neg_abl in (
        "stage_b_p2_k1",
        "stage_b_p2_k5",
        "stage_b_p3_gamma00",
        "uot_scalar_residual",
        "aux_kd_aligned",
        "netsurfp3_real",
    ):
        tasks.append(("pepanchor", neg_abl, "component_protein", 0, 42))
    # 3. All runnable PyTorch SOTA baselines + shallow comparators
    for b_model in RUNNABLE_SOTA_BASELINES:
        tasks.append((b_model, "full_model", "component_protein", 0, 42))
    # 4. Sequence-blind shortcut leakage diagnostic on random split
    tasks.append(("entity_frequency_shortcut", "full_model", "exact_random", 0, 42))
    return tasks


def build_suite_tasks(suite: str, seeds: List[int], folds: List[int]) -> List[Tuple[str, str, str, int, int]]:
    tasks: List[Tuple[str, str, str, int, int]] = []
    if suite == "dry-run":
        return build_dry_run_tasks()

    if suite == "sota_pending":
        # 56-task queue for the 7 unified-split sequence SOTA baselines:
        #   - 35 tasks: 7 models x 5 folds (0..4), seed 42 on component_protein (+ External-772)
        #   - 21 tasks: 7 models x fold 0, seeds (42, 43, 44) on exact_protein
        for b_model in PENDING_TABLE2_SOTA:
            for f_idx in (0, 1, 2, 3, 4):
                tasks.append((b_model, "full_model", "component_protein", f_idx, 42))
            for s_val in (42, 43, 44):
                tasks.append((b_model, "full_model", "exact_protein", 0, s_val))
        return tasks

    if suite == "sota_table2_full":
        # 71-task queue: all 56 sota_pending tasks + UMPPI/ExtraTrees/LogReg 5-fold component_protein
        tasks.extend(build_suite_tasks("sota_pending", seeds=seeds, folds=folds))
        for b_model in ("umppi_baseline", "frozen_esm2_extratrees", "frozen_esm2_l2_logreg"):
            for f_idx in (0, 1, 2, 3, 4):
                tasks.append((b_model, "full_model", "component_protein", f_idx, 42))
        return tasks

    if suite == "core":
        for seed in seeds:
            for fold in folds:
                for abl in CORE_ABLATIONS:
                    tasks.append(("pepanchor", abl, "component_protein", fold, seed))
                for b_model in RUNNABLE_SOTA_BASELINES:
                    tasks.append((b_model, "full_model", "component_protein", fold, seed))
        return tasks

    if suite == "full_matrix":
        # 1. PepAnchor across homology and exact-protein splits
        for split_name in ("component_protein", "exact_protein", "component_peptide", "component_both"):
            for seed in seeds:
                for fold in folds:
                    tasks.append(("pepanchor", "full_model", split_name, fold, seed))
        # 2. Full core ablation suite on primary homology split
        for abl in CORE_ABLATIONS:
            if abl == "full_model":
                continue
            for seed in seeds:
                for fold in folds:
                    tasks.append(("pepanchor", abl, "component_protein", fold, seed))
        # 3. Runnable SOTA & shallow comparators on component_protein and exact_protein
        for split_name in ("component_protein", "exact_protein"):
            for b_model in RUNNABLE_SOTA_BASELINES:
                for seed in seeds:
                    for fold in folds:
                        tasks.append((b_model, "full_model", split_name, fold, seed))
        # 4. Random-pair leakage diagnostic
        for seed in seeds:
            tasks.append(("entity_frequency_shortcut", "full_model", "exact_random", 0, seed))
        # 5. Pre-registered negative controls on nested inner split
        for neg_abl in NEGATIVE_CONTROL_ABLATIONS:
            for seed in seeds:
                tasks.append(("pepanchor", neg_abl, "nested_inner_fold1", 0, seed))
        return tasks

    raise ValueError(f"Unsupported suite '{suite}'")


def show_status(base_dir: Path) -> None:
    log_dir = base_dir / "results" / "logs"
    status_file = log_dir / "progress_status.json"
    shard_files = sorted(log_dir.glob("progress_status_shard*.json")) if log_dir.is_dir() else []
    runs_dir = base_dir / "results" / "runs"
    completed = len(list(runs_dir.glob("*.json"))) if runs_dir.is_dir() else 0
    best_exists = (base_dir / "checkpoints" / "best.pth").is_file()
    print(f"=== PepAnchor Runner Status ===")
    print(f"Completed run JSONs : {completed}")
    print(f"checkpoints/best.pth: {'PRESENT' if best_exists else 'MISSING'}")
    shown = False
    if status_file.is_file():
        print(f"--- {status_file.name} ---")
        print(status_file.read_text(encoding="utf-8"))
        shown = True
    for sf in shard_files:
        print(f"--- {sf.name} ---")
        print(sf.read_text(encoding="utf-8"))
        shown = True
    if not shown:
        print("No progress_status*.json written yet.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PepAnchor Unified Experiment CLI.")
    parser.add_argument(
        "--mode",
        choices=["train", "test", "both", "aggregate", "status", "verify", "package"],
        default="both",
        help="Pipeline action mode.",
    )
    parser.add_argument(
        "--suite",
        choices=["auto", "single", "core", "dry-run", "full_matrix", "sota_pending", "sota_table2_full"],
        default="auto",
        help="Experiment queue selection.",
    )
    parser.add_argument("--shard-index", type=int, default=0, help="0-based worker shard index for multi-GPU parallelism.")
    parser.add_argument("--num-shards", type=int, default=1, help="Total parallel GPU worker shards (default 1).")
    parser.add_argument("--list-tasks", action="store_true", help="Print resolved task queue and exit without training.")
    parser.add_argument("--base-dir", type=str, default=".", help="Working package root directory.")
    parser.add_argument("--data-dir", type=str, default="./data", help="Relative data directory.")
    parser.add_argument("--esm-cache", type=str, default=None, help="Optional precomputed ESM-2 cache path.")
    parser.add_argument("--split", type=str, default="component_protein", help="Split name (or comma-separated).")
    parser.add_argument("--fold", type=int, default=0, help="Fold index (-1 for all 5 folds).")
    parser.add_argument("--model", type=str, default=None, help="Model name(s), comma-separated or 'all'.")
    parser.add_argument("--ablation", type=str, default=None, help="Ablation ID(s), comma-separated or 'core'/'all'.")
    parser.add_argument("--seed", type=int, default=None, help="Single random seed override.")
    parser.add_argument("--seeds", type=str, default="42,43,44", help="Comma-separated seeds for multi-seed suites.")
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs (default: 100 full, 2 dry-run).")
    parser.add_argument("--batch-size", type=int, default=None, help="Physical microbatch size.")
    parser.add_argument("--accumulation-steps", type=int, default=None, help="Gradient accumulation steps.")
    parser.add_argument("--lr", type=float, default=None, help="Learning rate (default 3e-4).")
    parser.add_argument("--weight-decay", type=float, default=None, help="AdamW weight decay (default 1e-2).")
    parser.add_argument("--warmup-epochs", type=int, default=None, help="Linear warmup epochs (default 3).")
    parser.add_argument("--patience", type=int, default=None, help="Early stopping patience (0 disables).")
    parser.add_argument("--window-readout", choices=["mil", "mean"], default=None)
    parser.add_argument(
        "--site-head",
        choices=["linear", "pointwise_k1", "local_cnn_k5", "residual_k1", "residual_k5"],
        default=None,
    )
    parser.add_argument("--site-pos-gamma", type=float, default=None)
    parser.add_argument("--matching-residual", choices=["none", "ordinary", "uot"], default=None)
    parser.add_argument("--auxiliary-weight", type=float, default=0.0, help="Auxiliary Kd weight (default 0.0).")
    parser.add_argument("--auxiliary-mode", choices=["aligned", "fixed", "projected"], default="aligned")
    parser.add_argument("--auxiliary-labels", choices=["real", "shuffled"], default="real")
    parser.add_argument("--device", type=str, default="auto", help="Compute device (auto/cuda/cpu).")
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA AMP mixed precision.")
    parser.add_argument("--dry-run", action="store_true", help="Run fast isolated 2-epoch smoke test.")
    parser.add_argument("--force-rerun", action="store_true", help="Ignore existing completed task JSONs.")
    parser.add_argument("--status", action="store_true", help="Print live progress status and exit.")
    parser.add_argument("--verify", action="store_true", help="Run integrity verification after execution.")
    parser.add_argument("--package", action="store_true", help="Bundle experiment_results_bundle.tar.gz after execution.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = Path(args.base_dir)
    run_mode = "dry-run" if args.dry_run else "full"

    if args.status or args.mode == "status":
        show_status(base_dir)
        return
    if args.mode == "aggregate":
        aggregate_results(base_dir, mode=run_mode)
        return
    if args.mode == "verify":
        rep = verify_results(base_dir, mode=run_mode)
        if not rep["passed"]:
            sys.exit(1)
        return
    if args.mode == "package":
        aggregate_results(base_dir, mode=run_mode)
        rep = verify_results(base_dir, mode=run_mode)
        if not rep["passed"]:
            sys.exit(1)
        package_results(base_dir)
        return

    # Resolve seeds & folds
    if args.seed is not None:
        seeds = [int(args.seed)]
    elif args.dry_run:
        seeds = [42]
    else:
        seeds = [int(s) for s in parse_csv_list(args.seeds)]

    folds = [0, 1, 2, 3, 4] if args.fold < 0 else [int(args.fold)]

    # Resolve explicit overrides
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

    # Resolve task list
    suite = args.suite
    if suite == "auto":
        if args.dry_run and args.model is None and args.ablation is None:
            suite = "dry-run"
        elif args.model is not None or args.ablation is not None:
            suite = "single"
        else:
            suite = "full_matrix"

    tasks: List[Tuple[str, str, str, int, int]] = []
    if suite == "single":
        models_sel = parse_csv_list(args.model) if args.model else ["pepanchor"]
        if models_sel == ["all"]:
            models_sel = ["pepanchor"] + RUNNABLE_SOTA_BASELINES
        else:
            models_sel = [canonical_model_name(m) for m in models_sel]
        abls_sel = parse_csv_list(args.ablation) if args.ablation else ["full_model"]
        if abls_sel == ["core"]:
            abls_sel = list(CORE_ABLATIONS)
        elif abls_sel == ["all"]:
            abls_sel = list(ABLATION_PRESETS.keys())
        splits_sel = parse_csv_list(args.split)
        for m in models_sel:
            if m not in NEURAL_MODEL_REGISTRY and m not in SHALLOW_MODEL_NAMES:
                raise KeyError(f"Unknown model '{m}'")
            m_abls = abls_sel if m == "pepanchor" else ["full_model"]
            for abl in m_abls:
                for sp in splits_sel:
                    for f in folds:
                        for s in seeds:
                            tasks.append((m, abl, sp, f, s))
    else:
        tasks = build_suite_tasks(suite=suite, seeds=seeds, folds=folds)

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(f"Invalid shard configuration: shard_index={args.shard_index}, num_shards={args.num_shards}")
    total_before_shard = len(tasks)
    if args.num_shards > 1:
        tasks = [t for i, t in enumerate(tasks) if i % args.num_shards == args.shard_index]

    if args.list_tasks:
        print(
            f"=== Planned PepAnchor Task Queue | suite={suite} | mode={run_mode} "
            f"| shard={args.shard_index}/{args.num_shards} | tasks={len(tasks)} (of {total_before_shard}) ==="
        )
        for idx, (m_name, abl_name, sp_name, f_idx, s_val) in enumerate(tasks, 1):
            print(f"  [{idx:02d}/{len(tasks):02d}] model={m_name:24s} | ablation={abl_name:24s} | split={sp_name:18s} | fold={f_idx} | seed={s_val}")
        return

    if args.mode in ("train", "both"):
        t_all = time.monotonic()
        total_tasks = len(tasks)
        print(
            f"=== PepAnchor Experiment Orchestrator | mode={run_mode} | suite={suite} "
            f"| tasks={total_tasks} | data_dir={args.data_dir} ===",
            flush=True,
        )
        completed_count = 0
        for idx, (m_name, abl_name, sp_name, f_idx, s_val) in enumerate(tasks, 1):
            train_experiment(
                model_name=m_name,
                ablation=abl_name,
                data_dir=args.data_dir,
                base_dir=base_dir,
                split_name=sp_name,
                fold=f_idx,
                seed=s_val,
                mode=run_mode,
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
                overrides=overrides if overrides else None,
                task_index=idx,
                total_tasks=total_tasks,
                completed_tasks=completed_count,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
            )
            completed_count += 1

        status_fname = (
            f"progress_status_shard{args.shard_index}.json"
            if args.num_shards > 1
            else "progress_status.json"
        )
        final_status = {
            "state": "completed",
            "mode": run_mode,
            "suite": suite,
            "completed_tasks": completed_count,
            "total_tasks": total_tasks,
            "total_elapsed_sec": round(time.monotonic() - t_all, 2),
            "updated_at": now_iso(),
        }
        if args.num_shards > 1:
            final_status["shard_index"] = int(args.shard_index)
            final_status["num_shards"] = int(args.num_shards)
        atomic_write_json(base_dir / "results" / "logs" / status_fname, final_status)

    if args.mode in ("test", "both"):
        aggregate_results(base_dir, mode=run_mode)

    if args.verify:
        rep = verify_results(base_dir, mode=run_mode)
        if not rep["passed"]:
            sys.exit(1)

    if args.package:
        package_results(base_dir)


if __name__ == "__main__":
    main()
