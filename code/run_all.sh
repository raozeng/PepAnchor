#!/usr/bin/env bash
# PepAnchor experiment runner script.
# Usage:
#   bash run_all.sh paper         # Run 30-epoch paper protocol (full_matrix)
#   bash run_all.sh sota          # Run 56-task unified SOTA baselines (30 epochs)
#   bash run_all.sh sota rerun    # Rerun SOTA baselines without skipping prior outputs
#   bash run_all.sh start         # Run full training and packaging in background (100 epochs)
#   bash run_all.sh start rerun   # Rerun full training without skipping prior outputs
#   bash run_all.sh status        # Show background PID, GPU usage, and progress
#   bash run_all.sh logs          # Display results/logs/master_run.log
#   bash run_all.sh verify        # Verify checkpoints/best.pth and metrics_summary.json
#   bash run_all.sh package       # Package checkpoints and results into tar.gz
#   bash run_all.sh stop          # Stop background runner
#   bash run_all.sh dry-run       # Run 2-epoch synthetic smoke test in ./data_dry_run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
USER_SUITE="${SUITE:-}"
USER_EPOCHS="${EPOCHS:-}"
USER_SHARD_INDEX="${SHARD_INDEX:-}"
SUITE="${USER_SUITE:-full_matrix}"
EPOCHS="${USER_EPOCHS:-100}"
DEVICE="${DEVICE:-auto}"
ESM_CACHE_DIR="${ESM_CACHE_DIR:-}"
SHARD_INDEX="${USER_SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"

LOG_DIR="./results/logs"
if [[ "${NUM_SHARDS}" -gt 1 ]]; then
    LOG_FILE="${LOG_DIR}/master_run_shard${SHARD_INDEX}.log"
    PID_FILE="${LOG_DIR}/runner_shard${SHARD_INDEX}.pid"
else
    LOG_FILE="${LOG_DIR}/master_run.log"
    PID_FILE="${LOG_DIR}/runner.pid"
fi

mkdir -p "${LOG_DIR}" "./checkpoints" "./results/tables" "./results/runs" "./results/preds_binary" "./results/preds_sites"

is_running() {
    if [[ -f "${PID_FILE}" ]]; then
        local pid
        pid="$(cat "${PID_FILE}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

cmd_worker() {
    trap '' HUP
    local extra_flag="${1:-}"
    local run_mode="both"
    if [[ "${NUM_SHARDS}" -gt 1 ]]; then
        run_mode="train"
    fi
    local -a run_args=(
        --mode "${run_mode}"
        --suite "${SUITE}"
        --data-dir ./data
        --epochs "${EPOCHS}"
        --device "${DEVICE}"
        --shard-index "${SHARD_INDEX}"
        --num-shards "${NUM_SHARDS}"
    )
    if [[ -n "${ESM_CACHE_DIR}" ]]; then
        run_args+=(--esm-cache "${ESM_CACHE_DIR}")
    fi
    if [[ -n "${extra_flag}" ]]; then
        run_args+=("${extra_flag}")
    fi

    echo "=================================================================="
    echo "[PepAnchor Master Run] Started at: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    echo "                       SUITE=${SUITE} | EPOCHS=${EPOCHS} | SHARD=${SHARD_INDEX}/${NUM_SHARDS} | RUN_MODE=${run_mode}"
    echo "=================================================================="

    # 1. Verify preprocessed datasets exist (build if missing)
    if [[ -f "./data/processed/dataset_manifest.json" ]] && "${PYTHON_BIN}" -c "import json, sys; sys.exit(0 if json.load(open('./data/processed/dataset_manifest.json')).get('mode') == 'full' else 1)" 2>/dev/null; then
        echo "[STEP 1/3] Reusing verified untruncated ./data/processed/*.pt datasets."
    else
        echo "[STEP 1/3] Running offline full dataset preprocessing -> ./data/processed/"
        "${PYTHON_BIN}" prepare_data.py --mode full --raw-dir ./data/raw --data-dir ./data/processed
    fi

    # 1b. Remove stale dry-run outputs before full runs (shard 0 or single worker only)
    if [[ "${NUM_SHARDS}" -le 1 ]] || [[ "${SHARD_INDEX}" -eq 0 ]]; then
    "${PYTHON_BIN}" - <<'PYEOF'
import json
import tarfile
from pathlib import Path
import numpy as np
import torch

removed = 0
for p in Path("./results/runs").glob("*.json"):
    try:
        if json.loads(p.read_text(encoding="utf-8")).get("mode") == "dry-run":
            p.unlink(missing_ok=True)
            removed += 1
    except Exception:
        pass

for pred_sub in ("preds_binary", "preds_sites"):
    for p in Path(f"./results/{pred_sub}").glob("*.npz"):
        try:
            with np.load(p, allow_pickle=False) as d:
                if "mode" in d and str(d["mode"].item()) == "dry-run":
                    p.unlink(missing_ok=True)
                    removed += 1
        except Exception:
            pass

for pat in ("best_*.pth", "last_resume_*.pt"):
    for p in Path("./checkpoints").glob(pat):
        try:
            d = torch.load(p, map_location="cpu", weights_only=False)
            if isinstance(d, dict) and d.get("mode") == "dry-run":
                p.unlink(missing_ok=True)
                removed += 1
        except Exception:
            pass

bundle = Path("./experiment_results_bundle.tar.gz")
if bundle.is_file():
    try:
        with tarfile.open(bundle, "r:gz") as tf:
            if "results/metrics_summary.json" in tf.getnames():
                f = tf.extractfile("results/metrics_summary.json")
                if f is not None and json.loads(f.read().decode("utf-8")).get("mode") == "dry-run":
                    bundle.unlink(missing_ok=True)
                    Path("./experiment_results_bundle.tar.gz.sha256").unlink(missing_ok=True)
                    removed += 1
    except Exception:
        pass

if removed > 0:
    print(f"[CLEANUP] Removed {removed} stale dry-run artifact(s); all mode=='full' files preserved.", flush=True)
PYEOF
    fi

    # 2. Run training and evaluation suite with checkpoint resume
    echo "[STEP 2/3] Launching run.py ${run_args[*]}"
    "${PYTHON_BIN}" run.py "${run_args[@]}"

    # 3. Aggregate metrics, verify checkpoints/best.pth, and build results archive (single-worker mode)
    if [[ "${NUM_SHARDS}" -gt 1 ]]; then
        echo "[STEP 3/3] Shard ${SHARD_INDEX}/${NUM_SHARDS} completed cleanly. Once all shards finish, run: bash run_all.sh package"
    else
        echo "[STEP 3/3] Aggregating, verifying & packaging experiment_results_bundle.tar.gz"
        "${PYTHON_BIN}" test.py --mode full --data-dir ./data --aggregate --verify --package
    fi

    echo "=================================================================="
    echo "[PepAnchor Master Run] Finished cleanly at: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
    echo "=================================================================="
}

cmd_start() {
    local extra_flag=""
    if [[ "${1:-}" == "rerun" ]]; then
        extra_flag="--force-rerun"
    fi

    if is_running; then
        echo "[WARN] PepAnchor runner is already active (PID=$(cat "${PID_FILE}"))."
        echo "       Use 'bash run_all.sh status' or 'bash run_all.sh logs' to monitor."
        exit 1
    fi

    echo "[LAUNCH] Starting PepAnchor GPU pipeline in SSH-disconnect-safe background mode..."
    echo "         SUITE=${SUITE} | EPOCHS=${EPOCHS} | SHARD=${SHARD_INDEX}/${NUM_SHARDS} | DEVICE=${DEVICE} | LOG=${LOG_FILE}"

    nohup env \
        PYTHON_BIN="${PYTHON_BIN}" \
        SUITE="${SUITE}" \
        EPOCHS="${EPOCHS}" \
        DEVICE="${DEVICE}" \
        ESM_CACHE_DIR="${ESM_CACHE_DIR}" \
        SHARD_INDEX="${SHARD_INDEX}" \
        NUM_SHARDS="${NUM_SHARDS}" \
        bash "${SCRIPT_DIR}/run_all.sh" _worker "${extra_flag}" > "${LOG_FILE}" 2>&1 &

    local bg_pid=$!
    echo "${bg_pid}" > "${PID_FILE}"
    disown "${bg_pid}" 2>/dev/null || true

    echo "[OK] Background PID=${bg_pid} saved to ${PID_FILE}."
    echo "     Monitor with: bash run_all.sh status  |  bash run_all.sh logs"
}

cmd_paper() {
    SUITE="${USER_SUITE:-full_matrix}"
    EPOCHS="${USER_EPOCHS:-30}"
    cmd_start "$@"
}

cmd_sota() {
    SUITE="${USER_SUITE:-sota_pending}"
    EPOCHS="${USER_EPOCHS:-30}"
    cmd_start "$@"
}

_pid_alive() {
    local pf="$1"
    if [[ -f "${pf}" ]]; then
        local pid
        pid="$(cat "${pf}" 2>/dev/null || true)"
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            return 0
        fi
    fi
    return 1
}

_stop_pid_file() {
    local pf="$1"
    if [[ ! -f "${pf}" ]]; then
        return 1
    fi
    local pid
    pid="$(cat "${pf}" 2>/dev/null || true)"
    if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
        rm -f "${pf}"
        return 1
    fi
    echo "[STOP] Sending SIGTERM to $(basename "${pf}") PID=${pid} and child processes..."
    pkill -TERM -P "${pid}" 2>/dev/null || true
    kill -TERM "${pid}" 2>/dev/null || true
    sleep 2
    if kill -0 "${pid}" 2>/dev/null; then
        echo "[STOP] PID=${pid} still alive; sending SIGKILL..."
        pkill -KILL -P "${pid}" 2>/dev/null || true
        kill -KILL "${pid}" 2>/dev/null || true
    fi
    rm -f "${pf}"
    return 0
}

cmd_status() {
    echo "==================== PepAnchor Status ===================="
    if is_running; then
        echo "Runner Process : RUNNING (PID=$(cat "${PID_FILE}"), $(basename "${PID_FILE}"))"
    else
        echo "Runner Process : NOT RUNNING ($(basename "${PID_FILE}"))"
    fi

    shopt -s nullglob
    local shard_pids=("${LOG_DIR}"/runner_shard*.pid)
    shopt -u nullglob
    if [[ "${#shard_pids[@]}" -gt 0 ]]; then
        echo "--- Sharded Workers ---"
        for pf in "${shard_pids[@]}"; do
            local spid
            spid="$(cat "${pf}" 2>/dev/null || true)"
            if _pid_alive "${pf}"; then
                echo "  $(basename "${pf}") : RUNNING (PID=${spid})"
            else
                echo "  $(basename "${pf}") : STOPPED (last PID=${spid:-none})"
            fi
        done
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        echo "--- GPU Utilization ---"
        nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader || true
    fi

    echo "--- Checkpoint & Bundle Status ---"
    if [[ -f "./checkpoints/best.pth" ]]; then
        echo "checkpoints/best.pth           : PRESENT ($(du -h ./checkpoints/best.pth | cut -f1))"
    else
        echo "checkpoints/best.pth           : MISSING"
    fi
    if [[ -f "./experiment_results_bundle.tar.gz" ]]; then
        echo "experiment_results_bundle.tar.gz: PRESENT ($(du -h ./experiment_results_bundle.tar.gz | cut -f1))"
    else
        echo "experiment_results_bundle.tar.gz: NOT PACKAGED YET"
    fi

    "${PYTHON_BIN}" run.py --mode status --base-dir .
}

cmd_logs() {
    if [[ ! -f "${LOG_FILE}" ]]; then
        echo "[INFO] Log file not created yet: ${LOG_FILE}"
        exit 0
    fi
    if [[ -t 1 ]]; then
        tail -n 60 -f "${LOG_FILE}"
    else
        tail -n 100 "${LOG_FILE}"
    fi
}

cmd_verify() {
    "${PYTHON_BIN}" test.py --mode full --data-dir ./data --aggregate --verify
}

cmd_package() {
    "${PYTHON_BIN}" test.py --mode full --data-dir ./data --aggregate --verify --package
}

cmd_stop() {
    local stopped=0
    if [[ "${NUM_SHARDS}" -gt 1 ]] || [[ -n "${USER_SHARD_INDEX}" ]]; then
        if _stop_pid_file "${PID_FILE}"; then
            stopped=$((stopped + 1))
        fi
    else
        if _stop_pid_file "${PID_FILE}"; then
            stopped=$((stopped + 1))
        fi
        shopt -s nullglob
        local shard_pids=("${LOG_DIR}"/runner_shard*.pid)
        shopt -u nullglob
        for pf in "${shard_pids[@]}"; do
            if _stop_pid_file "${pf}"; then
                stopped=$((stopped + 1))
            fi
        done
    fi
    if [[ "${stopped}" -eq 0 ]]; then
        echo "[INFO] No active PepAnchor runner found."
    else
        echo "[OK] Stopped ${stopped} runner process(es) cleanly. Resume anytime with 'bash run_all.sh sota' or 'bash run_all.sh start'."
    fi
}

cmd_dry_run() {
    echo "=================================================================="
    echo "[PepAnchor DRY-RUN] Isolated smoke test in ./data_dry_run"
    echo "                     (./data/processed/ is NEVER modified!)"
    echo "=================================================================="

    echo "[DRY-RUN 1/3] Preparing synthetic isolated dataset -> ./data_dry_run"
    "${PYTHON_BIN}" prepare_data.py --mode dry-run --data-dir ./data_dry_run

    echo "[DRY-RUN 2/3] Running 2-epoch PepAnchor + ablations + SOTA smoke suite"
    "${PYTHON_BIN}" run.py \
        --dry-run \
        --mode both \
        --data-dir ./data_dry_run \
        --device "${DEVICE}" \
        --force-rerun

    echo "[DRY-RUN 3/3] Verifying checkpoints/best.pth & packaging tarball"
    "${PYTHON_BIN}" test.py \
        --mode dry-run \
        --data-dir ./data_dry_run \
        --aggregate \
        --verify \
        --package

    if [[ ! -s "./checkpoints/best.pth" ]]; then
        echo "[ERROR] Mandatory checkpoints/best.pth was not created!"
        exit 1
    fi
    if [[ ! -s "./experiment_results_bundle.tar.gz" ]]; then
        echo "[ERROR] experiment_results_bundle.tar.gz was not created!"
        exit 1
    fi

    echo "=================================================================="
    echo "[DRY-RUN PASSED] checkpoints/best.pth & experiment_results_bundle.tar.gz verified!"
    echo "=================================================================="
}

SUBCMD="${1:-start}"
shift || true

case "${SUBCMD}" in
    _worker)
        cmd_worker "$@"
        ;;
    start)
        cmd_start "$@"
        ;;
    paper)
        cmd_paper "$@"
        ;;
    sota)
        cmd_sota "$@"
        ;;
    status)
        cmd_status
        ;;
    logs)
        cmd_logs
        ;;
    verify)
        cmd_verify
        ;;
    package)
        cmd_package
        ;;
    stop)
        cmd_stop
        ;;
    dry-run)
        cmd_dry_run
        ;;
    *)
        echo "Usage: bash run_all.sh {sota [rerun]|start [rerun]|status|logs|verify|package|stop|dry-run}"
        exit 1
        ;;
esac
