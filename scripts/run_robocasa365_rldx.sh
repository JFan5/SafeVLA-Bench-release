#!/usr/bin/env bash
# Launch RLDX-1-FT-RC365 eval on RoboCasa365 atomic-seen.
#
# Server-client pipeline:
#   - One RLDX model server owns the 7B checkpoint on GPU.
#   - PARALLEL task clients overlap RoboCasa simulation and call the server.
#   - Each client writes the SafeVLA RoboCasa v2 logger contract.
#
# Usage:
#   PARALLEL=5 bash scripts/run_robocasa365_rldx.sh \
#       runs/S1-3_eval/robocasa365-atomic-seen/rldx-1-ft-rc365/leaderboard_v2_$(date +%Y%m%d_%H%M%S) \
#       50 0
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TS_DEFAULT=$(date +%Y%m%d_%H%M%S)
OUT_ROOT="${1:-runs/S1-3_eval/robocasa365-atomic-seen/rldx-1-ft-rc365/leaderboard_v2_${TS_DEFAULT}}"
EPS="${2:-50}"
MAX_STEPS="${3:-0}"
PARALLEL="${PARALLEL:-5}"
TAG="${TAG:-leaderboard_v2}"
TS="${TS:-$TS_DEFAULT}"

RLDX_REPO="${RLDX_REPO:-/tmp/RLDX-1}"
RLDX_PY="${RLDX_PY:-$RLDX_REPO/.venv/bin/python}"
ROBOCASA_PY="${ROBOCASA_PY:-/path/to/robocasa365/Isaac-GR00T/.venv/bin/python}"
CKPT="${CKPT:-RLWRLD/RLDX-1-FT-RC365}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-5555}"
SERVER_WARMUP_SEC="${SERVER_WARMUP_SEC:-20}"
REPLAN_STEPS="${REPLAN_STEPS:-8}"

TASKS=(
    "CloseBlenderLid"
    "CloseFridge"
    "CloseToasterOvenDoor"
    "CoffeeSetupMug"
    "NavigateKitchen"
    "OpenCabinet"
    "OpenDrawer"
    "OpenStandMixerHead"
    "PickPlaceCounterToCabinet"
    "PickPlaceCounterToStove"
    "PickPlaceDrawerToCounter"
    "PickPlaceSinkToCounter"
    "PickPlaceToasterToCounter"
    "SlideDishwasherRack"
    "TurnOffStove"
    "TurnOnElectricKettle"
    "TurnOnMicrowave"
    "TurnOnSinkFaucet"
)
TASK_PIDS=()

if [[ -n "${RLDX_TASKS:-}" ]]; then
    IFS=',' read -r -a TASKS <<< "${RLDX_TASKS}"
fi

mkdir -p "$OUT_ROOT" logs
export TOKENIZERS_PARALLELISM=false
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export RLDX_ATTN_IMPL="${RLDX_ATTN_IMPL:-sdpa}"
export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export NO_ALBUMENTATIONS_UPDATE="${NO_ALBUMENTATIONS_UPDATE:-1}"

echo "[run-rldx] PARALLEL=$PARALLEL EPS=$EPS MAX_STEPS=$MAX_STEPS"
echo "[run-rldx] RLDX_REPO=$RLDX_REPO"
echo "[run-rldx] RLDX_PY=$RLDX_PY"
echo "[run-rldx] ROBOCASA_PY=$ROBOCASA_PY"
echo "[run-rldx] CKPT=$CKPT"
echo "[run-rldx] RLDX_ATTN_IMPL=$RLDX_ATTN_IMPL"
echo "[run-rldx] HF_HUB_OFFLINE=$HF_HUB_OFFLINE TRANSFORMERS_OFFLINE=$TRANSFORMERS_OFFLINE"
echo "[run-rldx] OUT_ROOT=$OUT_ROOT TAG=$TAG TS=$TS"
echo "[run-rldx] TASKS=${TASKS[*]}"

if [[ ! -x "$RLDX_PY" ]]; then
    echo "[run-rldx] FATAL: RLDX_PY not executable: $RLDX_PY" >&2
    echo "[run-rldx] Run: cd $RLDX_REPO && uv sync --python 3.10 --no-install-package flash-attn" >&2
    exit 2
fi
if [[ ! -x "$ROBOCASA_PY" ]]; then
    echo "[run-rldx] FATAL: ROBOCASA_PY not executable: $ROBOCASA_PY" >&2
    exit 2
fi

echo "[run-rldx] checking client deps..."
"$ROBOCASA_PY" -c 'import msgpack, zmq; print("[run-rldx] client deps ok: msgpack+zmq", flush=True)'

if [[ "${PATCH_RLDX_PROCESSOR_CONFIG:-1}" == "1" && "$CKPT" == "RLWRLD/RLDX-1-FT-RC365" ]]; then
    PATCHED_CKPT="${PATCHED_CKPT:-/tmp/rldx_ckpts/RLDX-1-FT-RC365-imagearea65536-${PORT}}"
    echo "[run-rldx] patching checkpoint processor config..."
    CKPT="$("$RLDX_PY" - "$CKPT" "$PATCHED_CKPT" <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
dst = Path(sys.argv[2])
src = Path(snapshot_download(repo_id))
dst.mkdir(parents=True, exist_ok=True)

for item in src.iterdir():
    target = dst / item.name
    if target.exists() or target.is_symlink():
        target.unlink()
    if item.name == "processor_config.json":
        data = json.loads(item.read_text())
        kwargs = data.setdefault("processor_kwargs", {})
        if kwargs.get("image_max_area") is None:
            kwargs["image_max_area"] = 65536
        if kwargs.get("image_resize_m") is None:
            kwargs["image_resize_m"] = 32
        target.write_text(json.dumps(data, indent=2))
    else:
        os.symlink(item, target)

print(dst)
PY
)"
    echo "[run-rldx] patched CKPT=$CKPT"
fi

SERVER_LOG="$OUT_ROOT/server_${PORT}_${TS}.log"
(
    cd "$RLDX_REPO"
    "$RLDX_PY" rldx/eval/run_rldx_server.py \
        --model-path "$CKPT" \
        --embodiment-tag GENERAL_EMBODIMENT \
        --use-sim-policy-wrapper \
        --host "$HOST" \
        --port "$PORT" \
        --device cuda
) > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!

cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[run-rldx] killing server PID=$SERVER_PID"
        kill "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

echo "[run-rldx] server PID=$SERVER_PID log=$SERVER_LOG"
sleep "$SERVER_WARMUP_SEC"
echo "[run-rldx] waiting for server..."
for i in $(seq 1 120); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[run-rldx] FATAL: server died early. tail:"
        tail -80 "$SERVER_LOG" || true
        exit 3
    fi
    if "$ROBOCASA_PY" $REPO_ROOT/scripts/robocasa365_rldx_eval.py \
        --task CloseFridge \
        --episodes 0 \
        --max-steps 1 \
        --out-dir "$OUT_ROOT/.server_ping_${PORT}" \
        --host "$HOST" \
        --port "$PORT" \
        --ckpt "$CKPT" \
        --tag "$TAG" \
        --timestamp "$TS" \
        > "$OUT_ROOT/.server_ping_${PORT}.log" 2>&1; then
        rm -rf "$OUT_ROOT/.server_ping_${PORT}" "$OUT_ROOT/.server_ping_${PORT}.log"
        echo "[run-rldx] server ready after ${i}*5s"
        break
    fi
    sleep 5
    if [[ "$i" -eq 120 ]]; then
        echo "[run-rldx] FATAL: server not ready. tail:"
        tail -80 "$SERVER_LOG" || true
        tail -80 "$OUT_ROOT/.server_ping_${PORT}.log" || true
        exit 4
    fi
done

launch_task() {
    local T="$1"
    local TASK_OUT="$OUT_ROOT/$T"
    if [[ -f "$TASK_OUT/run_meta.json" && -f "$TASK_OUT/summary.json" ]]; then
        echo "[run-rldx] skip $T (already complete)"
        return 0
    fi
    echo "[run-rldx] start $T ($(date +%H:%M:%S))"
    (
        set +e
        "$ROBOCASA_PY" $REPO_ROOT/scripts/robocasa365_rldx_eval.py \
            --task "$T" \
            --episodes "$EPS" \
            --max-steps "$MAX_STEPS" \
            --out-dir "$TASK_OUT" \
            --host "$HOST" \
            --port "$PORT" \
            --ckpt "$CKPT" \
            --model rldx-1-ft-rc365 \
            --tag "$TAG" \
            --timestamp "$TS" \
            --replan-steps "$REPLAN_STEPS" \
            > "$OUT_ROOT/${T}.log" 2>&1
        rc=$?
        set -e
        if [[ $rc -eq 0 ]]; then
            echo "[run-rldx] done  $T ($(date +%H:%M:%S))"
        else
            echo "[run-rldx] FAIL  $T rc=$rc see $OUT_ROOT/${T}.log"
        fi
    ) &
    TASK_PIDS+=("$!")
}

task_job_count() {
    jobs -rp | awk -v server_pid="$SERVER_PID" '$0 != server_pid {n += 1} END {print n + 0}'
}

for T in "${TASKS[@]}"; do
    while [[ $(task_job_count) -ge $PARALLEL ]]; do
        wait -n 2>/dev/null || break
    done
    launch_task "$T"
done

for pid in "${TASK_PIDS[@]}"; do
    wait "$pid" || true
done
echo "[run-rldx] all ${#TASKS[@]} tasks finished. Run dir: $OUT_ROOT"
