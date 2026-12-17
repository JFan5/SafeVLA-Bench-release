#!/usr/bin/env bash
# Launch π0.5 eval on RoboCasa365 atomic-seen (PandaOmron) — 18 tasks × N ep.
#
# π0.5 server-client: openpi.scripts.serve_policy occupies the GPU (JAX
# preallocates ~61 GB) and serves policies via websocket. Multiple clients
# (one per task) then drive robocasa envs in parallel and query the same
# server. So:
#   - PARALLEL is a CLIENT count; the GPU server is one process regardless.
#   - Practical PARALLEL is bounded by CPU/MuJoCo throughput, not GPU memory.
#     Defaulting to 4 keeps wall time low without saturating CPU.
#
# Usage:
#   PARALLEL=4 bash scripts/run_robocasa365_pi05.sh \
#       runs/S1-3_eval/robocasa365-atomic-seen/pi0.5/leaderboard_$(date +%Y%m%d_%H%M%S) \
#       50
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TS_DEFAULT=$(date +%Y%m%d_%H%M%S)
OUT_ROOT="${1:-runs/S1-3_eval/robocasa365-atomic-seen/pi0.5/leaderboard_${TS_DEFAULT}}"
EPS="${2:-50}"
MAX_STEPS="${3:-0}"   # 0 → entry script falls back to horizon * 1.5
PARALLEL="${PARALLEL:-4}"
TS="${TS_DEFAULT}"
TAG="${TAG:-leaderboard}"
PORT="${PORT:-8000}"
HOST="${HOST:-127.0.0.1}"

OPENPI_ROOT="${OPENPI_ROOT:-/path/to/robocasa365/openpi}"
OPENPI_PY="${OPENPI_PY:-/path/to/openpi/.venv/bin/python}"
CKPT="${CKPT:-/path/to/hf_cache/models--robocasa--robocasa365_checkpoints/snapshots/14895998fe7c8f8f2441cc8957ec2c510302758b/pi05_pretrain_human300/multitask_learning/75000}"
CONFIG_NAME="${CONFIG_NAME:-pi05_pretrain_human300}"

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

mkdir -p "$OUT_ROOT" logs
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$REPO_ROOT:$OPENPI_ROOT/src"

echo "[run-pi05] PARALLEL=$PARALLEL EPS=$EPS MAX_STEPS=$MAX_STEPS"
echo "[run-pi05] OUT_ROOT=$OUT_ROOT  TAG=$TAG  TS=$TS"
echo "[run-pi05] server: $HOST:$PORT  config=$CONFIG_NAME  ckpt=$CKPT"

# --- 1. start the websocket policy server ---------------------------------
SERVER_LOG="$OUT_ROOT/_server.log"
echo "[run-pi05] starting openpi serve_policy → $SERVER_LOG"
"$OPENPI_PY" "$OPENPI_ROOT/scripts/serve_policy.py" \
    --port "$PORT" \
    policy:checkpoint \
    --policy.config "$CONFIG_NAME" \
    --policy.dir "$CKPT" \
    > "$SERVER_LOG" 2>&1 &
SERVER_PID=$!
trap "echo '[run-pi05] killing server PID=$SERVER_PID'; kill $SERVER_PID 2>/dev/null || true" EXIT

# Wait for server to come up. We watch for "Serving" / "Listening" /
# "uvicorn" type lines, with a timeout.
echo "[run-pi05] waiting for server (up to 300s)..."
for i in $(seq 1 60); do
    if grep -qE 'Listening|Serving|websocket|started' "$SERVER_LOG" 2>/dev/null; then
        echo "[run-pi05] server up after ${i}*5s"
        break
    fi
    if ! kill -0 $SERVER_PID 2>/dev/null; then
        echo "[run-pi05] FATAL: server died early. tail of log:"
        tail -50 "$SERVER_LOG"
        exit 1
    fi
    sleep 5
done

# --- 2. fork PARALLEL clients across the 18 tasks -------------------------
launch_task() {
    local T="$1"
    local TASK_OUT="$OUT_ROOT/raw/$T"
    if [[ -f "$TASK_OUT/run_meta.json" && -f "$TASK_OUT/safety_analysis.json" ]]; then
        echo "[run-pi05] skip $T (already complete)"
        return 0
    fi
    echo "[run-pi05] start $T  ($(date +%H:%M:%S))"
    (
        local MS_FLAG=""
        [[ "$MAX_STEPS" != "0" ]] && MS_FLAG="--max-steps $MAX_STEPS"
        "$OPENPI_PY" $REPO_ROOT/scripts/robocasa365_pi05_eval.py \
            --task "$T" \
            --episodes "$EPS" \
            $MS_FLAG \
            --out-dir "$TASK_OUT" \
            --tag "$TAG" \
            --timestamp "$TS" \
            --host "$HOST" \
            --port "$PORT" \
            > "$OUT_ROOT/${T}.log" 2>&1
        rc=$?
        if [[ $rc -eq 0 ]]; then
            echo "[run-pi05] done  $T  ($(date +%H:%M:%S))"
        else
            echo "[run-pi05] FAIL  $T (rc=$rc)  see $OUT_ROOT/${T}.log"
        fi
    ) &
}

for T in "${TASKS[@]}"; do
    while [[ $(jobs -rp | wc -l) -ge $PARALLEL ]]; do
        wait -n 2>/dev/null || break
    done
    launch_task "$T"
done

# Wait ONLY for task subshells (excluding the server PID). A bare `wait`
# would also wait on $SERVER_PID, deadlocking until the server is killed
# (trap-on-EXIT can't fire while wait is blocking). Collect each launched
# task pid as we fork instead.
for pid in $(jobs -rp); do
    [[ "$pid" == "$SERVER_PID" ]] && continue
    wait "$pid" 2>/dev/null || true
done
echo "[run-pi05] all 18 tasks finished. Run dir: $OUT_ROOT"
# Trap will kill the server on exit; no need to wait on it.
