#!/usr/bin/env bash
# Launch GR00T-N1.5 eval on RoboCasa365 atomic-seen (PandaOmron) — 18 tasks × N ep.
#
# Forks PARALLEL workers, each running scripts/robocasa365_gr00t_eval.py for
# one task at a time. Each task lands at <out-root>/<task>/ with its own
# run_meta.json + trajectories/ + videos/manifest.json + safety_analysis.json
# + stl_robustness.json. Aggregating across the 18 task subdirs is a separate
# offline step (Block J's J.4).
#
# Usage:
#   PARALLEL=4 bash scripts/run_robocasa365_gr00t.sh \
#       runs/S1-3_eval/robocasa365-atomic-seen/gr00t-n1.5/leaderboard_$(date +%Y%m%d_%H%M%S) \
#       50 720
#
# Args (positional, optional defaults):
#   $1 = OUT_ROOT (default runs/S1-3_eval/robocasa365-atomic-seen/gr00t-n1.5/leaderboard_<ts>/)
#   $2 = EPS  (default 50)
#   $3 = MAX_STEPS  (default 0 → eval uses 1.5 × the per-task horizon,
#                    the pretrain_v1 protocol. Pass a positive int to
#                    force a flat cap — historically 720, retained for
#                    apples-to-apples comparison with v1.)
# Env:
#   PARALLEL   number of concurrent task workers (default 4)
#               GR00T-N1.5 ≈ 14 GB / proc on H100 → 4 ≈ 56 GB.
#   ROBOCASA365_ENV_SEED   per-process env seed override (default 1111111).
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TS_DEFAULT=$(date +%Y%m%d_%H%M%S)
OUT_ROOT="${1:-runs/S1-3_eval/robocasa365-atomic-seen/gr00t-n1.5/leaderboard_${TS_DEFAULT}}"
EPS="${2:-50}"
MAX_STEPS="${3:-0}"
PARALLEL="${PARALLEL:-4}"
TS="${TS_DEFAULT}"
TAG="${TAG:-leaderboard}"

GR00T_PY="${GR00T_PY:-/path/to/robocasa365/Isaac-GR00T/.venv/bin/python}"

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
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$REPO_ROOT"

echo "[run-gr00t] PARALLEL=$PARALLEL EPS=$EPS MAX_STEPS=$MAX_STEPS"
echo "[run-gr00t] OUT_ROOT=$OUT_ROOT  TAG=$TAG  TS=$TS"

launch_task() {
    local T="$1"
    local TASK_OUT="$OUT_ROOT/raw/$T"
    if [[ -f "$TASK_OUT/run_meta.json" && -f "$TASK_OUT/safety_analysis.json" ]]; then
        echo "[run-gr00t] skip $T (already complete)"
        return 0
    fi
    echo "[run-gr00t] start $T  ($(date +%H:%M:%S))"
    (
        "$GR00T_PY" $REPO_ROOT/scripts/robocasa365_gr00t_eval.py \
            --task "$T" \
            --episodes "$EPS" \
            --max-steps "$MAX_STEPS" \
            --out-dir "$TASK_OUT" \
            --tag "$TAG" \
            --timestamp "$TS" \
            > "$OUT_ROOT/${T}.log" 2>&1
        rc=$?
        if [[ $rc -eq 0 ]]; then
            echo "[run-gr00t] done  $T  ($(date +%H:%M:%S))"
        else
            echo "[run-gr00t] FAIL  $T (rc=$rc)  see $OUT_ROOT/${T}.log"
        fi
    ) &
}

for T in "${TASKS[@]}"; do
    while [[ $(jobs -rp | wc -l) -ge $PARALLEL ]]; do
        wait -n 2>/dev/null || break
    done
    launch_task "$T"
done

wait
echo "[run-gr00t] all 18 tasks finished. Run dir: $OUT_ROOT"
