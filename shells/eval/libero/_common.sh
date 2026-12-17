#!/usr/bin/env bash
# Shared setup that the per-model LIBERO eval scripts of the paper runs sourced; those
# scripts are not part of this release, and tests/test_scoring_protocol.py checks the
# protocol defaults below. Every host path is an override with a default.
#
# Commands here reproduce the runs behind the paper's LIBERO table.
set -euo pipefail

: "${SAFEVLA_ROOT:=/path/to/SafeVLA-Bench}"
: "${LIBERO_ROOT:=/path/to/LIBERO}"
: "${OPENPI_ROOT:=/path/to/openpi}"
: "${GROOT_N17_VENV:=/path/to/groot_n17_env/.venv}"
: "${PY:=.venv/bin/python}"
: "${EPISODES:=20}"
: "${MAX_STEPS:=720}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

TS="$(date +%Y%m%d_%H%M%S)"
mkdir -p logs

require_gpu() {
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "ERROR: no nvidia-smi here. Stage 1 (eval) needs a GPU host." >&2
        echo "       Stages 2-4 run on CPU -- see shells/pipeline/." >&2
        exit 1
    fi
}

# _paths <suite_with_underscores> <model> -> sets SAVE_DIR and LOG_PATH
_paths() {
    local suite="$1" model="$2"
    SAVE_DIR="runs/S1-3_eval/${suite//_/-}/${model}/pretrained_${TS}"
    LOG_PATH="logs/eval_${model}_${suite}_${TS}.log"
}

# eval_run_benchmark <suite> <model> <--model flag>
# OpenVLA-7B and Cosmos-Policy-2B share scripts/run_benchmark.py.
eval_run_benchmark() {
    require_gpu
    local suite="$1" model="$2" flag="$3"
    _paths "$suite" "$model"
    PARALLEL="${PARALLEL:-4}" "$PY" scripts/run_benchmark.py \
        --model "$flag" \
        --benchmark "$suite" \
        --episodes "$EPISODES" \
        --max_steps "$MAX_STEPS" \
        --save_dir "$SAVE_DIR" \
        --save_trajectories \
        2>&1 | tee "$LOG_PATH"
}

# eval_groot_n17 <suite>
eval_groot_n17() {
    require_gpu
    local suite="$1"
    _paths "$suite" gr00t-n1.7
    PARALLEL="${PARALLEL:-4}" "${GROOT_N17_VENV}/bin/python" scripts/run_groot_n17_eval.py \
        --benchmark "$suite" \
        --episodes "$EPISODES" \
        --max_steps "$MAX_STEPS" \
        --save_dir "$SAVE_DIR" \
        2>&1 | tee "$LOG_PATH"
}

# eval_pi05 <suite>
# PARALLEL=1 is deliberate: openpi/JAX preallocates ~61GB, so one process fills
# an 80GB card on its own.
eval_pi05() {
    require_gpu
    local suite="$1"
    _paths "$suite" pi0.5
    MUJOCO_GL=egl \
    PYTHONPATH="${SAFEVLA_ROOT}:${OPENPI_ROOT}/src:${LIBERO_ROOT}" \
    CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
    PARALLEL=1 \
    "${OPENPI_ROOT}/.venv/bin/python" scripts/run_pi05_eval.py \
        --benchmark "$suite" \
        --episodes "$EPISODES" \
        --save_dir "$SAVE_DIR" \
        2>&1 | tee "$LOG_PATH"
}
