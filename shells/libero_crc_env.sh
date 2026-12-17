#!/bin/bash
# Shared runtime environment for LIBERO evaluations on the Notre Dame CRC (SGE).
#
# Modelled on shells/robocasa365_crc_env.sh, with two deliberate differences:
#   1. CRC_RUNTIME_ROOT points at /path/to/libero-models, NOT
#      robocasa365-models -- that tree is frozen for the RoboCasa-365 evaluation
#      and must never be written to from here.
#   2. HOME is redirected into libero-models/user-home for the same reason
#      (LIBERO's libero/libero/__init__.py writes ~/.libero/config.yaml on first
#      import, and prompts on stdin if it is missing -- see LIBERO_CONFIG_PATH
#      below, which we pre-seed so that never happens inside a batch job).
#
# The HF / uv / torch caches stay at the shared /path/to/storage/.cache so we
# reuse already-downloaded weights.
export CRC_STORAGE_ROOT="${CRC_STORAGE_ROOT:-/path/to/storage}"
export CRC_RUNTIME_ROOT="$CRC_STORAGE_ROOT/libero-models"
export HOME="$CRC_RUNTIME_ROOT/user-home"
export XDG_CACHE_HOME="$CRC_STORAGE_ROOT/.cache"
# PRIVATE uv cache. The shared /path/to/storage/.cache/uv is a hard
# serialisation point: uv takes an exclusive lock over it, and on 2026-09-19 a
# parallel pi0 strand's `uv sync` blocked this strand's `uv pip install` in
# futex_do_wait for >20 minutes with zero bytes of progress. Model weights
# still share HF_HOME below -- only the uv wheel cache is split.
export UV_CACHE_DIR="$CRC_RUNTIME_ROOT/uv-cache-gr00t-n16"
export UV_PYTHON_INSTALL_DIR="$XDG_CACHE_HOME/uv-python"
export UV_LINK_MODE=copy
export HF_HOME="$XDG_CACHE_HOME/hugging_face"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_MODULES_CACHE="$HF_HOME/modules"
export TORCH_HOME="$XDG_CACHE_HOME/torch"
export TORCH_EXTENSIONS_DIR="$TORCH_HOME/extensions"
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/nvidia"
export MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export TMPDIR="$XDG_CACHE_HOME/tmp"
export PATH="/path/to/home/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1

# --- LIBERO layout -----------------------------------------------------------
export LIBERO_ROOT="$CRC_RUNTIME_ROOT/LIBERO"
export GR00T_SOURCE_ROOT="$CRC_RUNTIME_ROOT/Isaac-GR00T"
export LIBERO_VENV="$CRC_RUNTIME_ROOT/gr00t-n16-libero-env"
# LIBERO reads <LIBERO_CONFIG_PATH>/config.yaml and PROMPTS ON STDIN if absent.
# install_libero_gr00t_n16_env.sh pre-writes it; a batch job must never create it.
export LIBERO_CONFIG_PATH="$CRC_RUNTIME_ROOT/libero-config-gr00t-n16"

# --- Offscreen rendering -----------------------------------------------------
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl

# Per-process GPU memory on a 24 GB A10 forces PARALLEL=1 for a 3B GR00T policy.
# Throughput comes from one single-GPU SGE job per LIBERO suite, not from
# forking inside a job.
export PARALLEL="${PARALLEL:-1}"

if [[ "${ENVIRONMENT:-}" == BATCH && ( -n "${SGE_HGR_gpu_card:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ) ]]; then
    if [[ "${SGE_HGR_gpu_card:-}" =~ ^gpu([0-9]+)$ ]]; then
        assigned_gpu="${BASH_REMATCH[1]}"
    elif [[ "${SGE_HGR_gpu_card:-}" =~ ^[0-9]+$ ]]; then
        assigned_gpu="$SGE_HGR_gpu_card"
    else
        printf 'Expected one scheduler-assigned GPU, got: %s\n' "${SGE_HGR_gpu_card:-missing}" >&2
        return 1
    fi
    if ! assigned_uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader); then
        printf 'Cannot query the GPU exposed to this scheduler allocation\n' >&2
        return 1
    fi
    if [[ ! "$assigned_uuid" =~ ^GPU-[A-Za-z0-9-]+$ ]]; then
        printf 'Cannot resolve scheduler GPU %s to one accessible UUID\n' "$assigned_gpu" >&2
        return 1
    fi
    export CUDA_VISIBLE_DEVICES="$assigned_uuid"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    export MUJOCO_EGL_DEVICE_ID=0
fi

# KNOWN TRAP: robosuite asserts the *substring* MUJOCO_EGL_DEVICE_ID in
# CUDA_VISIBLE_DEVICES (robosuite/utils/binding_utils.py, _try_to_import_egl /
# device-id resolution). A GPU UUID that happens to contain no character "0"
# trips that assertion at import time. The scheduler cgroup exposes exactly one
# GPU, so index 0 names the same device as the UUID.
if [[ -n "${CUDA_VISIBLE_DEVICES:-}" && "${CUDA_VISIBLE_DEVICES}" != *0* ]]; then
    if [[ "$(nvidia-smi --query-gpu=uuid --format=csv,noheader | wc -l)" == 1 ]]; then
        # stderr, not stdout: callers source this script and parse its stdout
        # (the cluster install test reads $CUDA_VISIBLE_DEVICES off
        # the first line), so a diagnostic printed there corrupts the value.
        echo "UUID ${CUDA_VISIBLE_DEVICES} lacks '0'; using CUDA_VISIBLE_DEVICES=0 (same single visible GPU)" >&2
        export CUDA_VISIBLE_DEVICES=0
    else
        printf 'CUDA_VISIBLE_DEVICES=%s lacks "0" and more than one GPU is visible\n' "$CUDA_VISIBLE_DEVICES" >&2
        return 1
    fi
fi

mkdir -p "$HOME" "$UV_CACHE_DIR" "$HF_HOME" "$HF_MODULES_CACHE" "$TORCH_HOME" \
    "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" \
    "$TMPDIR" "$LIBERO_CONFIG_PATH"
