#!/bin/bash
export CRC_STORAGE_ROOT="${CRC_STORAGE_ROOT:-/path/to/storage}"
export CRC_RUNTIME_ROOT="$CRC_STORAGE_ROOT/robocasa365-models"
export CRC_REPO_ROOT="$CRC_STORAGE_ROOT/safevla-bench"
export HOME="$CRC_RUNTIME_ROOT/user-home"
export XDG_CACHE_HOME="$CRC_STORAGE_ROOT/.cache"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv"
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
export PARALLEL=1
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
    export PYOPENGL_PLATFORM=egl
fi

# KNOWN TRAP: robosuite asserts the *substring* MUJOCO_EGL_DEVICE_ID in
# CUDA_VISIBLE_DEVICES (robosuite/utils/binding_utils.py:33). A GPU UUID that
# happens to contain no character "0" trips that assertion at import time, so
# the job dies before writing a single log line and which node it landed on
# decides whether it runs at all. The scheduler cgroup exposes exactly one GPU,
# so index 0 names the same device as the UUID. shells/libero_crc_env.sh has
# carried this guard for a while; the RoboCasa-365 path did not, and four
# composite jobs died on it.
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
    "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TMPDIR"
