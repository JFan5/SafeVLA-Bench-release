#!/bin/bash
# Runtime env for the LIBERO x openpi (pi0 / pi0-FAST) evaluations on CRC.
# Mirrors shells/robocasa365_crc_env.sh but roots the runtime at
# $CRC_STORAGE_ROOT/libero-models so nothing under robocasa365-models/ is touched
# (that tree is frozen for another evaluation).
export CRC_STORAGE_ROOT="${CRC_STORAGE_ROOT:-/path/to/storage}"
export CRC_RUNTIME_ROOT="$CRC_STORAGE_ROOT/libero-models"
export CRC_REPO_ROOT="${CRC_REPO_ROOT:-$CRC_STORAGE_ROOT/safevla-worktrees/libero-pi0}"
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
# openpi checkpoint cache (gs://openpi-assets mirror); ~10 GB per checkpoint.
export OPENPI_DATA_HOME="$CRC_RUNTIME_ROOT/openpi-data"
export OPENPI_ROOT="$CRC_RUNTIME_ROOT/openpi"
export LIBERO_ROOT="$CRC_RUNTIME_ROOT/LIBERO"
export PATH="/path/to/home/.local/bin:$PATH"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
# JAX on a 24 GB A10: the default 75% preallocation plus MuJoCo/EGL on the same
# device is tight, so cap the pool instead of letting XLA grab the whole card.
# (On the H100 box this project used the stock 61 GB preallocation.)
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.70}"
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
mkdir -p "$HOME" "$UV_CACHE_DIR" "$HF_HOME" "$HF_MODULES_CACHE" "$TORCH_HOME" \
    "$TRITON_CACHE_DIR" "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TMPDIR" \
    "$OPENPI_DATA_HOME"
