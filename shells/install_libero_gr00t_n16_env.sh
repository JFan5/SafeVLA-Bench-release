#!/bin/bash
# Build the GR00T-N1.6 + LIBERO evaluation venv on CRC.
#
# ONE venv holds both stacks. That is a deliberate departure from upstream's
# two-venv server/client split (gr00t/eval/sim/LIBERO/setup_libero.sh), and it
# is safe because the two package sets do not actually conflict:
#   - upstream's LIBERO venv already installs transformers==4.51.3 and
#     numpy==1.26.4, the same versions the GR00T-N1.6 policy stack uses;
#   - robosuite 1.4.0 only needs numpy / numba / scipy / mujoco / Pillow /
#     opencv (setup.py install_requires), none of which the policy stack pins
#     against;
#   - our LiberoEvalRunner must hold the env loop in-process anyway, because
#     the STL safety logger reads per-step simulator state.
# The only version we move relative to upstream is torch 2.5.1 -> 2.7.1+cu128,
# to match the prebuilt flash-attn in robocasa365-models/gr00t-n16-env.
#
# Reads nothing from, and writes nothing to, /path/to/robocasa365-models
# except for a read-only copy of the already-compiled flash_attn extension.
#
# Usage:  bash shells/install_libero_gr00t_n16_env.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_ROOT="$PWD"
source shells/libero_crc_env.sh

mkdir -p logs
LOG="logs/install_libero_gr00t_n16_env_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "=== install_libero_gr00t_n16_env.sh  pid=$$  $(date -u +%FT%TZ) ==="
echo "repo=$REPO_ROOT commit=$(git rev-parse HEAD)"
echo "venv=$LIBERO_VENV  LIBERO=$LIBERO_ROOT  GR00T=$GR00T_SOURCE_ROOT"

command -v uv >/dev/null || { echo "uv not on PATH" >&2; exit 2; }
test -d "$LIBERO_ROOT/libero/libero" || { echo "LIBERO clone missing at $LIBERO_ROOT" >&2; exit 2; }
test -d "$GR00T_SOURCE_ROOT/gr00t" || { echo "Isaac-GR00T clone missing at $GR00T_SOURCE_ROOT" >&2; exit 2; }

FROZEN_SP=/path/to/robocasa365-models/gr00t-n16-env/lib/python3.11/site-packages
PY="$LIBERO_VENV/bin/python"

# ---------------------------------------------------------------- 1. base venv
uv venv "$LIBERO_VENV" --python 3.11
SP="$LIBERO_VENV/lib/python3.11/site-packages"

# ------------------------------------------------- 2. torch matching flash-attn
VIRTUAL_ENV="$LIBERO_VENV" uv pip install \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.7.1 torchvision==0.22.1

# --------------------------------------- 3. the GR00T-N1.6 policy stack proper
# Versions copied verbatim from the already-working, FlashAttention-built
# robocasa365-models/gr00t-n16-env.
VIRTUAL_ENV="$LIBERO_VENV" uv pip install \
    "transformers==4.51.3" "tokenizers==0.21.4" "accelerate==1.14.0" \
    "diffusers==0.35.1" "peft==0.17.1" "safetensors==0.8.0" \
    "huggingface-hub==0.36.0" "hf-xet==1.6.0" "datasets==3.6.0" \
    "numpy==1.26.4" "scipy==1.15.3" "pandas==2.2.3" "pyarrow==25.0.1" \
    "einops==0.8.2" "albumentations==1.4.18" "albucore==0.0.17" \
    "opencv-python-headless==4.11.0.86" "pillow==12.3.0" \
    "imageio==2.37.4" "imageio-ffmpeg==0.6.0" "av==18.1.0" "decord==0.6.0" \
    "sentencepiece==0.2.2" "dm-tree==0.1.10" "easydict==1.13" \
    "hydra-core==1.3.6" "omegaconf==2.3.0" "tyro==0.9.17" "typeguard==4.6.0" \
    "pydantic==2.13.5" "numpydantic==1.8.1" "msgpack==1.2.2" \
    "msgpack-numpy==0.4.8" "pyzmq==27.2.0" "websockets==15.0.1" \
    "matplotlib==3.11.1" "scikit-image==0.26.0" "tifffile==2026.3.3" \
    "gymnasium==1.3.0" "tqdm==4.70.0" "rich==15.0.0" "termcolor==3.2.0" \
    "wandb==0.23.0" "lmdb==2.3.0" "cloudpickle==3.1.2" "shtab==1.12.1" \
    "docstring-parser==0.18.0" "eval-type-backport==0.4.0" "wrapt==2.4.0"

# ------------------------------------------------------- 4. the LIBERO sim side
# robosuite==1.4.0 is the project pin (pyproject.toml). bddl / gym / thop / h5py are
# LIBERO's own runtime deps; robomimic is NOT needed -- libero.libero.benchmark
# and libero.libero.envs never import it, and libero.lifelong (which does) is
# not on our import path.
VIRTUAL_ENV="$LIBERO_VENV" uv pip install \
    "robosuite==1.4.0" "bddl==1.0.1" "gym==0.25.2" \
    "mujoco==3.2.6" "numba==0.61.2" "thop" "h5py" "future" "lxml" \
    "pyyaml==6.0.3" "cloudpickle==3.1.2"
# robosuite 1.4.0 declares opencv-python; we already have the headless build and
# do not want the GUI one pulling in a second libGL. Re-pin numpy in case a
# transitive resolve bumped it.
VIRTUAL_ENV="$LIBERO_VENV" uv pip install "numpy==1.26.4"

# ------------------------------------------- 5. flash-attn (copy, do not build)
# flash_attn 2.7.4.post1 was already compiled against torch 2.7.1+cu128 / py311
# in the frozen RoboCasa env. Building it here costs hours; copying costs
# seconds and touches the frozen tree read-only.
if [[ ! -e "$SP/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so" ]]; then
    cp -a "$FROZEN_SP/flash_attn" "$SP/"
    cp -a "$FROZEN_SP/flash_attn-2.7.4.post1.dist-info" "$SP/"
    cp -a "$FROZEN_SP/flash_attn_2_cuda.cpython-311-x86_64-linux-gnu.so" "$SP/"
fi

# --------------------------------------- 6. LIBERO + Isaac-GR00T on sys.path
# LIBERO is SHARED with a parallel pi0 strand, so it is added by .pth rather
# than `pip install -e` (an editable install would write .egg-info into a tree
# we do not own). LIBERO's outer libero/ has no __init__.py; with the repo root
# on sys.path it resolves as an implicit namespace package and libero.libero
# (which does have __init__.py) imports normally.
cat > "$SP/_safevla_libero_gr00t_n16.pth" <<EOF
$LIBERO_ROOT
$GR00T_SOURCE_ROOT
$REPO_ROOT
EOF

# ------------------------------------------------- 7. pre-seed LIBERO's config
# libero/libero/__init__.py calls input() when config.yaml is absent -- that
# would hang a batch job forever. Write it here, on the front end, once.
mkdir -p "$LIBERO_CONFIG_PATH"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
assets: $LIBERO_ROOT/libero/libero/assets
bddl_files: $LIBERO_ROOT/libero/libero/bddl_files
benchmark_root: $LIBERO_ROOT/libero/libero
datasets: $LIBERO_ROOT/libero/datasets
init_states: $LIBERO_ROOT/libero/libero/init_files
EOF

# ---------------------------------------------------------------- 8. provenance
mkdir -p "$LIBERO_VENV/provenance"
{
  echo "built_at_utc=$(date -u +%FT%TZ)"
  echo "safevla_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)"
  echo "libero_commit=$(git -C "$LIBERO_ROOT" rev-parse HEAD)"
  echo "libero_remote=$(git -C "$LIBERO_ROOT" config --get remote.origin.url)"
  echo "gr00t_commit=$(git -C "$GR00T_SOURCE_ROOT" rev-parse HEAD)"
  echo "gr00t_ref=$(git -C "$GR00T_SOURCE_ROOT" describe --tags --always)"
  echo "gr00t_remote=$(git -C "$GR00T_SOURCE_ROOT" config --get remote.origin.url)"
} > "$LIBERO_VENV/provenance/versions.txt"
VIRTUAL_ENV="$LIBERO_VENV" uv pip freeze > "$LIBERO_VENV/provenance/pip_freeze.txt"
cat "$LIBERO_VENV/provenance/versions.txt"

# --------------------------------------------------------- 9. import self-test
# No GPU on the CRC front end, so this checks imports and package wiring only.
# Actual offscreen rendering is validated by the first GPU job
# (scripts/check_libero_gr00t_n16_env.py --render).
"$PY" "$REPO_ROOT/scripts/check_libero_gr00t_n16_env.py"

echo "=== install OK: $LIBERO_VENV ==="
echo "log: $LOG"
