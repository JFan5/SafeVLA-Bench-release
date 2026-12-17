#!/usr/bin/env bash
# pi0.5 RFT environment on a fresh x86 Ubuntu 22.04 + H100 box (single openpi venv
# that also hosts LIBERO + this repo, like the old /path/to/openpi/.venv setup).
#
#   bash shells/pi05_rft_env.sh install          # idempotent
#   bash shells/pi05_rft_env.sh check            # non-zero exit if the stack is broken
#   eval "$(bash shells/pi05_rft_env.sh env)"    # export the variables into this shell
#
# Layout under $WORK (default /ephemeral/safevla — an ephemeral disk, rsync results out):
#   openpi/ LIBERO/ SafeVLA-Bench/ hf_cache/ lerobot_home/ openpi_cache/ logs/ openpi_commit.txt
set -euo pipefail

WORK=${WORK:-/ephemeral/safevla}
OPENPI_COMMIT=${OPENPI_COMMIT:-}          # empty = whatever HEAD is at clone time, recorded to openpi_commit.txt

print_env() {
    cat <<EOF
export WORK=$WORK
export SAFEVLA_ROOT=$WORK/SafeVLA-Bench
export OPENPI_ROOT=$WORK/openpi
export LIBERO_ROOT=$WORK/LIBERO
export OPENPI_PY=$WORK/openpi/.venv/bin/python
export HF_HOME=$WORK/hf_cache
export HF_LEROBOT_HOME=$WORK/lerobot_home
export OPENPI_DATA_HOME=$WORK/openpi_cache
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTHONHASHSEED=42
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$WORK/SafeVLA-Bench:$WORK/openpi/src:$WORK/LIBERO
export PATH=\$HOME/.local/bin:\$PATH
EOF
}

install() {
    eval "$(print_env)"
    sudo mkdir -p "$WORK" && sudo chown "$USER:$USER" "$WORK"
    mkdir -p "$WORK"/{hf_cache,lerobot_home,openpi_cache,logs}
    sudo apt-get update -qq
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git-lfs ffmpeg libegl1 libgl1 libglu1-mesa libosmesa6 > /dev/null
    command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh

    if [ ! -d "$OPENPI_ROOT/.git" ]; then
        git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git "$OPENPI_ROOT"
    fi
    if [ -n "$OPENPI_COMMIT" ]; then
        git -C "$OPENPI_ROOT" checkout "$OPENPI_COMMIT" && git -C "$OPENPI_ROOT" submodule update --init --recursive
    fi
    git -C "$OPENPI_ROOT" rev-parse HEAD > "$WORK/openpi_commit.txt"
    if [ ! -x "$OPENPI_PY" ]; then
        (cd "$OPENPI_ROOT" && GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .)
    fi

    if [ ! -d "$LIBERO_ROOT" ]; then
        git clone --depth=1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT"
        touch "$LIBERO_ROOT/libero/__init__.py"
    fi
    # One command so the resolver sees every pin at once; never `uv sync` again afterwards (it prunes these).
    uv pip install --python "$OPENPI_PY" --no-deps -e "$LIBERO_ROOT"
    uv pip install --python "$OPENPI_PY" "robosuite==1.4.0" bddl "mujoco==2.3.7" "numpy<2" easydict cloudpickle gym \
        termcolor ipython pyyaml imageio imageio-ffmpeg h5py

    mkdir -p "$HOME/.libero"
    "$OPENPI_PY" - <<EOF
import os, yaml
root = "$LIBERO_ROOT/libero/libero"
cfg = {"benchmark_root": root, "bddl_files": f"{root}/bddl_files", "init_states": f"{root}/init_files",
       "datasets": "$LIBERO_ROOT/datasets", "assets": f"{root}/assets"}
os.makedirs(cfg["datasets"], exist_ok=True)
yaml.safe_dump(cfg, open(os.path.expanduser("~/.libero/config.yaml"), "w"))
print("libero config", cfg)
EOF

    # Base checkpoint (params + assets/norm_stats) and the PaliGemma tokenizer, so runs start offline-fast.
    "$OPENPI_PY" - <<'EOF'
from openpi.shared import download
print(download.maybe_download("gs://openpi-assets/checkpoints/pi05_libero"))
print(download.maybe_download("gs://big_vision/paligemma_tokenizer.model"))
EOF
    echo "install done: openpi $(cat "$WORK/openpi_commit.txt")"
}

check() {
    eval "$(print_env)"
    df -BG --output=avail "$WORK" | tail -1 | awk '{gsub("G",""); if ($1 < 60) {print "need >= 60 GB free under '"$WORK"'"; exit 1}}'
    nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
    cd "$SAFEVLA_ROOT"
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.2 "$OPENPI_PY" - <<'EOF'
import jax, numpy as np, torch, av, lerobot
assert jax.__version__ == "0.5.3", jax.__version__
assert jax.devices()[0].platform == "gpu", jax.devices()
assert np.__version__ < "2", np.__version__
assert "libsvtav1" in av.codecs_available, "AV1 encoder missing (lerobot save_episode needs it)"
from openpi.training import config as _config
from openpi.policies import policy_config  # noqa: F401
_config.get_config("pi05_libero")
from libero.libero import benchmark
from libero.libero.envs import OffScreenRenderEnv
suite = benchmark.get_benchmark_dict()["libero_spatial"]()
env = OffScreenRenderEnv(bddl_file_name=suite.get_task_bddl_file_path(0), camera_heights=256, camera_widths=256)
env.seed(0); obs = env.reset()
assert obs["agentview_image"].shape == (256, 256, 3) and obs["agentview_image"].std() > 0, "black render"
assert "robot0_eye_in_hand_image" in obs
env.close()
from safevla.training.rft import select_episodes  # noqa: F401
from safevla.eval.libero_runner import LiberoEvalRunner  # noqa: F401
print("check ok: torch", torch.__version__, "jax", jax.__version__, jax.devices()[0])
EOF
}

case "${1:-}" in
    install) install ;;
    check) check ;;
    env) print_env ;;
    *) sed -n '2,10p' "$0"; exit 1 ;;
esac
