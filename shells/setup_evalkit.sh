#!/bin/bash
# Build the evalkit environments on one Ubuntu 22.04 workstation.
#
#   bash shells/setup_evalkit.sh <component>... 2>&1 | tee logs/setup_evalkit_$(date +%Y%m%d_%H%M%S).log
#
# Components (each idempotent, each its own venv; see configs/hosts/example.yaml):
#   libero-bench    LIBERO sim side + safevla scoring (robosuite 1.4.0, mujoco 2.3.7)
#   robocasa-bench  RoboCasa365 sim side (/path/to/robocasa365 checkouts + assets, mujoco 3.3.1)
#   openpi          pi0.5 LIBERO server  (openpi @215abfb, its own uv venv)
#   openpi-rc       pi0.5 RoboCasa server (robocasa-benchmark/openpi fork @5a6beda); after robocasa-bench
#   gr00t           GR00T-N1.6 server, both benchmarks (Isaac-GR00T n1.6.1-release)
#   lerobot         SmolVLA (lerobot 0.4.4)
#   openvla-oft     OpenVLA-OFT (openvla-oft @e4287e9 + author's transformers fork)
#   weights         pilot checkpoints, pinned revisions
#
# Versions follow what the paper runs used (meta.json / CRC install scripts).
set -euo pipefail
EK=/path/to/safevla-bench
REPO="$EK/SafeVLA-Bench"
ENVS="$EK/envs"; DEPS="$EK/deps"; W="$EK/weights"
export UV_CACHE_DIR="$EK/.uv-cache" HF_HOME="$W/hf" OPENPI_DATA_HOME="$W/openpi"
export GIT_LFS_SKIP_SMUDGE=1
mkdir -p "$ENVS" "$DEPS" "$W"

clone() {  # clone <url> <dir> <rev>
    [[ -d "$2/.git" ]] || git clone --recurse-submodules "$1" "$2"
    git -C "$2" fetch --tags -q && git -C "$2" checkout -q "$3" && git -C "$2" submodule update --init --recursive -q
}
venv() { [[ -x "$1/bin/python" ]] || uv venv --python "${2:-3.11}" "$1"; }
pipi() { local py="$1"; shift; uv pip install --python "$py" "$@"; }
TRANSPORT=("websockets==15.0.1" "msgpack==1.1.0" "msgpack-numpy==0.4.8" "pyzmq==27.2.0")

libero_bench() {
    clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$DEPS/LIBERO" 8f1084e3132a39270c3a13ebe37270a43ece2a01
    local V="$ENVS/libero-bench"; venv "$V"
    pipi "$V/bin/python" --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1"
    pipi "$V/bin/python" "robosuite==1.4.0" "mujoco==2.3.7" "numpy==1.26.4" "bddl==1.0.1" "gym==0.25.2" \
        "numba==0.61.2" scipy future easydict termcolor cloudpickle h5py lxml thop matplotlib \
        "opencv-python-headless==4.11.0.86" imageio imageio-ffmpeg pyyaml rtamt pytest "${TRANSPORT[@]}"
    pipi "$V/bin/python" "numpy==1.26.4"   # robosuite 1.4.0 may drag a newer numpy in
    printf '%s\n%s\n' "$DEPS/LIBERO" "$REPO" > "$V/lib/python3.11/site-packages/_evalkit.pth"
    mkdir -p "$DEPS/libero_config"   # LIBERO calls input() without it; point at OUR clone, not ~/.libero
    cat > "$DEPS/libero_config/config.yaml" <<EOF
assets: $DEPS/LIBERO/libero/libero/assets
bddl_files: $DEPS/LIBERO/libero/libero/bddl_files
benchmark_root: $DEPS/LIBERO/libero/libero
datasets: $DEPS/LIBERO/libero/datasets
init_states: $DEPS/LIBERO/libero/libero/init_files
EOF
}

robocasa_bench() {  # revisions from configs/robocasa365/pretrain_v1.json; the 23 GB of downloaded
    # assets are symlinked from the render checkout (/path/to/robocasa365, robocasa 0c81ff9)
    local RC=/path/to/robocasa365 V="$ENVS/robocasa-bench"; venv "$V"
    clone https://github.com/robocasa/robocasa.git "$DEPS/robocasa" b4684e6ee37d377cc392e98302a6b916d588b415
    git -C "$RC/robocasa" status --short --ignored robocasa/models/assets | awk '{print $2}' | sed 's#/$##' |
        while read -r p; do [[ -e "$DEPS/robocasa/$p" ]] || ln -s "$RC/robocasa/$p" "$DEPS/robocasa/$p"; done
    test "$(git -C "$RC/robosuite" rev-parse HEAD)" = 5ce6643f3092639d08f7b0f90ed1c6a84f50552c
    pipi "$V/bin/python" --no-deps -e "$DEPS/robocasa" -e "$RC/robosuite"
    pipi "$V/bin/python" "mujoco==3.3.1" "numpy==2.2.5" "numba==0.61.2" "scipy==1.15.3" \
        "opencv-python-headless==4.11.0.86" lxml h5py termcolor gymnasium imageio imageio-ffmpeg \
        pyyaml rtamt pytest tqdm pynput "${TRANSPORT[@]}"
    printf '%s\n' "$REPO" > "$V/lib/python3.11/site-packages/_evalkit.pth"
}

openpi() {
    clone https://github.com/Physical-Intelligence/openpi.git "$DEPS/openpi" 215abfb217dbac7d5f1273282331b9b1866c0479
    (cd "$DEPS/openpi" && UV_PROJECT_ENVIRONMENT="$ENVS/openpi" uv sync)
}

openpi_rc() {
    clone https://github.com/robocasa-benchmark/openpi.git "$DEPS/openpi-rc" 5a6beda
    # the fork locks av 14.4.0, which PyPI now ships as sdist only (needs ffmpeg dev libs). av is only
    # lerobot's dataset video decoder, never on the serving path, so take the nearest wheel instead.
    (cd "$DEPS/openpi-rc" && UV_PROJECT_ENVIRONMENT="$ENVS/openpi-rc" uv sync --no-install-package av)
    pipi "$ENVS/openpi-rc/bin/python" "av==15.0.0"
    # the fork's training config imports robocasa at module level; robocasa asserts mujoco 3.3.1 + numpy 2.2.5
    # (the same pins as the environment the paper rows came from)
    pipi "$ENVS/openpi-rc/bin/python" --no-deps -e "$DEPS/robocasa" -e /path/to/robocasa365/robosuite
    pipi "$ENVS/openpi-rc/bin/python" "mujoco==3.3.1" "numpy==2.2.5" lxml numba termcolor h5py
}

gr00t() {  # versions verbatim from shells/install_libero_gr00t_n16_env.sh step 2-3
    clone https://github.com/NVIDIA/Isaac-GR00T.git "$DEPS/Isaac-GR00T" n1.6.1-release
    # RoboCasa rows used this fork (gr00t/policy and gr00t/model identical to the tag); put on PYTHONPATH for RoboCasa
    clone https://github.com/Abhiram824/grootn16.git "$DEPS/gr00t-rc" a21fc9af9a93a0b87bee534083b82d8f0b47d733
    local V="$ENVS/gr00t"; venv "$V"
    pipi "$V/bin/python" --index-url https://download.pytorch.org/whl/cu128 torch==2.7.1 torchvision==0.22.1
    pipi "$V/bin/python" "transformers==4.51.3" "tokenizers==0.21.4" "accelerate==1.14.0" \
        "diffusers==0.35.1" "peft==0.17.1" "safetensors==0.8.0" "huggingface-hub==0.36.0" "datasets==3.6.0" \
        "numpy==1.26.4" "scipy==1.15.3" "pandas==2.2.3" "einops==0.8.2" "albumentations==1.4.18" \
        "opencv-python-headless==4.11.0.86" "av==18.1.0" "decord==0.6.0" "sentencepiece==0.2.2" \
        "dm-tree==0.1.10" "hydra-core==1.3.6" "omegaconf==2.3.0" "tyro==0.9.17" "pydantic==2.13.5" \
        "numpydantic==1.8.1" "gymnasium==1.3.0" "termcolor==3.2.0" "wandb==0.23.0" lmdb gitpython \
        matplotlib rich easydict "${TRANSPORT[@]}"
    pipi "$V/bin/python" --no-deps -e "$DEPS/Isaac-GR00T"
    pipi "$V/bin/python" --no-deps \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.4.post1/flash_attn-2.7.4.post1+cu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"
}

lerobot() {  # smolvla rows: lerobot 0.4.4, torch 2.7.1+cu126, transformers 4.57.6 (run meta.json)
    local V="$ENVS/lerobot"; venv "$V"
    pipi "$V/bin/python" --index-url https://download.pytorch.org/whl/cu126 torch==2.7.1 torchvision==0.22.1
    pipi "$V/bin/python" "lerobot[smolvla]==0.4.4" "transformers==4.57.6" "${TRANSPORT[@]}"
}

openvla_oft() {  # official README: python 3.10, torch 2.2.0, author's transformers fork, flash-attn 2.5.5
    clone https://github.com/moojink/openvla-oft.git "$DEPS/openvla-oft" e4287e9
    local V="$ENVS/openvla-oft"; venv "$V" 3.10
    pipi "$V/bin/python" --index-url https://download.pytorch.org/whl/cu121 torch==2.2.0 torchvision==0.17.0
    pipi "$V/bin/python" -e "$DEPS/openvla-oft" "${TRANSPORT[@]}"
    pipi "$V/bin/python" "git+https://github.com/moojink/transformers-openvla-oft.git"
    # upstream leaves these unpinned; current releases need protobuf 5, which tensorflow 2.15 cannot take
    pipi "$V/bin/python" "wandb==0.19.8" "tensorflow-metadata==1.15.0"
    # run_libero_eval imports libero at module level: LIBERO on the path plus upstream's own LIBERO requirements
    pipi "$V/bin/python" -r "$DEPS/openvla-oft/experiments/robot/libero/libero_requirements.txt" "mujoco==2.3.7"
    echo "$DEPS/LIBERO" > "$V/lib/python3.10/site-packages/_libero.pth"
    pipi "$V/bin/python" --no-deps \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.5/flash_attn-2.5.5+cu122torch2.2cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
}

weights() {
    local HF="$ENVS/lerobot/bin/hf"
    "$HF" download HuggingFaceVLA/smolvla_libero --revision 6721902bc4d61e50a3bfdb11dfb4cb626f05d102
    for s in spatial object goal 10; do "$HF" download "moojink/openvla-7b-oft-finetuned-libero-$s"; done
    for e in Spatial:94cd87ad49fad958ad86a1c6b164fc02be24f729 Object:424afadfa4899585c7ed7b07df97a62cde9f206c \
             Goal:bc9d9df1f6d1c6928e083e875ef41b0c5cdb40b4 Long:324482759779a9495108c41fdc71505da75be474; do
        "$HF" download "TJ-chen/GR00T-N1.6-LIBERO-${e%%:*}" --revision "${e##*:}"
    done
    "$HF" download Abhi03/grootn16_robocasa365_multitask_learning --revision a18827d53a713bff27a78925f021bc57e0f55512
    "$HF" download robocasa/robocasa365_checkpoints --revision 14895998fe7c8f8f2441cc8957ec2c510302758b \
        --include 'pi05_pretrain_human300/multitask_learning/75000/*'
    "$ENVS/openpi/bin/python" -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))"
}

for c in "$@"; do echo "=== $c $(date -Is)"; "${c//-/_}"; echo "=== $c OK"; done
