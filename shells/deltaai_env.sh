# DeltaAI (NCSA, GH200/aarch64) environment; source it on both login and compute nodes.
# Usage: source shells/deltaai_env.sh
export PATH="$HOME/.local/bin:$PATH"                                  # uv
export UV_CACHE_DIR=/projects/your-allocation/your-user/.cache/uv                    # keep the uv cache off the /u home quota
export HF_HOME=/projects/your-allocation/your-user/.cache/huggingface               # 7B weights are ~15 GB; keep them under /projects
export MUJOCO_GL=egl                                                  # EGL first on GH200; fall back to osmesa
