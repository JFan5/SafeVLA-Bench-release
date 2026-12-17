#!/bin/bash
# πRL (RLinf-Pi05-PPO-LIBERO-130) inference server.
#
# Runs in /path/to/openpi/.venv (which has the JAX/PyTorch openpi loader +
# robosuite 1.5 for RoboCasa).  LIBERO sim cannot live in this venv because
# LIBERO needs robosuite 1.4 — so we serve the policy over websocket and
# the main venv runs `--model pi-rl` (websocket client) for LIBERO eval.
#
# Usage:
#   bash scripts/run_pi_rl_server.sh [PORT]
#
# The script blocks; backgrounded by callers that want eval afterward.
set -e
cd "$(dirname "$0")/.."

PORT="${1:-8000}"
CKPT="${CKPT:-/path/to/hf_cache/pi_rl_libero_130}"

OPENPI_ROOT="${OPENPI_ROOT:-/path/to/openpi}"
export HF_HOME="${HF_HOME:-/path/to/hf_cache}"
export PYTHONPATH="$OPENPI_ROOT/src"
export MUJOCO_GL=egl

echo "[$(date +%H:%M:%S)] starting πRL server on port ${PORT}, ckpt=${CKPT}"
exec "${OPENPI_PY:-$OPENPI_ROOT/.venv/bin/python}" "$OPENPI_ROOT/scripts/serve_policy.py" \
  --port "${PORT}" \
  policy:checkpoint \
  --policy.config pi05_libero \
  --policy.dir "${CKPT}"
