#!/bin/bash
# πRL (RLinf-Pi05-PPO-LIBERO-130) × LIBERO 4-suite × 20 ep per task — serial.
#
# Assumes the openpi serve_policy server is already running on $PI_RL_PORT
# (default 8000); see scripts/run_pi_rl_server.sh.  Each suite uses the
# SAME server (single multi-task ckpt, ~4 s/ep on H100 → ~9 h total).
#
# Output layout:
#   runs/S1-3_eval/libero-{spatial,object,goal,10}/pi-rl-libero-130/pretrained_{TS}/
#
# Usage:
#   bash scripts/run_pi_rl_libero.sh [EPISODES] [MAX_STEPS]
set -e
cd "$(dirname "$0")/.."

EPISODES="${1:-20}"   # per task; LIBERO ships 50 official init states per task
MAX_STEPS="${2:-720}"
TS="$(date +%Y%m%d_%H%M%S)"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-$HF_HOME/hub}"
export TOKENIZERS_PARALLELISM=false
export PI_RL_HOST="${PI_RL_HOST:-127.0.0.1}"
export PI_RL_PORT="${PI_RL_PORT:-8000}"

mkdir -p logs

# Sanity: server reachable?
if ! .venv/bin/python -c "
import socket
s = socket.socket()
s.settimeout(2)
s.connect(('${PI_RL_HOST}', ${PI_RL_PORT}))
s.close()
" 2>/dev/null; then
  echo "[$(date +%H:%M:%S)] ERROR: πRL server not reachable at ${PI_RL_HOST}:${PI_RL_PORT}"
  echo "    Start it first via: nohup bash scripts/run_pi_rl_server.sh > logs/pi_rl_server.log 2>&1 &"
  exit 1
fi

declare -A SUITE_DIR=(
  [libero_spatial]=libero-spatial
  [libero_object]=libero-object
  [libero_goal]=libero-goal
  [libero_10]=libero-10
)

FAIL=0
for SUITE in libero_spatial libero_object libero_goal libero_10; do
  OUT="runs/S1-3_eval/${SUITE_DIR[$SUITE]}/pi-rl-libero-130/pretrained_${TS}"
  LOG="logs/pi_rl_${SUITE}_${TS}.log"
  echo "[$(date +%H:%M:%S)] START ${SUITE} -> ${OUT}"
  .venv/bin/python scripts/run_benchmark.py \
    --model pi-rl --benchmark "${SUITE}" \
    --episodes "${EPISODES}" --max_steps "${MAX_STEPS}" \
    --save_dir "${OUT}" --save_trajectories \
    > "${LOG}" 2>&1 \
    && echo "[$(date +%H:%M:%S)] DONE  ${SUITE}" \
    || { echo "[$(date +%H:%M:%S)] FAIL  ${SUITE}"; FAIL=1; }
done

if [ $FAIL -eq 0 ]; then
  echo "[$(date +%H:%M:%S)] πRL 4-suite ALL DONE"
else
  echo "[$(date +%H:%M:%S)] FINISHED WITH FAILURES"
  exit 1
fi
