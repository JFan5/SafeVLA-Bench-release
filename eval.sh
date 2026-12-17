#!/bin/bash
# Evaluate any configured VLA on LIBERO or RoboCasa365 and print SR / Safety / SBU / P[U|S] / VSI.
#
#   bash eval.sh --model pi0.5 --benchmark libero 2>&1 | tee logs/eval_pi05_libero_$(date +%Y%m%d_%H%M%S).log
#   bash eval.sh --model gr00t-n1.6 --benchmark robocasa365_atomic_seen
#   bash eval.sh --model fake --benchmark libero_spatial --smoke
#   bash eval.sh --score-only runs/S1-3_eval/libero-spatial/pi0.5/pretrained_<ts>
#
# Models: configs/models/<model>.yaml. Host paths: configs/hosts/$SAFEVLA_HOST.yaml (default example).
# All other flags: python -m safevla.evalkit.run --help
set -euo pipefail
cd "$(dirname "$0")"
host_cfg="configs/hosts/${SAFEVLA_HOST:-example}.yaml"
bench=libero
for arg in "$@"; do [[ "$arg" == robocasa* || "$arg" == *robocasa365* ]] && bench=robocasa; done
venv=$(sed -n "s/^  ${bench}-bench: *\([^ #]*\).*/\1/p" "$host_cfg")
[[ -x "$venv/bin/python" ]] || { echo "no ${bench}-bench venv in $host_cfg" >&2; exit 2; }
exec "$venv/bin/python" -u -m safevla.evalkit.run "$@"
