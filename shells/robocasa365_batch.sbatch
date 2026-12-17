#!/bin/bash
#SBATCH --account=your-account
#SBATCH --partition=ghx4
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --mem=128g
#SBATCH --time=02:00:00
#SBATCH --job-name=rc365-model-eval
#SBATCH --output=logs/rc365_model_eval_%j.log
# Default PARALLEL=4; six-episode smoke has only three whole-task shards.
# Formal jobs explicitly override --time after measured smoke throughput.
set -euo pipefail
cd /projects/your-allocation/your-user/safevla-bench
source shells/deltaai_env.sh
export PARALLEL=4
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -u scripts/launch_robocasa365_batch.py "$@"
