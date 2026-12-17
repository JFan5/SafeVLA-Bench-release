#!/usr/bin/env bash
# Stage 3 -- aggregate every run into the paper's source of truth.
#
#   bash shells/pipeline/aggregate.sh
#
# Two hops, and the second is NOT optional: aggregate_results.py writes
# runs/S4_aggregate/aggregated.{csv,json}, but every paper table, every figure and
# audit_paper_numbers.py read runs/S4_aggregate/aggregated_with_ci.csv, which only
# stats_utils.py produces. Stopping after hop one leaves the paper on stale data.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
: "${PY:=.venv/bin/python}"
mkdir -p logs runs/S4_aggregate
TS="$(date +%Y%m%d_%H%M%S)"
LOG="logs/aggregate_${TS}.log"

echo "==> hop 1/2: aggregate_results.py"
"$PY" scripts/aggregate_results.py \
    --runs 'runs/S1-3_eval/*/*/*' --out runs/S4_aggregate/aggregated \
    2>&1 | tee "$LOG"

echo "==> hop 2/2: stats_utils.py (CI + VSI)"
"$PY" scripts/stats_utils.py \
    --in runs/S4_aggregate/aggregated.csv --out runs/S4_aggregate/aggregated_with_ci.csv \
    2>&1 | tee -a "$LOG"

echo
echo "runs/S4_aggregate/aggregated_with_ci.csv updated."
