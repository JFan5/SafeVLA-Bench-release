#!/usr/bin/env bash
# Stage 2 -- rebuild STL robustness verdicts from a run's raw trajectories.
#
#   bash shells/pipeline/compute_verdict.sh <run_dir> [<run_dir>...]
#   bash shells/pipeline/compute_verdict.sh --benchmark robocasa365-atomic-seen
#   bash shells/pipeline/compute_verdict.sh --in-place <run_dir>
#
# By default the result goes to <run>/derived/stl_robustness.recomputed_<TS>.json and the
# stored stl_robustness.json is left alone, because that stored file is what
# runs/S4_aggregate/aggregated_with_ci.csv and the paper are currently built on. Compare
# first, then re-run with --in-place when you actually want to adopt the new
# verdicts (that also refreshes safety_analysis.json).
#
# The benchmark flavour is inferred from the path: runs under a robocasa*
# benchmark read the per-step episode_*.jsonl, LIBERO reads the episode npz and
# derives signals via safevla.stl.signals.extract_signals().
#
# CPU only. PY defaults to .venv/bin/python (the uv environment).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"
: "${PY:=.venv/bin/python}"
mkdir -p logs
TS="$(date +%Y%m%d_%H%M%S)"

usage() { sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }

in_place=0
if [ "${1:-}" = "--in-place" ]; then
    in_place=1
    shift
fi
[ $# -ge 1 ] || usage

runs=()
if [ "$1" = "--benchmark" ]; then
    [ $# -ge 2 ] || usage
    for d in runs/S1-3_eval/"$2"/*/*/; do
        [ -f "${d}derived/stl_robustness.json" ] && runs+=("${d%/}")
    done
    [ ${#runs[@]} -gt 0 ] || { echo "no runs under runs/S1-3_eval/$2" >&2; exit 1; }
else
    runs=("$@")
fi

for run in "${runs[@]}"; do
    case "$run" in
        *robocasa*) flavour=robocasa ;;
        *libero*)   flavour=libero ;;
        *) echo "cannot tell the benchmark from '$run'; pass a path under runs/S1-3_eval/" >&2; exit 1 ;;
    esac
    name="$(echo "$run" | tr '/' '_')"
    log="logs/compute_verdict_${name}_${TS}.log"

    if [ "$in_place" = "1" ]; then
        echo "==> $run  (--benchmark $flavour, OVERWRITING derived/stl_robustness.json)"
        "$PY" scripts/compute_stl_robustness.py "$run" --benchmark "$flavour" 2>&1 | tee "$log"
        "$PY" scripts/backfill_safety_analysis_from_stl.py --force "$run" 2>&1 | tee -a "$log"
    else
        mkdir -p "${run}/derived"
        out="${run}/derived/stl_robustness.recomputed_${TS}.json"
        echo "==> $run  (--benchmark $flavour) -> $(basename "$out")"
        "$PY" scripts/compute_stl_robustness.py "$run" --benchmark "$flavour" --out "$out" 2>&1 | tee "$log"
    fi
done

echo
if [ "$in_place" = "1" ]; then
    echo "Verdicts replaced. Run shells/pipeline/aggregate.sh to push them into"
    echo "runs/S4_aggregate/aggregated_with_ci.csv."
else
    echo "Stored verdicts untouched. Diff the .recomputed_ files against"
    echo "stl_robustness.json before deciding; re-run with --in-place to adopt."
fi
