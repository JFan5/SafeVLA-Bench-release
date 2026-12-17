#!/bin/bash
# Submit LIBERO evaluation jobs for a torch / Hugging Face policy on CRC.
#
#   bash shells/submit_libero_hf.sh --model smolvla --phase smoke
#   bash shells/submit_libero_hf.sh --model x-vla --phase formal [--after <jobid>]
#
# The formal phase chains the four suites with
# -hold_jid so one model never holds more than one of the account's four GPUs.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO_ROOT="$PWD"
mkdir -p logs

MODEL=""; PHASE="smoke"; AFTER=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --phase) PHASE="$2"; shift 2 ;;
        --after) AFTER="$2"; shift 2 ;;
        *) echo "unknown arg $1" >&2; exit 2 ;;
    esac
done
MODELS_ROOT=/path/to/libero-models
case "$MODEL" in
    smolvla)   ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy smolvla_libero"; VENV="$MODELS_ROOT/lerobot-env" ;;
    x-vla)     ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy xvla_libero";    VENV="$MODELS_ROOT/lerobot-env" ;;
    molmoact2) ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy molmoact2_libero"; VENV="$MODELS_ROOT/molmoact2-env" ;;
    vlanext)   ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy vlanext_libero";   VENV="$MODELS_ROOT/vlanext-env" ;;
    vla-adapter) ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy vla_adapter_libero"; VENV="$MODELS_ROOT/vla-adapter-env" ;;
    simvla)    ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy simvla_libero";    VENV="$MODELS_ROOT/simvla-env" ;;
    univla)    ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy univla_libero";    VENV="$MODELS_ROOT/univla-env" ;;
    internvla-m1) ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy internvla_m1_libero"; VENV="$MODELS_ROOT/internvla-m1-env" ;;
    memoryvla) ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy memoryvla_libero"; VENV="$MODELS_ROOT/memoryvla-env" ;;
    openvla-oft-7b) ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy openvla_oft_libero"; VENV="$MODELS_ROOT/openvla-oft-env" ;;
    ript-vla-7b) ENTRY=scripts/run_hf_policy_eval.py; ENTRY_ARGS="--policy ript_vla_libero"; VENV="$MODELS_ROOT/openvla-oft-env" ;;
    *) echo "--model must be smolvla|x-vla|molmoact2|vlanext|vla-adapter|simvla|univla|internvla-m1|memoryvla|openvla-oft-7b|ript-vla-7b" >&2; exit 2 ;;
esac
case "$PHASE" in smoke|formal) ;; *) echo "--phase must be smoke|formal" >&2; exit 2 ;; esac
test -f "$ENTRY"; test -x "$VENV/bin/python"

timestamp=$(date -u +%Y%m%d_%H%M%S)
log="logs/submit_libero_hf_${MODEL}_${PHASE}_${timestamp}.log"
exec > >(tee -a "$log") 2>&1

command -v qsub.orig >/dev/null || { echo "qsub.orig not on PATH" >&2; exit 2; }
klist -s || { echo "No Kerberos ticket; run 'kinit && aklog'" >&2; exit 2; }
grep -q rxkad <<< "$(tokens)" || { echo "No AFS token; run 'aklog'" >&2; exit 2; }
git diff --exit-code HEAD --quiet -- safevla scripts shells configs || { echo "commit sources before launching" >&2; exit 4; }
echo "--- queue before submit ---"; qstat -u "$USER" || true

if [[ "$PHASE" == smoke ]]; then
    SUITES="${SUITES:-libero_spatial}"; EPISODES="${EPISODES:-5}"; TASK_IDS="${TASK_IDS:-0 1}"
    TAG="${EVAL_TAG:-smoke}"; WALLTIME="${CRC_WALLTIME:-04:00:00}"
else
    SUITES="${SUITES:-libero_spatial libero_object libero_goal libero_10}"; EPISODES="${EPISODES:-20}"; TASK_IDS="${TASK_IDS:-}"
    TAG="${EVAL_TAG:-pretrained}"; WALLTIME="${CRC_WALLTIME:-24:00:00}"
fi
MAX_STEPS="${MAX_STEPS:-720}"
EVAL_TS="${EVAL_TS:-$timestamp}"

prev="$AFTER"
for suite in $SUITES; do
    name="lb-${MODEL}-${suite#libero_}"; name="${name:0:24}"
    hold=()
    [[ -n "$prev" ]] && hold=(-hold_jid "$prev")
    job_id=$(qsub.orig -terse -cwd -q gpu -pe smp 8 -binding linear_per_task:1 \
        -l "gpu_card=1,hostname=qa-a10-*,m_mem_free=8G,h_rt=${WALLTIME}" \
        -v "BASH_ENV=/dev/null,ENTRY=${ENTRY},ENTRY_ARGS=${ENTRY_ARGS},VENV=${VENV},MODEL=${MODEL},SUITE=${suite},EVAL_TAG=${TAG},EVAL_TS=${EVAL_TS},EPISODES=${EPISODES},TASK_IDS=${TASK_IDS},MAX_STEPS=${MAX_STEPS}" \
        "${hold[@]}" -N "$name" -j y -o logs -b y -shell n \
        /bin/bash "$REPO_ROOT/shells/libero_hf_eval.job")
    echo "submitted ${name} as ${job_id} (model ${MODEL}, suite ${suite}, tag ${TAG}, ts ${EVAL_TS}${prev:+, after ${prev}})"
    prev="$job_id"
done

echo "--- queue after submit ---"; qstat -u "$USER" || true
echo "repo commit $(git rev-parse --short HEAD)  branch $(git branch --show-current)"
echo "log: $log"
