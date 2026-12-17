#!/bin/bash
# Download the GR00T-N1.6 LIBERO checkpoints, pinned to exact revisions.
#
# PROVENANCE WARNING -- read before citing any number produced with these.
#
# NVIDIA never published a GR00T-N1.6 LIBERO checkpoint. The Isaac-GR00T LIBERO
# page (examples/LIBERO/README.md at tag n1.6.1-release) reports
# Spatial 195/200, Goal 195/200, Object 197/200, Long 189/200 -- but it reaches
# those numbers by telling you to finetune nvidia/GR00T-N1.6-3B yourself
# (8 GPUs x 20K steps x global batch 640 per suite) into /tmp/libero_<suite>/.
# huggingface.co/api/models/nvidia/GR00T-N1.6-LIBERO returns 401 (absent);
# the only NVIDIA-published LIBERO checkpoint is nvidia/GR00T-N1.7-LIBERO,
# which we already evaluated as the gr00t-n1.7 row.
#
# So this uses the closest available third-party reproduction of NVIDIA's own
# recipe: TJ-chen/GR00T-N1.6-LIBERO-{Spatial,Object,Goal,Long}. Why these and
# not the alternatives:
#   - four PER-SUITE checkpoints, like NVIDIA's recipe (the other Isaac-GR00T
#     format candidate, 0xAnkitSingh/GR00T-N1.6-LIBERO, is a single all-4
#     checkpoint trained 40K steps at global batch 16 -- a different recipe);
#   - trainer_state.json says global_step=20000 / max_steps=20000, matching
#     NVIDIA's MAX_STEPS=20000;
#   - rng_state_0..7.pth => 8 training GPUs, matching NVIDIA's NUM_GPUS=8;
#   - Isaac-GR00T on-disk format (config.json + processor_config.json +
#     experiment_cfg/ + statistics.json), which Gr00tPolicy loads directly;
#     aravindhs-NV/gr00t_n1d6_libero_*_640bs20k are LeRobot-format and would
#     need a different loader.
#
# This model row must therefore be reported as a third-party N1.6 LIBERO
# reproduction, NOT as an NVIDIA-released checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
source shells/libero_crc_env.sh

mkdir -p logs
LOG="logs/download_libero_gr00t_n16_ckpts_$(date -u +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
echo "=== download_libero_gr00t_n16_ckpts.sh pid=$$ $(date -u +%FT%TZ) ==="

# repo:revision, pinned 2026-09-19 from huggingface.co/api/models/<id>
REVS=(
  "TJ-chen/GR00T-N1.6-LIBERO-Spatial:94cd87ad49fad958ad86a1c6b164fc02be24f729"
  "TJ-chen/GR00T-N1.6-LIBERO-Object:424afadfa4899585c7ed7b07df97a62cde9f206c"
  "TJ-chen/GR00T-N1.6-LIBERO-Goal:bc9d9df1f6d1c6928e083e875ef41b0c5cdb40b4"
  "TJ-chen/GR00T-N1.6-LIBERO-Long:324482759779a9495108c41fdc71505da75be474"
)

DEST_ROOT="$CRC_RUNTIME_ROOT/checkpoints/GR00T-N1.6-LIBERO"
mkdir -p "$DEST_ROOT"

for entry in "${REVS[@]}"; do
    repo="${entry%%:*}"; rev="${entry##*:}"
    suite_raw="${repo##*-}"                       # Spatial / Object / Goal / Long
    case "$suite_raw" in
        Spatial) suite=libero_spatial ;;
        Object)  suite=libero_object ;;
        Goal)    suite=libero_goal ;;
        Long)    suite=libero_10 ;;
        *) echo "unmapped suite $suite_raw" >&2; exit 2 ;;
    esac
    dest="$DEST_ROOT/$suite"
    if [[ -f "$dest/.download_complete" ]] && \
       [[ "$(cat "$dest/.download_complete")" == "$rev" ]]; then
        echo "[skip] $suite already at $rev"
        continue
    fi
    echo "[get ] $repo @ $rev -> $dest"
    # The big safetensors shards only; rng_state_*.pth and training_args.bin are
    # training artefacts we do not need for inference (and rng states are ~15 MB
    # x8 of noise).
    uvx --from "huggingface_hub[cli,hf_xet]==0.36.0" hf download "$repo" \
        --revision "$rev" --local-dir "$dest" \
        --exclude "rng_state_*.pth" "training_args.bin" "optimizer.pt" "scheduler.pt"
    echo "$rev" > "$dest/.download_complete"
    du -sh "$dest"
done

echo "=== all checkpoints present under $DEST_ROOT ==="
ls -la "$DEST_ROOT"
echo "log: $LOG"
