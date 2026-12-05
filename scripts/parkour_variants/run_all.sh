#!/usr/bin/env bash
# Launch the FOUR treatment variants (G1..G4), one per idle GPU, and keep only model_*.pt.
# The control (G0, stock coefficients) is meant to run on the local machine:
#   bash scripts/parkour_variants/run_all.sh                  # G1..G4 on GPUs 0 1 2 3
#   GPUS="0 2 3 5" bash scripts/parkour_variants/run_all.sh
#   GROUPS="G0" bash scripts/parkour_variants/run_all.sh      # run the control instead
#
# Each run: 2048 envs, 300k iterations, save every 7500, wide treads (0.45 m), no resume.
# supermimic_state_*.pt (139 MB each) are deleted every 60 s -- they are only needed to RESUME,
# which these from-scratch runs never do. model_*.pt (22 MB) are kept for play / eval.
set -euo pipefail
cd "$(dirname "$0")/../.."

GPUS=${GPUS:-"0 1 2 3"}
GROUPS=${GROUPS:-"G1 G2 G3 G4"}
export INSTINCT_STAIR_WIDTH=${INSTINCT_STAIR_WIDTH:-0.45}
export MUJOCO_GL=${MUJOCO_GL:-egl}
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

LOG_DIR=${LOG_DIR:-$HOME/parkour_variants/logs}
mkdir -p "$LOG_DIR"
find logs/instinct_rl/g1_parkour_supermimic -name 'supermimic_state_*.pt' -delete 2>/dev/null || true

# ① sidecar cleaner (only model_*.pt survive)
nohup bash -c 'while true; do find logs/instinct_rl/g1_parkour_supermimic \
  -name "supermimic_state_*.pt" -delete 2>/dev/null; sleep 60; done' \
  > "$LOG_DIR/rm_state.log" 2>&1 &
echo "sidecar cleaner pid $!"

# ② one process per GPU
i=0
for G in $GROUPS; do
  gpu=$(echo $GPUS | cut -d' ' -f$((i + 1)))
  CUDA_VISIBLE_DEVICES="$gpu" nohup .venv/bin/python scripts/parkour_variants/launch_variant.py \
      --group "$G" --num-envs 2048 --iters 300000 --save-interval 7500 \
      > "$LOG_DIR/$G.out" 2>&1 &
  echo "$G  ->  GPU $gpu  (pid $!)  log: $LOG_DIR/$G.out"
  i=$((i + 1))
done

echo
echo "watch:   tail -f $LOG_DIR/G0.out"
echo "gpus :   nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv"
echo "stop :   pkill -f launch_variant.py"
