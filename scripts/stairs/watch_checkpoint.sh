#!/usr/bin/env bash
# Wait until the running training writes a NEW checkpoint, then exit (so the agent is woken up
# exactly once per 500-iteration save instead of polling).
#
#   bash scripts/stairs/watch_checkpoint.sh                 # newest run dir of $EXP
#   bash scripts/stairs/watch_checkpoint.sh <run_dir>
#
# Exit codes: 0 = new checkpoint (path on stdout), 1 = training died, 2 = timeout.
set -u

REPO=/home/aimech/Project/unitree/staris-mj
EXP=${EXP:-g1_parkour_stairs}
MAX_WAIT=${MAX_WAIT:-21600}   # 6 h ceiling so a hung watcher still reports back
cd "$REPO" || exit 2

run_dir=${1:-}
if [ -z "$run_dir" ]; then
  run_dir=$(ls -d logs/instinct_rl/"$EXP"/*/ 2>/dev/null | sort | tail -1)
fi
run_dir=${run_dir%/}
if [ -z "$run_dir" ] || [ ! -d "$run_dir" ]; then
  echo "no run directory found under logs/instinct_rl/$EXP" >&2
  exit 2
fi

newest() { ls "$run_dir"/model_*.pt 2>/dev/null | sed 's/.*model_//; s/\.pt//' | sort -n | tail -1; }

start=$(newest)
echo "[watch] run=$run_dir start_iteration=${start:-none} $(date '+%F %T %Z')"

elapsed=0
while [ "$elapsed" -lt "$MAX_WAIT" ]; do
  sleep 60
  elapsed=$((elapsed + 60))
  now=$(newest)
  if [ -n "$now" ] && [ "$now" != "$start" ]; then
    echo "[watch] new checkpoint $run_dir/model_$now.pt $(date '+%F %T %Z')"
    exit 0
  fi
  if ! pgrep -f "[i]nstinct_mj.scripts.instinct_rl.train" >/dev/null; then
    echo "[watch] training process is gone $(date '+%F %T %Z')" >&2
    exit 1
  fi
done
echo "[watch] timeout after ${MAX_WAIT}s, still no new checkpoint" >&2
exit 2
