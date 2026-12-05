#!/usr/bin/env bash
# Continue the parkour PPO/AMP checkpoint on the SSR stairs terrain, with crash supervision.
#
#   task   : Instinct-Parkour-Target-Amp-Stairs-G1-v0
#   base   : logs/instinct_rl/g1_parkour/2026-11-15_22-33-22/model_20000.pt
#   envs   : 4096 (the 2026-11-15 parkour run proved 4096 fits in 24 GB)
#   saving : every 500 iterations (agent cfg G1ParkourStairsPPORunnerCfg.save_interval)
#
# Every launch writes a NEW timestamped run dir under logs/instinct_rl/g1_parkour_stairs/; the
# supervisor resumes from the highest-iteration checkpoint found there (falling back to
# model_20000.pt of the parkour run on the very first launch), so a crash costs at most one
# checkpoint interval.
set -u

REPO=/home/aimech/Project/unitree/staris-mj
PY=/home/aimech/Project/unitree/InstinctMJ/.venv/bin/python
BASE_RUN=/home/aimech/Project/unitree/staris-mj/logs/instinct_rl/g1_parkour/2026-11-15_22-33-22
EXP=g1_parkour_stairs
TASK=Instinct-Parkour-Target-Amp-Stairs-G1-v0
NUM_ENVS=${NUM_ENVS:-4096}

cd "$REPO" || exit 1
export PYTHONPATH="$REPO/src"
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
# Keep EGL/Warp device explicit: the machine also drives a desktop session on the same GPU.
export MUJOCO_EGL_DEVICE_ID=0
export WARP_CACHE_PATH=${WARP_CACHE_PATH:-/home/aimech/.cache/warp/1.18.0}

mkdir -p logs
LOG=logs/train_parkour_stairs.log

latest_checkpoint() {
  # Highest-iteration checkpoint of the new experiment: prints "<run_dir> <checkpoint_file>".
  find "logs/instinct_rl/$EXP" -maxdepth 2 -name 'model_*.pt' -printf '%f\t%h\n' 2>/dev/null \
    | sed 's/^model_//; s/\.pt\t/\t/' \
    | sort -k1,1n \
    | tail -1 \
    | awk -F'\t' '{printf "%s\tmodel_%s.pt", $2, $1}'
}

attempt=0
while true; do
  attempt=$((attempt + 1))
  found=$(latest_checkpoint)
  if [ -n "$found" ]; then
    load_run=$(printf '%s' "$found" | cut -f1)
    checkpoint=$(printf '%s' "$found" | cut -f2)
    # ``instinct_mj`` only resolves an absolute ``load_run`` outside the new run's log root
    # (train.py:240); a relative one is matched against the fresh run dir and fails.
    load_run=$(cd "$load_run" 2>/dev/null && pwd)
  else
    load_run=$BASE_RUN
    checkpoint=model_20000.pt
  fi
  {
    echo "=================================================================="
    echo "[supervisor] attempt $attempt  $(date '+%F %T %Z')"
    echo "[supervisor] resume ${load_run}/${checkpoint}  num_envs=${NUM_ENVS}"
    echo "=================================================================="
  } >>"$LOG"

  "$PY" -m instinct_mj.scripts.instinct_rl.train "$TASK" \
    --num-envs "$NUM_ENVS" \
    --agent.resume True \
    --agent.load-run "$load_run" \
    --agent.load-checkpoint "$checkpoint" \
    --agent.max-iterations 30000 \
    >>"$LOG" 2>&1
  status=$?

  # 0 means the iteration budget was reached -- nothing left to supervise.
  if [ $status -eq 0 ]; then
    echo "[supervisor] training finished normally at $(date '+%F %T %Z')" >>"$LOG"
    break
  fi
  printf '[supervisor] exit=%s at %s; restarting in 60 s\n' "$status" "$(date '+%F %T %Z')" >>"$LOG"
  sleep 60
done
