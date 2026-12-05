#!/usr/bin/env bash
# =============================================================================
# SSR 台阶策略 sim2sim 启动脚本
#   参考 hiking-in-the-wild-sim2sim/sim2sim/scripts/run.sh 的组织方式（模式 + 环境变量 +
#   自动挑解释器），但 SSR 的观测是 2064 维（8x96 本体历史 + 36x36 深度 + 256 维递推隐状态），
#   参考仓库里那套 DDS <-> C++ 控制器的接口没法直接复用，所以这里把"物理 + 策略"放在同一个
#   python 进程里跑（无 DDS、无 C++）：
#
#       bash scripts/sim2sim/run_ssr.sh              # all：缺 ONNX/deploy.yaml 先导出，再跑仿真
#       bash scripts/sim2sim/run_ssr.sh export       # 只导出 ONNX + deploy_ssr.yaml
#       bash scripts/sim2sim/run_ssr.sh check        # 只做静态检查（ONNX I/O + deploy 参数）
#       bash scripts/sim2sim/run_ssr.sh sim          # 只跑仿真
#
#   环境变量：
#     PYTHON=python3              解释器（默认自动找能 import mujoco/onnxruntime/yaml 的）
#     RUN=<run 目录>              训练 run（默认：logs/instinct_rl/g1_stairs_ssr 里最新的一个）
#     CKPT=model_7500.pt          检查点（默认：RUN 里最新的 model_*.pt）
#     ONNX=<path>                 自定义 ONNX（默认 <RUN>/exported/ssr_policy.onnx）
#     DEVICE=cuda:0               导出时构环境/加载权重的设备（无 GPU 用 cpu）
#     TERRAIN=flat|stairs         仿真地形（默认 flat）
#     VIEWER=native|none          默认 native（无 DISPLAY 时自动 none）
#     VX=0.6 VY=0.0 YAW=0.0       速度指令（会按训练范围裁剪）
#     SIM_SECONDS=20              仿真时长（秒）
#     DEPTH=ray|zero              深度来源（zero = 盲目消融，深度恒为 2.5 m）
#     MJCF=<path>                 机器人模型（默认训练用的 with_shoe MJCF）
# =============================================================================
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MODE="${1:-all}"

RUN="${RUN:-}"
CKPT="${CKPT:-}"
ONNX="${ONNX:-}"
DEVICE="${DEVICE:-cuda:0}"
TERRAIN="${TERRAIN:-flat}"
VIEWER="${VIEWER:-}"
VX="${VX:-0.6}"
VY="${VY:-0.0}"
YAW="${YAW:-0.0}"
SECONDS_RUN="${SIM_SECONDS:-20}"
DEPTH="${DEPTH:-ray}"
MJCF="${MJCF:-$ROOT/src/instinct_mj/tasks/parkour/mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml}"

# ---- 解释器：挑一个能 import 仿真依赖的 -------------------------------------
if [ -z "${PYTHON:-}" ]; then
  for c in "$ROOT/.venv/bin/python" \
           "$HOME/Project/unitree/InstinctMJ/.venv/bin/python" \
           python3 /usr/bin/python3; do
    if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then
      if "$c" -c 'import mujoco, onnxruntime, numpy, yaml' >/dev/null 2>&1; then
        PYTHON="$c"; break
      fi
    fi
  done
  PYTHON="${PYTHON:-python3}"
fi

# ---- run / checkpoint 自动发现 ---------------------------------------------
if [ -z "$RUN" ]; then
  RUN="$(ls -dt "$ROOT"/logs/instinct_rl/g1_stairs_ssr/*/ 2>/dev/null | head -1 || true)"
fi
if [ -z "$RUN" ] || [ ! -d "$RUN" ]; then
  echo "[run_ssr] 找不到训练 run（用 RUN=<dir> 显式指定）" >&2
  exit 1
fi
RUN="${RUN%/}"
if [ -z "$CKPT" ]; then
  # 优先最新的 model_<N>.pt（忽略 model_interrupted.pt 这类断点存档）
  CKPT="$(basename "$(ls -t "$RUN"/model_*.pt 2>/dev/null | grep -E '/model_[0-9]+\.pt$' | head -1 || true)")"
  [ -z "$CKPT" ] && CKPT="$(basename "$(ls -t "$RUN"/model_*.pt 2>/dev/null | head -1 || true)")"
fi
if [ -z "$CKPT" ] || [ ! -f "$RUN/$CKPT" ]; then
  echo "[run_ssr] $RUN 里没有可用的 model_*.pt（用 CKPT=<name> 指定）" >&2
  exit 1
fi
DEPLOY="$RUN/exported/deploy_ssr.yaml"
[ -z "$ONNX" ] && ONNX="$RUN/exported/ssr_policy.onnx"

# ---- viewer 默认值（无显示器自动 none）-------------------------------------
if [ -z "$VIEWER" ]; then
  if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]; then VIEWER="native"; else VIEWER="none"; fi
fi

# ---- 运行环境 --------------------------------------------------------------
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
if [ "$VIEWER" = "native" ]; then export MUJOCO_GL="${MUJOCO_GL:-glfw}"; else export MUJOCO_GL="${MUJOCO_GL:-egl}"; fi
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-0}"

do_export() {
  echo "[run_ssr] 导出 ONNX : $RUN/$CKPT -> $RUN/exported/"
  "$PYTHON" "$ROOT/scripts/stairs/play_ssr.py" \
    --checkpoint-file "$RUN/$CKPT" \
    --viewer none --device "$DEVICE" \
    --export-onnx --export-only
  echo "[run_ssr] 生成 deploy: $DEPLOY"
  "$PYTHON" "$ROOT/scripts/sim2sim/make_deploy_cfg.py" --run "$RUN" --mjcf "$MJCF"
}

do_check() {
  "$PYTHON" - "$ONNX" "$DEPLOY" <<'PY'
import sys
import onnxruntime as ort
import yaml

onnx_path, deploy = sys.argv[1], sys.argv[2]
s = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
print("[check] onnx  :", onnx_path)
for i in s.get_inputs():
    print(f"[check]   in  {i.name:16s} {i.shape}")
for o in s.get_outputs():
    print(f"[check]   out {o.name:16s} {o.shape}")
cfg = yaml.safe_load(open(deploy, encoding="utf-8"))
print(f"[check] deploy: {len(cfg['joint_names'])} joints, action_scale {cfg['action_scale'][:2]}, "
      f"kp {cfg['kp'][:2]}, control {1.0 / cfg['control_dt']:.0f} Hz, depth {cfg['depth']['out']}")
print(f"[check] command limits: {cfg['command_ranges']['limits']}")
assert len(cfg["joint_names"]) == 29, "SSR requires 29 joints"
assert cfg["obs"]["dim"] == 2064, cfg["obs"]["dim"]
PY
}

do_sim() {
  [ -f "$ONNX" ] || { echo "[run_ssr] 缺 ONNX：$ONNX（先跑 export）" >&2; exit 1; }
  [ -f "$DEPLOY" ] || { echo "[run_ssr] 缺 deploy_ssr.yaml：$DEPLOY（先跑 export）" >&2; exit 1; }
  echo "[run_ssr] python   : $PYTHON"
  echo "[run_ssr] run      : $RUN"
  echo "[run_ssr] ckpt/onnx: $CKPT / $ONNX"
  echo "[run_ssr] terrain  : $TERRAIN | viewer $VIEWER | depth $DEPTH | ${SECONDS_RUN}s | cmd ($VX, $VY, $YAW)"
  "$PYTHON" "$ROOT/scripts/sim2sim/sim2sim_ssr.py" \
    --cfg "$DEPLOY" --onnx "$ONNX" \
    --terrain "$TERRAIN" --viewer "$VIEWER" --depth "$DEPTH" \
    --seconds "$SECONDS_RUN" --vx "$VX" --vy "$VY" --yaw "$YAW"
}

case "$MODE" in
  all)
    [ -f "$ONNX" ] || do_export
    [ -f "$DEPLOY" ] || do_export
    do_check
    do_sim
    ;;
  export) do_export ;;
  check)  do_check ;;
  sim)    do_sim ;;
  *) echo "用法: bash scripts/sim2sim/run_ssr.sh [all|export|check|sim]" >&2; exit 1 ;;
esac
