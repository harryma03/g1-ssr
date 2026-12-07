# G1 双向台阶 SSR

[![mjlab](https://img.shields.io/badge/framework-mjlab-4C7AF2.svg)](https://github.com/mujocolab/mjlab)
[![MuJoCo Warp](https://img.shields.io/badge/simulator-MuJoCo%20Warp-silver.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://docs.python.org/3/)
[![instinct_rl](https://img.shields.io/badge/training-instinct__rl-brightgreen.svg)](https://github.com/project-instinct/instinct_rl)

本仓库的双向台阶 SSR 任务面向 Unitree G1，支持从随机初始化训练前进、暂停和后退。课程、权重迁移和 Sim2Sim 导出见 [双向 SSR 文档](docs/STAIRS_SSR_BIDIRECTIONAL.md)。

## 环境配置

在 Linux x86_64 上使用 Git、uv、Python 3.11 和可用的 NVIDIA GPU。以下命令在仓库根目录执行。首次安装时检出同级的 `mjlab 1.6.0`：

```bash
git clone https://github.com/mujocolab/mjlab.git ../mjlab
git -C ../mjlab checkout 8bb2bc9e187797689ec82c78c35019afd2fd0376
```

如果同级仓库已检出到该提交，可跳过这一步。`uv run --locked --python 3.11` 会根据 `uv.lock` 自动创建或同步项目的 `.venv`，并安装同级目录的 `mjlab` 和锁定 Git 提交的 `instinct_rl`。

```bash
nvidia-smi
uv run --locked --python 3.11 python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable"; print(torch.cuda.get_device_name(0))'
```

## 训练双向 SSR

用 4096 个环境启动短 PPO rollout 与独立 GRU 序列训练。PPO 每 32 步更新，辅助学习器每 128 步采样 512 条序列，每组最多 32 条。序列前 16 步用于 burn-in，之后每 32 步截断反传，episode 边界重置 hidden。

```bash
MUJOCO_GL=egl INSTINCT_SSR_PROFILE_DETAIL=1 uv run --locked --python 3.11 \
  python scripts/stairs/train_bidirectional_ssr.py \
  --mode scratch --num-envs 4096 --seed 42 --device cuda:0 \
  --ppo-rollout-steps 32 --memory-sequence-length 128 \
  --memory-sequences-per-update 512 --memory-micro-batch 32 --memory-burn-in-steps 16 \
  --episode-length-s 30 --gru-hidden-dim 256 --rear-latent-dim 32 \
  --rear-map-shape 19 11 --rear-map-coef 2.0 --auxiliary-env-batch 256 \
  --solver-iterations 20 --ls-iterations 40 --max-iterations 12
```

该命令用于对照实验 C，累计 1,572,864 个环境交互。用下列相同交互预算测量 A 和 B。三组均使用 seed 42。在同一块 GPU 上依次运行，汇总各轮总耗时后计算综合 FPS。TensorBoard 中的 `Profile/rollout_env_steps_per_s` 包含策略推理和采样，物理步进时间见 `Profile/physics_step_cuda_s`。

```bash
MUJOCO_GL=egl INSTINCT_SSR_PROFILE_DETAIL=1 uv run --locked --python 3.11 \
  instinct-train Instinct-stairs-Teleop-PPO-G1-V0 \
  --num-envs 4096 --device cuda:0 --agent.seed 42 --agent.num-steps-per-env 24 \
  --env.episode-length-s 30 --env.sim.mujoco.iterations 20 \
  --env.sim.mujoco.ls-iterations 40 --agent.max-iterations 16

MUJOCO_GL=egl INSTINCT_SSR_PROFILE_DETAIL=1 uv run --locked --python 3.11 \
  python scripts/stairs/train_bidirectional_ssr.py \
  --mode scratch --num-envs 4096 --seed 42 --device cuda:0 \
  --num-steps-per-env 128 --episode-length-s 30 --gru-hidden-dim 256 \
  --rear-latent-dim 32 --rear-map-shape 19 11 --rear-map-coef 2.0 \
  --auxiliary-env-batch 256 --solver-iterations 20 --ls-iterations 40 --max-iterations 3
```

C 的 512 条分层样本优先覆盖有可见后方标签的窗口。使用 `Prediction/rear_supervised_pixels` 和 `Prediction/rear_supervised_frames` 核对有效监督量。若要先验证与 B 等量的辅助训练，可将 C 改为 `--memory-sequences-per-update 4096 --memory-burn-in-steps 0`。沿用 B 的 30,000 轮交互预算时，C 的累计目标为 120,000 轮。

双向日志和权重写入 `logs/instinct_rl/g1_stairs_bidirectional_ssr/`。使用 `--mode resume --checkpoint /path/to/run/last.pt` 恢复，`--max-iterations` 表示累计目标。续训从新环境状态开始累积辅助窗口，沿用 checkpoint 的课程进度和序列配置。已有原版训练权重时，可用 `--mode pretrained --checkpoint /path/to/ssr.pt` 初始化。

终端默认每轮打印 task、foothold、style reward 和 FPS。该轮结束的 episode 还会打印各 reward 项的累计值均值。可用 `--log-interval 10` 每 10 轮打印一次，或在启动命令末尾加 `2>&1 | tee ssr-train.log` 保存终端输出。

## 播放双向 SSR

将下方路径换成双向训练输出的 `last.pt`。在图形桌面运行，可用手柄输入前进、停止和后退指令，地图窗口显示预测和仿真真值：

```bash
uv run --locked --python 3.11 python scripts/stairs/play_ssr.py \
  --task Instinct-stairs-Bidirectional-SSR-G1-Play-v0 \
  --checkpoint-file /path/to/run/last.pt \
  --viewer native --gamepad --map-window
```

## SuperMimic

InstinctMJ also supports the G1 perceptive shadowing parkour policy (`Instinct-Perceptive-Shadowing-G1-*`, depth camera) with
**SuperMimic**: the simulator only collects data, one differentiable world model predicts the robot state and the visual latent of
the policy's depth encoder, and the policy is trained by backpropagation through 32-step imagined rollouts. No PPO. InstinctMJ is
the `mjlab` port of [InstinctLab](https://github.com/project-instinct/InstinctLab) ([Project-Instinct](https://project-instinct.github.io/)).

![world model](src/instinct_mj/rl/supermimic/assets/world_model_simple.png)

One RTX 3090, 1024 environments: **97% success** on the 10 motions of the released dataset (diveroll, knee climb onto a 50 cm
step, jump-sit, roll vault) after 8000 iterations (3.2 h). Method, results and configuration:
[src/instinct_mj/rl/supermimic/README.md](src/instinct_mj/rl/supermimic/README.md).

The same method also trains the goal-reaching parkour policy (`Instinct-Parkour-Target-Amp-SuperMimic-G1-*`: depth camera,
target point, AMP style reward): terrain curriculum level about 6 (of 0–9), and about 90% of the 20 s episodes end without a fall after 8.4 h.

### Data and weights

Download from the [SuperMimic release](https://github.com/project-instinct/InstinctMJ/releases/latest):

- `20251116_50cm_kneeClimbStep1.zip`: the dataset. Unzip into `~/Datasets/` (the default `MOTION_FOLDER` in
  `src/instinct_mj/tasks/shadowing/perceptive/config/g1/perceptive_shadowing_cfg.py`).
- The trained policy checkpoint, its ONNX export and the world-model state (to resume training).

### Usage

```bash
# train
uv run instinct-train Instinct-Perceptive-Shadowing-G1-v0 --num-envs 1024
# evaluate (success rate per motion)
uv run python -m instinct_mj.scripts.supermimic.evaluate --checkpoint <run>/model_<it>.pt --motion-folder ~/Datasets/20251116_50cm_kneeClimbStep1 --num-envs 128
# web viewer (viser)
uv run python webplay_supermimic.py <run>/model_<it>.pt
# play + ONNX export
uv run instinct-play Instinct-Perceptive-Shadowing-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt --viewer none --export-onnx True
```

Runs are written to `logs/instinct_rl/g1_perceptive_shadowing/`.

Parkour (motion reference for the style reward in `~/Xyk/Datasets/data&model/parkour_motion_reference`, see
`src/instinct_mj/tasks/parkour/README.md`); `instinct-train` cannot parse the parkour env cfg, so use the launcher:

```bash
uv run python -m instinct_mj.scripts.supermimic.train_parkour --num-envs 1024 --agent.max-iterations 40000
uv run python webplay_parkour_supermimic.py <run>/model_<it>.pt
# gamepad teleop play (Xbox sticks instead of navigate-to-point, camera follows the robot)
uv run instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt \
  --num-envs 1 --use-onnx True --gamepad True --viewer native
# same, plus the SSR foothold predictor's imagined landing points (restored from <run>/supermimic_state_<it>.pt)
uv run instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt \
  --num-envs 1 --use-onnx True --gamepad True --viewer native --foothold-viz True
# ... and spawn on a chosen terrain cell (name or column index; level = difficulty row, 0-based)
uv run instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt \
  --num-envs 1 --use-onnx True --gamepad True --viewer native --foothold-viz True \
  --terrain-type pyramid_stairs_inv --terrain-level 3
```

Spawn pinning (`--terrain-type/--terrain-level/--terrain-rows/--terrain-pin-all`): the play cfg generates a
4 x 10 terrain and spawns each robot on a random cell (the reset event and the curriculum re-draw cells, so the
pin is frozen across `X` resets). `--terrain-type` accepts a sub-terrain name (unique substring such as
`inv_high`, or the full name), or a column index; the available columns are printed at startup, e.g.
`0:perlin_rough, 1:perlin_rough_stand, 2:square_gaps, 3:pyramid_stairs, 4:pyramid_stairs_high,
5:pyramid_stairs_inv, 6:pyramid_stairs_inv_high, 7:boxes, 8:mesh_boxes, 9:hf_pyramid_slope_inv`.
`--terrain-level` is a row index, so with the default 4 rows only 0..3 exist; pass `--terrain-rows 10`
to reach the harder stair levels of the training terrain (bigger build, more memory).

Runs are written to `logs/instinct_rl/g1_parkour_supermimic/`.

## Acknowledgements

This work builds on **SuperMimic** (Liao et al., CoRL 2026), whose method this branch follows, and on
[**supermimic_vibed**](https://github.com/zita-ch/supermimic_vibed) by Chong Zhang (ETH Zurich, MIT License), the open
reproduction from which the world model, replay buffer, rotation utilities and training loop were adapted. Many thanks to the
authors of both. This branch is not affiliated with the SuperMimic authors.

```bibtex
@misc{liao2026supermimic,
  title         = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author        = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  year          = {2026},
  eprint        = {2610.28480},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  note          = {CoRL 2026},
  url           = {https://arxiv.org/abs/2610.28480}
}

@misc{zhang2026supermimicvibed,
  title        = {supermimic\_vibed: an open reproduction of SuperMimic},
  author       = {Zhang, Chong},
  year         = {2026},
  howpublished = {\url{https://github.com/zita-ch/supermimic_vibed}}
}
```

## License

[CC BY-NC 4.0](LICENSE): no commercial use. Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md) and
[CONTRIBUTOR_AGREEMENT.md](CONTRIBUTOR_AGREEMENT.md).

Checkpoints trained outside InstinctMJ are not compatible: the joint order comes from the MJCF and differs from IsaacLab.
