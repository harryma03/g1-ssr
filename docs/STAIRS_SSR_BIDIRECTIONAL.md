# G1 双向感知 SSR

训练任务为 `Instinct-stairs-Bidirectional-SSR-G1-v0`，交互任务为
`Instinct-stairs-Bidirectional-SSR-G1-Play-v0`。原版任务
`Instinct-stairs-Teleop-PPO-G1-V0` 继续作为前进基线。

## 训练与续训

在仓库根目录使用 [README 的 uv 环境](../README.md#环境配置)运行。默认模式为 `scratch`，随机初始化模型和优化器。传入权重后可省略 `--mode`，启动器会按 checkpoint 格式判断 `pretrained` 或 `resume`。

```bash
# 16 个环境验证完整的 256 步采样与优化
MUJOCO_GL=egl uv run --locked --python 3.11 python scripts/stairs/train_bidirectional_ssr.py --num-envs 16 --max-iterations 2 --device cuda:0

# 正式从零训练
MUJOCO_GL=egl uv run --locked --python 3.11 python scripts/stairs/train_bidirectional_ssr.py --num-envs 4096 --num-steps-per-env 256 --episode-length-s 30 --max-iterations 30000 --device cuda:0

# 续训，30000 为累计迭代上限
MUJOCO_GL=egl uv run --locked --python 3.11 python scripts/stairs/train_bidirectional_ssr.py --mode resume --checkpoint /path/to/run/last.pt --max-iterations 30000 --device cuda:0
```

`pretrained` 可选用原版 `g1-stairs-ssr-v1` 权重初始化。加载结果会列出已加载、新增、缺失及不兼容的参数。优化器从头创建；AMP 张量尺寸不同时重新初始化判别器。

默认 episode 为 30 秒，每环境 rollout 为 256 步，GRU 宽度为 256，rear latent 为 32，
rear map 为 19×11，重建损失权重为 2.0。启动脚本的 `--help` 列出这些参数的覆盖方式。
预测更新默认按 32 步做 TBPTT，段间保留 hidden 数值并截断梯度。每次运行的 rollout 和网络维度在启动时固定。原版权重迁移需要保持 GRU 宽度 256 才能完整
复用对应张量。可用 `--auxiliary-env-batch` 缩小按时间重放时的环境批次。
通用训练入口的代理配置在 `G1BidirectionalSSRRunnerCfg`，课程阈值在
`BidirectionalCurriculumCfg`。日志和权重位于 `logs/instinct_rl/g1_stairs_bidirectional_ssr/`。

检查 `Train/skipped_ppo`、`Train/skipped_prediction`、损失和
`Performance/gpu_memory`。显存标量以 MiB 记录 PyTorch 峰值保留显存，也要查看
`nvidia-smi` 的进程峰值以覆盖 Warp 等分配。

## 显存排查

在训练机独占 GPU 时，先从 1024 环境、128 步 rollout 和辅助批次 8 开始测量。连续完成三轮且显存有余量后，再分别提高环境数和 rollout 长度：

```bash
INSTINCT_SSR_PROFILE_MEMORY=1 PYTORCH_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl uv run --locked --python 3.11 \
  python scripts/stairs/train_bidirectional_ssr.py --mode scratch --device cuda:0 \
  --num-envs 1024 --num-steps-per-env 128 --auxiliary-env-batch 8 \
  --episode-length-s 30 --max-iterations 3
```

`rollout_storage` 是 rollout 张量的实际字节数。`peak_allocated` 是对应阶段的 PyTorch 峰值，包含仍存活的 rollout 和仿真张量。`peak_reserved` 还包含 PyTorch 分配器缓存。`device_used` 是采样时整卡占用，包含 Warp 和其他进程。对比每轮 `released` 的 `allocated`，并用 `nvidia-smi` 单独观察训练进程的总显存。

CUDA Graph 保持启用。默认单次 PPO 更新最多使用 8192 条样本，prediction 的每个 TBPTT 子批次最多使用 32 条环境序列；默认辅助批次仍是 8。整轮样本继续参与更新。若要测 4096 环境，先确认 4096×128 可以完成三轮，再测试 4096×256。后续验证环境、Teacher 和后退诊断会额外使用显存，因此建议保留余量。

## 求解器诊断

双向训练任务使用 Newton 求解器，默认 `iterations=20`、`ls_iterations=40`。原版 SSR 的 10/20 来自 Parkour 基础环境。双向训练分配 `nconmax=64`，4096 环境下 Warp 全局接触容量 `naconmax=262144`，并分配每环境 384 条约束。CUDA Graph 和 Warp overflow 告警保持启用。启动时打印实际生效的参数。

```bash
INSTINCT_SSR_PROFILE_MEMORY=1 PYTORCH_ALLOC_CONF=expandable_segments:True MUJOCO_GL=egl uv run --locked --python 3.11 \
  python scripts/stairs/train_bidirectional_ssr.py --mode scratch --device cuda:0 \
  --num-envs 4096 --num-steps-per-env 128 --auxiliary-env-batch 256 \
  --episode-length-s 30 --max-iterations 3 --solver-diagnostics
```

`--solver-diagnostics` 统计每个物理子步的 solver/line-search 和容量标志。分母是环境数乘物理子步数。它还报告首次重置的最深接触对、最大穿透、接触力、关节驱动力矩和非有限值，以及采样、PPO、GRU prediction、落脚和 AMP 的分阶段耗时。对照实验可用 `--solver-iterations`、`--ls-iterations` 覆盖求解上限，用 `--nconmax`、`--njmax` 覆盖容量。诊断计数自身有开销，测正式吞吐时可省略该开关。

达到 262144 条转换的大 rollout 将观测和 AMP 张量放到固定页主存，训练时分块传回 GPU。4096×128 时主存转存量约 3.1 GiB，样本数和 dtype 保持不变。辅助批次参数 256 沿用现有的 32 序列单次 TBPTT 上限。

RTX 4090 的 Stage 0 三轮实测完成了 6291456 个环境物理子步，未观察到 solver、线搜索或容量上限命中。单环境约束数最高 223，全局接触数最高 110108，宽相位候选对最高 66666。每轮释放 rollout 后 PyTorch 已分配显存为 2963 MiB，整卡采样峰值为 17726 MiB。每轮用时 81.9～83.2 秒，其中采样 42.6～43.4 秒、PPO 5.8～5.9 秒、预测 32.3～32.8 秒。后续楼梯往返阶段仍需观察容量峰值。

## 课程与记忆

| 阶段 | 主往返课程 | 仅前进环境目标占比 | 参数更新 |
| --- | --- | --- | --- |
| 0 | 平地前进、正向上楼和下楼 | 100% | 前进策略、感知、Critic 和后方地图 |
| 1 | 加入平地前进、暂停和后退 | 50% | 混合训练，达标后保存冻结 Teacher |
| 2 | 逐级加入一到两级台阶 | 45% | 后方地图和往返策略，感知降低学习率 |
| 3 | 逐级扩展至三到五级台阶 | 35% | 延续模型和优化器 |
| 4 | 随机切换、暂停、后退速度与台阶几何 | 30% | 延续模型和优化器 |

各环境在自己的 episode reset 时采用当前配比和地形课程。始终有固定环境承担仅前进任务。
课程同时保留较简单的往返样本。往返成功依据实际通过的路线边缘、回到起点附近和未跌倒，
上行或下行依据实际地形高差和行进方向。台阶数与地形进度在 episode 内记录。基于真实 rollout 的
滑动窗口和独立固定前进测试推进课程。默认每 50 次迭代验证一次。Stage 0 要求固定平地、上楼和下楼三组中最低成功率达到 85%。Stage 1 继续要求前进达标，同时要求平地往返成功率达到 85%、跌倒率至多 10%。默认使用 5 个窗口。
Stage 2 起逐级要求往返成功率至少 85%、跌倒率至多 10%、rear RMSE 至多 5 cm、边缘误差至多 10 cm，并保留至少 95% 的 Teacher 固定前进成绩。持续退化可回退至 Stage 1。

Stage 0 就训练 MoE Actor、感知和 Critic。Teacher 在 Stage 1 达标进入 Stage 2 时从 Student 复制并冻结。Teacher 和 Student 使用同一观测序列推进各自的 hidden，Teacher 从下一次 episode 重置后开始提供正向动作监督。方向变化、暂停和 rollout 边界延续 hidden，真实 episode 结束时按环境清零。PPO 仍使用采样时的 latent、动作和 log probability。
后退和跨边界的 AMP 样本通过 mask 排除 style GAE、value loss、判别器训练及 replay。

地图监督采用训练相机射线为每个 episode 标记观察覆盖，另由 terrain sampler 标记数据有效性。
图中每个高度表示对应世界点的 `ground_z - root_z`，采样轴使用当前 root yaw。

| 合同 | 原版 | 双向默认 |
| --- | --- | --- |
| Policy 观测 | 2064，8×96 本体 + 1×36×36 前视深度 | 2064 |
| 循环 hidden / 原 latent | 256 / 48 | 256 / 48 |
| 原 Actor / 后退残差输入 | 147 / 无 | 147 / 179 |
| Critic 与 Foothold 输入 | 399 | 399 |
| 地图 | 基座 18×10、足端 2×10×5 | 增加后方 19×11 |
| Action | 29 | 29 |

后退残差以 `clamp(-cmd_vx / 0.15, 0, 1)` 加到原动作均值。
Checkpoint 包含迭代数、网络、可选教师、优化器、课程及滑动窗口、最佳成绩和学习率。
周期保存与正常结束更新 `last.pt`，中断另写 `model_interrupted.pt`。满足前进或双向评分条件时更新相应的
`best_forward.pt` 和 `best_bidirectional.pt`。续训重新 reset 仿真与两个 hidden。

## Play 与 Sim2Sim

```bash
python scripts/stairs/play_ssr.py --task Instinct-stairs-Bidirectional-SSR-G1-Play-v0 --checkpoint-file /path/to/run/last.pt --viewer native --gamepad --map-window

python scripts/stairs/play_ssr.py --checkpoint-file /path/to/run/last.pt --export-onnx --export-only
python scripts/sim2sim/make_deploy_cfg.py --run /path/to/run
python scripts/sim2sim/sim2sim_ssr.py --cfg /path/to/run/exported/deploy_ssr.yaml --terrain stairs --vx 0.4 --reverse-at 5 --hold 1 --backward-vx -0.25 --seconds 20
```

Play 可用手柄输入正速度、零速度和负速度，地图窗口显示仿真 GT 与预测。ONNX 接收
`proprio_history`、`depth`、`hidden_in`，输出动作、`hidden_out`、三个预测地图及速度。
部署合同在 `ssr_contract.json`，地图 GT 只用于训练或仿真调试。

## 验证记录

- Windows CPU，PyTorch 2.9.1+cpu。执行
  `python -m unittest discover -s validation/stairs_ssr_bidirectional -v`，
  10 项全部通过。迁移测试用仓库旧架构生成的 checkpoint，
  前后动作与旧 GRU 输出逐元素一致。ONNX Runtime 与 PyTorch 在正、零、负速度
  的连续 5 步序列上通过输出对比。
- 训练、Play、ONNX 配置生成、Sim2Sim 脚本的 `--help` 已执行。训练脚本的参数和配置映射
  通过单元测试。通用 `instinct-train` 模块在本机导入时缺少 `mjlab`，未完成仿真启动。
- 用仓库 G1 MJCF、未训练的 ONNX 和临时 PD 配置运行了 6 个 Sim2Sim 控制步，
  正、零、负指令均完成深度射线采样、循环推理和物理步进。
- 16 环境训练 smoke、1024 环境显存测量、原版实际权重迁移、Play 和训练后权重的
  Sim2Sim 待实测。当前没有五级台阶效果数据。
- 默认 256 步是 5.12 秒（20 ms 控制步长时）。它限制反传长度，前向 hidden 可以跨越多个
  rollout。用相同冻结测试集对比 256 与 320 或更长 rollout，按 1–5 级台阶和
  0、1、3、5 秒暂停分别记录返程成功率与地图误差。完整消融还包括原版直接后退、
  反向时清空 hidden、屏蔽 rear latent 和仿真 oracle。目前这些消融尚未实现为自动评估命令，
  256 步是否足够仍需实测。

## 代码位置

- `src/instinct_mj/rl/stairs_ssr/` 中新增 `bidirectional.py`、`command.py`、
  `curriculum.py`、`memory.py`、`route.py`，并更新 `algorithm.py`、`config.py`、
  `env.py`、`networks.py`、`runner.py`、`symmetry.py`、`terrain.py`。
- `src/instinct_mj/tasks/stairs/config/g1/` 中新增 `bidirectional_ssr_cfg.py`，
  更新 `__init__.py` 注册 Train 和 Play。方向奖励位于 `tasks/stairs/mdp/rewards_ssr.py`。
  `tasks/parkour/mdp/commands/` 中的 `commands_cfg.py` 和 `teleop_velocity_command.py`
  增加双向 Play 开关。
- `scripts/stairs/` 中新增 `train_bidirectional_ssr.py` 并更新 `play_ssr.py`。
  `src/instinct_mj/scripts/instinct_rl/train.py` 接入 checkpoint 参数。
  `scripts/sim2sim/` 中更新 `make_deploy_cfg.py` 和 `sim2sim_ssr.py`。
  回归测试位于 `validation/stairs_ssr_bidirectional/test_bidirectional.py`。
