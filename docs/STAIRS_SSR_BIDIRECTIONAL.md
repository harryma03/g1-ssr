# G1 双向感知 SSR

训练任务为 `Instinct-stairs-Bidirectional-SSR-G1-v0`，交互任务为
`Instinct-stairs-Bidirectional-SSR-G1-Play-v0`。原版任务
`Instinct-stairs-Teleop-PPO-G1-V0` 继续作为前进基线。

## 训练与续训

以下命令在已安装项目、mjlab、InstinctRL 和 CUDA 运行时的仓库根目录执行。使用原版
`g1-stairs-ssr-v1` 的训练 checkpoint。首次启动时会打印已加载、新增、缺失和不兼容的键。
旧 optimizer 不迁移。AMP 张量尺寸改变时会重新初始化判别器并打印报告。

```bash
# 先小规模检查完整的 256 步采样和优化路径
python scripts/stairs/train_bidirectional_ssr.py --checkpoint /path/to/ssr.pt --num-envs 16 --max-iterations 2

# 在目标 GPU 上测正式环境数量的峰值显存
python scripts/stairs/train_bidirectional_ssr.py --checkpoint /path/to/ssr.pt --num-envs 1024 --max-iterations 1

# 一次启动，按实际指标推进全部课程
python scripts/stairs/train_bidirectional_ssr.py --checkpoint /path/to/ssr.pt --num-envs 1024 --max-iterations 10000

# 从保存的迭代数和课程继续，10000 表示累计目标
python scripts/stairs/train_bidirectional_ssr.py --checkpoint /path/to/run/last.pt --num-envs 1024 --max-iterations 10000
```

默认 episode 为 30 秒，每环境 rollout 为 256 步，GRU 宽度为 256，rear latent 为 32，
rear map 为 19×11，重建损失权重为 2.0。启动脚本的 `--help` 列出这些参数的覆盖方式。
每次运行的 rollout 和网络维度在启动时固定。原版权重迁移需要保持 GRU 宽度 256 才能完整
复用对应张量。可用 `--auxiliary-env-batch` 缩小按时间重放时的环境批次。
通用训练入口的代理配置在 `G1BidirectionalSSRRunnerCfg`，课程阈值在
`BidirectionalCurriculumCfg`。日志和权重位于 `logs/instinct_rl/g1_stairs_bidirectional_ssr/`。

检查 `Train/skipped_ppo`、`Train/skipped_prediction`、损失和
`Performance/gpu_memory`。显存标量以 MiB 记录 PyTorch 峰值保留显存，也要查看
`nvidia-smi` 的进程峰值以覆盖 Warp 等分配。

## 课程与记忆

| 阶段 | 主往返课程 | 仅前进环境目标占比 | 参数更新 |
| --- | --- | --- | --- |
| 1 | 平地前进、暂停、后退 | 50% | 后方地图分支、后退残差和 Critic |
| 2 | 一级到二级台阶 | 45% | 增加低学习率的原感知和 GRU |
| 3 | 逐级扩展到五级台阶 | 35% | 延续同一模型和优化器 |
| 4 | 不同踏面和高度、非均匀台阶、随机反向时机和暂停 | 30% | 延续同一模型和优化器 |

各环境在自己的 episode reset 时采用当前配比和地形课程。始终有固定环境承担仅前进任务。
课程同时保留较简单的往返样本。往返成功依据实际通过的路线边缘、回到起点附近和未跌倒，
上行或下行依据实际地形高差和行进方向。台阶数与地形进度在 episode 内记录。基于真实 rollout 的
滑动窗口以及独立固定前进测试做升级与回退。回退冻结原感知时保留 Adam 的动量。
往返组推进阈值默认 85% 成功、10% 跌倒、5 cm rear RMSE、10 cm 边缘误差，
并要求 student 保留至少 95% 的固定测试基线成功率。

原版 MoE Actor 和探索标准差保持冻结。Critic 从阶段 1 更新。教师与学生从同一观测序列推进
各自的 hidden。教师动作在取样时计算，感知优化时在仅前进样本计算一致性损失，
梯度经固定 Actor 传到感知及 GRU。方向变化、暂停和 rollout 边界延续 hidden，
只有 episode 结束时按环境清零。PPO 仍使用采样时的 latent、动作和 log probability。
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
Checkpoint 包含网络、教师、优化器、课程及滑动窗口、最佳成绩、学习率和冻结状态。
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
