# G1 三地形 SSR 训练架构与修复记录

日期：2026-11-14。项目：`/home/aimech/Project/unitree/staris-mj`。

任务：`Instinct-stairs-Teleop-PPO-G1-V0`，对应 play 别名也使用新架构。

本次已经实现并测试 SSR 风格的视觉循环策略、三价值头、未来落足监督、三判别器及四组独立优化器。测试证明采样、更新、重置和恢复链路能够运行，**尚未进行长时间收敛训练，不能据此声称已经解决上台阶停滞、单腿主导或零速抖动**。

## 1. 与论文的关系和实现范围

- [SSR，2605.30770v1.pdf](/home/aimech/下载/2605.30770v1.pdf)：主要依据第 3 节、公式 (1)–(4)、附录 A.4/A.5 的表 8/9，以及附录 B 的镜像定义。实现未来落足高斯分布、支撑缺失奖励、等变编码、潜空间镜像增强、分地形 AMP 和多价值 PPO。
- [START，2512.13153v1.pdf](/home/aimech/下载/2512.13153v1.pdf)：参考地形感知、落足几何监督和台阶边缘安全思想。本次没有把 START 的网络与 SSR 再叠加成另一条相互竞争的训练链路。
- 保留本项目 **MuJoCo/mjlab + Warp、G1 29 关节、平地/上台阶/下台阶**，没有移植论文的 AgiBot X2、21 动作或 Isaac Gym。
- SSR 的“想象”在这里是 **预测当前状态与动作导致的未来首次有效落足分布**。它不是 SuperMimic 世界模型中的多步动力学 rollout/BPTT。旧 SuperMimic 任务的注册与 runner 未被替换。
- 三个潜变量头各 16 维，合计 48 维。G1 actor 输入为 **96 + 48 + 3 = 147**，不能照搬论文 X2 的 123。

## 2. 网络及维度契约

```mermaid
flowchart LR
    D[640×360 标定深度] --> C[缩放和裁剪 36×36 / CNN → 128]
    P[8×96 本体历史] --> M[MLP → 128]
    C --> G[拼接 → GRU 256 → 融合 MLP]
    M --> G
    G --> F[足端几何 zf 16]
    G --> B[基座几何 zb 16]
    G --> Z[VAE zp 16]
    P --> E[速度估计器 → 3]
    F --> A[当前本体 96 + 潜变量 48 + 速度 3]
    B --> A
    Z --> A
    E --> A
    A --> MOE[3 专家 MoE → 29 动作]
    F --> HF[足端地图解码 2×10×5]
    B --> HB[基座地图解码 18×10]
    Z --> NEXT[下一帧本体解码 96]
```

| 模块 | 实际实现 |
|---|---|
| 单帧本体 | 角速度 3、重力投影 3、速度指令 3、相对默认关节角 29、关节速度 29、上一动作 29，共 96 |
| 历史 | 8 帧，按最旧到最新排列；角速度乘 0.25，关节速度乘 0.05 |
| 深度 CNN | 通道 32/64/128，核 8/4/3，步长 4/2/2，输出 128 |
| 本体 MLP | 隐层 512/256/128，输出 128 |
| 时间编码 | 两路特征拼接 256 → 单层 GRU 256 → MLP 512/256/128 → 48 |
| 潜变量 | 三个 16 维均值/几何头；VAE 另有 16 维 log-variance，采样用于训练下一帧解码，控制使用均值 |
| 速度估计器 | 768 → MLP 512/256/128 → 3 |
| MoE | 3 个专家，每个 147 → 1024/512/128 → 29；gate 隐层 128，softmax 混合 |
| Critic | 3 个独立 MLP，每个 399 → 512/256/128 → 1 |
| AMP | 每帧 79，连续 5 帧共 395；三个判别器分别对应平地、上台阶、下台阶 |
| 落足模型 | 特权状态 399 + 动作 29 → 256/128 → 左右脚各二维均值和一个各向同性标准差 |

MoE 专家由 gate 学习分工，不硬编码“专家 0 必须只处理平地”；三个判别器则按地形语义明确路由。专家数和判别器数均为 3。

Critic 的 399 维为：

```text
本体 96 + 真速度 3 + 双足速度 6 + 接触 2
+ 双手位置 6 + 双足位置 6 + Hb 180 + Hf 100 = 399
```

手、足位置及速度转换到机器人基座坐标系；地图以 yaw 对齐，使用相对根部/足底的高度，不把世界绝对海拔当作几何监督。

## 3. 深度图、地图与落足监督

### 深度图

采用 640×360 原始相机内参与像素射线，按论文式预处理先双线性缩放为 64×36，再取中央 36×36（列 14–49），保持纵横比例。

默认使用等价的稀疏射线实现：每个输出像素只需要四个原图像素，因此实际计算 5,184 条原图射线，再完成相同双线性归约。它保留这些射线上的机器人自遮挡，避免为每个环境分配完整的 230,400 条射线。CPU 测试已验证该归约与完整图像双线性缩放/裁剪的数值一致性。噪声在归约后施加，归一化范围为 0–2.5 m → 0–1。

`INSTINCT_SSR_FULL_DEPTH=1` 可切换为完整 640×360 渲染参考路径；该路径的 4096 环境显存与吞吐未验证。默认路径只提供网络所需的最终图像，不提供完整原图预览。

### 特权地形真值

- 地形高度来自静态地形几何，不包含机器人或临时遮挡物；视觉相机仍包含自遮挡。
- Hb：18×10 网格，根部 yaw 坐标系下 x 从 −0.5 到 1.2 m，y 从 −0.45 到 0.45 m。
- Hf：每只脚 10×5，按实际 G1 带鞋碰撞包络，长约 20.6 cm、宽约 7.2 cm，随足部 yaw 转动。足底中心相对踝部偏移为 `(0.039, 0, −0.058)` m。
- Hb 标签是 `ground_z - root_z`；Hf 是 `ground_z - sole_z`。地图轴顺序为 x、y，左右脚顺序为左、右。
- 高度缓存分辨率 2.5 cm，最近邻采样保留台阶断面；越界和射线未命中有独立 validity mask，不把缺失区域补成可靠平地。

### 首次有效未来接触

仅为当前摆动脚建立查询，记录查询时刻的状态、动作、根部位置和 yaw。足部连续两次被接触传感器确认、且脚下存在高度相符的地形支撑时，记录**首次接触位置**，转换到查询时刻的基座 yaw 坐标系。默认最多等待 50 个控制步。

终止时丢弃尚未完成的查询；不会拿重置后的脚位置监督上一回合。Replay 保存已经完成的有效样本，恢复训练时清空未完成的查询。

高斯 NLL 为 `||p*−μ||²/(2σ²) + 2logσ`，每脚一个各向同性 σ，限制在 0.01–0.5 m。落足奖励按 SSR 公式 (3)：

```text
rho_i = 接触脚的当前支撑缺失率，或摆动脚预测落区的期望支撑缺失率
r_f = exp(−(rho_left + rho_right)² / 0.0625)
```

摆动脚用 3×3 高斯求积近似期望，候选足底高度取局部地形最高点。课程等级至少 1 且累计得到至少 4096 个有效标签后，才启用摆动阶段的预测引导；此前仍计算真实支撑脚的几何项。这一标签阈值是本实现增加的启动保护。

## 4. 四组优化器与 PPO 数据流

| 优化器 | 唯一更新对象 | 损失 |
|---|---|---|
| PPO Adam | 3 个 MoE 专家、gate、动作方差、3 个 critic | 加权优势的一个 PPO surrogate + 三价值回归 − 熵奖励 |
| Prediction Adam | CNN、本体 MLP、GRU、融合/潜变量头、地图/动力学解码器、速度估计器 | `2 MSE(Hb) + MSE(Hf) + 5 MSE(next_prop) + 2 MSE(v) + KL` |
| Foothold Adam | 落足高斯模型 | 首次有效未来接触 NLL |
| Discriminator Adam | 3 个地形判别器 | Least-squares AMP + 梯度惩罚 20，weight decay 1e−4 |

四组初始学习率均为 5e−4，参数所有权互不重叠。PPO 使用自适应学习率；其他三组独立更新。优势顺序是任务、落足、风格，逐组归一化后按 **1.0 / 0.25 / 0.2** 加权。三组奖励采用与现有任务一致的 dt 缩放。

每次先完整采样 24 步，期间不更新任何模型；保存当时的 actor 输入、分布和 critic 状态。随后 PPO 只使用保存的潜变量，避免编码器先变化而破坏 old log-prob；预测损失使用完整短序列回传，在 done 边界清零 GRU，辅助更新不改变 actor/critic 参数。

MLP、CNN、GRU 和解码器使用明确的镜像等变约束。关节镜像按实际 G1 名称建立，roll/yaw 反号，左右肢体互换；每个 16 维潜变量头交换左右 8 通道。镜像后的 147 维 actor 输入、399 维 critic 状态和 29 维动作与原始样本一起进行 PPO，无需再次编码镜像深度图。

镜像样本的行为分布是原始采样分布的镜像推送，保留原 log-prob，并镜像其均值/标准差。由于 actor 本身并非强制等变，镜像样本属于对称性数据增强，不能声称都是原策略在镜像状态上重新采集的严格 on-policy 数据。自适应 KL 只由原始样本计算，另记录增强数据的 KL。

## 5. 已修复的训练问题

| 问题 | 当前处理和验证 |
|---|---|
| 自动重置使终止状态被新回合状态替换 | 在 reset 前捕获特权状态、几何和结束标志；GPU 测试检查 terminal proprio 保留执行动作 |
| 跌倒恰好发生在超时边界，被当成普通 timeout | 独立保存 terminated/truncated；只要真实失败就禁止 bootstrap；纯超时从真实 terminal state bootstrap |
| 部分环境重置污染其他环境历史 | 仅重置对应行；GPU 测试检查未重置环境历史正常移位，无重复帧 |
| GRU 和待确认落足查询跨回合泄漏 | 对 done 环境清零 hidden、取消 pending；测试包含真实部分重置 |
| AMP 参考片段内部换段，五帧窗口跨片段 | 同时检查机器人回合和参考传感器时钟；前四步及跨片段窗口不进入判别器训练/归一化 |
| 镜像策略初始不对称误触发 KL 降学习率 | 调度只用原始样本 KL；回归测试要求首次更新前 KL≈0 且学习率保持初值 |
| PPO 与预测网络相互串梯度 | 参数集合不重叠，rollout latent detach；测试要求辅助更新后 actor/critic 参数完全不变 |
| 旧腿部“对称惩罚”惩罚正常单脚摆动 | 从此 SSR 配置移除；支撑脚 air time 为零时，旧差值会直接惩罚摆动时间 |
| 多个地形代理奖励重复或冲突 | 移除旧 `foot_edge_penalty`、`foothold_support`、`feet_at_plane`，由独立落足价值流处理；同时移除旧 `climb_progress` 和其 reset 记录 |
| 地图越界/缺失产生假支撑、绝对海拔影响学习 | 地形独立采样、validity mask、相对高度；测试包含海拔平移和足底边缘悬空 |
| 只恢复 actor，遗漏其他优化器和课程 | checkpoint 保存四组 Adam、全部模型、归一化统计、课程等级/地形列、已完成落足 replay 与 RNG |
| 日志不足以判断停滞原因 | 保留环境奖励分项、终止统计，并新增三奖励流、三判别器、有效窗口比例、四辅助损失、落足标签数量和 PPO KL |

恢复训练会重新初始化物理回合，不恢复精确仿真轨迹，因此不宣称逐步位级复现。严格恢复要求相同 SSR 参数与环境数量；纯权重初始化可在 Python 中显式 `load_optimizer=False`。

## 6. 地形、课程与奖励适配边界

继续使用已有的三地形与 AMP 选择表：平地 30%、上台阶 35%、下台阶 35%。环境按比例分配到对应列，参考动作仍按地形绑定。保留各列内原有的行进进度课程；本任务移除旧的分阶段平地配额 warm-up，采用 SSR 单阶段混合训练。

任务奖励保留项目中 G1 的 **29 项**控制、姿态、速度跟踪和接触奖励，例如线速度跟踪 12、角速度跟踪 4、存活 20、停滞 −7、零速漂移 −6。它们不是照搬论文 X2 的逐项归一化奖励表。论文权重在这里对应三优势流及辅助损失，不代表每一个 G1 物理惩罚系数已经获得实验最优值。

仍需通过长训练判断：存活收益与停滞代价是否平衡、双脚交替是否形成、平地/上楼/下楼是否互相牵制、未见台阶是否通过。脚底支撑目前使用 yaw 对齐平面包络，未精确积分倾斜鞋底的全部曲面接触；高斯期望是有限采样近似。三个 MoE 专家也可能出现 gate 偏置，需要观察而不能预先保证分工。

## 7. 启动、恢复和推理

本机可用解释器在相邻 InstinctMJ 的虚拟环境中，必须明确指定当前项目源码，避免误载入另一个 checkout：

```bash
cd /home/aimech/Project/unitree/staris-mj
MUJOCO_GL=egl PYTHONPATH="$PWD/src" ../InstinctMJ/.venv/bin/python \
  -m instinct_mj.scripts.instinct_rl.train Instinct-stairs-Teleop-PPO-G1-V0 \
  --device cuda:0 --num-envs 4096 --agent.run-name ssr_g1
```

默认 4096 环境尚未进行完整显存/吞吐验证，可按可用显存下调 `--num-envs`。新训练日志目录为 `logs/instinct_rl/g1_stairs_ssr/`。

新 SSR checkpoint 恢复示例（替换路径）：

```bash
MUJOCO_GL=egl PYTHONPATH="$PWD/src" ../InstinctMJ/.venv/bin/python \
  -m instinct_mj.scripts.instinct_rl.train Instinct-stairs-Teleop-PPO-G1-V0 \
  --device cuda:0 --num-envs 4096 --agent.resume True \
  --agent.load-run /绝对路径/SSR训练目录 --agent.load-checkpoint model_1000.pt
```

旧 TR-Net/PPO 或 SuperMimic checkpoint 不能直接恢复到此架构；加载时会明确报错，需开始新实验。

PyTorch play 与导出：

```bash
PYTHONPATH="$PWD/src" ../InstinctMJ/.venv/bin/python \
  -m instinct_mj.scripts.instinct_rl.play Instinct-stairs-Teleop-PPO-G1-V0 \
  --checkpoint-file /绝对路径/SSR训练目录/model_1000.pt \
  --device cuda:0 --num-envs 1 --viewer native --gamepad True \
  --export-onnx True
```

导出 `ssr_policy.onnx` 和 `ssr_contract.json`。输入为 `proprio_history[B,8,96]`、`depth[B,1,36,36]`、`hidden_in[B,256]`；输出动作 29、下一 hidden、Hb、Hf、估计速度。每步反馈 `hidden_out`，每次 reset 清零对应 hidden 行。

现有 play 的 `--use-onnx` 入口仅识别旧 SuperMimic 导出格式，**本次未修改这个旧入口**。新 ONNX 已通过 ONNX Runtime 的动态 batch 和多步 hidden 反馈数值对照；实际接入 teleop ONNX 时应按上述新接口实现，不能把它塞进旧的 depth/proprio 模型组合中。

## 8. 验证证据与文件索引

已执行：

1. **12 项 CPU 回归测试通过**：G1 镜像、编码器/GRU/三解码器等变性、相机归约、地图和边缘、首次接触与 reset、GAE、AMP 窗口边界、判别器路由、参数隔离、四优化器更新与恢复、任务注册、ONNX 多步数值对照。
2. **RTX 4090 真实仿真通过**：4 环境，两次各 8 步 rollout/update，另加 1 步强制边界检查；包括纯超时和跌倒+超时、部分 reset、实际首次接触标签、保存/恢复、PyTorch 推理及恢复后 `learn()`。
3. 实际维度：raw policy 2064、actor 147、critic 399、action 29、三奖励/价值流、AMP 395；四优化器均建立且恢复了 Adam 状态。
4. 安装到目标项目后再次通过 12 项回归、Ruff 和训练 CLI 参数解析；正式 play 入口以 1 个环境运行 2 步、加载新 checkpoint 并完成 ONNX 导出，正常退出。

这些检查不是上下楼成功率测试；没有启动长期训练，也没有更改或停止正在运行的其他训练。

复现测试：

```bash
cd /home/aimech/Project/unitree/staris-mj
MUJOCO_GL=egl PYTHONPATH="$PWD/src" ../InstinctMJ/.venv/bin/python \
  -m unittest discover -s validation/stairs_ssr -p test_ssr.py -v
MUJOCO_GL=egl PYTHONPATH="$PWD/src" ../InstinctMJ/.venv/bin/python \
  validation/stairs_ssr/smoke_sim.py --device cuda:0 --output /tmp/g1_stairs_ssr_smoke
```

| 文件 | 用途 |
|---|---|
| `src/instinct_mj/tasks/stairs/config/g1/ssr_cfg.py` | 当前任务环境、相机、观测、奖励覆盖 |
| `src/instinct_mj/tasks/stairs/config/g1/__init__.py` | 将 PPO 任务接入 SSR runner/env |
| `src/instinct_mj/rl/stairs_ssr/config.py` | 超参数与维度契约 |
| `networks.py`、`symmetry.py` | 编码器、解码器、MoE、critics、判别器及等变层 |
| `algorithm.py`、`runner.py` | 四优化器、PPO、采样、保存恢复、导出 |
| `terrain.py`、`foothold.py`、`mdp.py`、`env.py`、`camera.py` | 地形几何、接触监督、观测、终止捕获、相机 |
| `validation/stairs_ssr/` | 单元回归与有限时长真实仿真检查 |

本地 Git 提交仅包含本次新建的 SSR 源码、测试和本文档。原有 `tasks/stairs/` 等文件在任务开始时尚未跟踪，其中注册入口的本次修改保留在工作区，未把整份已有未提交代码代为纳入提交。
