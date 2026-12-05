# G1 Parkour：SuperMimic、AMP 与部署解析

> 解析对象：`Instinct-Parkour-Target-Amp-SuperMimic-G1-Play-v0` 及其训练任务。
>
> 核对日期：2026-10-27。依据当前工作区源码、已安装的 `instinct_rl`/相邻 editable `mjlab`、训练目录中的配置。本文解释的是本仓库实现，不将实现细节等同于原始论文。
>
> 本文新增说明文档，不修改算法、奖励或部署程序。命令参数已对照当前 CLI 核验；本文编写期间未执行新的训练、ONNX 导出或实机部署。

## 1. 先区分训练任务与 Play 任务

| 任务 ID | 用途 | 训练方法 |
|---|---|---|
| `Instinct-Parkour-Target-Amp-G1-v0` | PPO 训练基线 | WASABI/AMP + PPO |
| `Instinct-Parkour-Target-Amp-G1-Play-v0` | PPO 策略播放 | 推理 |
| `Instinct-Parkour-Target-Amp-SuperMimic-G1-v0` | 本文对应的正式训练任务 | 世界模型 + BPTT + AMP |
| `Instinct-Parkour-Target-Amp-SuperMimic-G1-Play-v0` | 本文对应的播放任务 | 加载训练好的策略推理 |

注册入口：[config/g1/__init__.py](../src/instinct_mj/tasks/parkour/config/g1/__init__.py)。

名称中的含义：

- **Parkour**：地形包含粗糙地面、沟壑、上下楼梯、箱体和坡面。
- **Target**：环境产生目标点，将目标位置转换为身体坐标系下的速度命令。
- **Amp**：参考动作通过判别器产生风格奖励。代码复用 WASABI 风格的判别器训练实现。
- **SuperMimic**：策略主要通过可微世界模型中的想象轨迹优化。
- **G1**：29 自由度 G1；注册任务默认使用带鞋模型。
- **Play**：使用播放配置，不代表一个新的算法或另一套 actor。

应使用不带 `Play` 的 ID 进行正式训练。Play 注册项也包含 runner，但通过训练入口启动它会在放宽后的播放环境上训练。

`run_play()` 会调用 `load_env_cfg(task_id, play=True)`，所以即便向播放入口传入不带 `Play` 的 ID，也不是严格的训练配置评估。

### 1.1 Play 与训练配置的差异

| 设置 | 训练 | Play |
|---|---|---|
| 环境数 | 由训练配置/CLI 指定；分析过的运行是 1024 | 默认 10，可覆盖 |
| 回合时长 | 20 s，1000 控制步 | 10 s，500 控制步 |
| 地形行数 | 10 | 4 |
| 配置中的地形列数 | 20 | 10 |
| 围墙概率 | 每侧 0.3 | 0 |
| 根部高度终止 | 开启 | 关闭 |
| 摩擦随机化事件 | 开启 | 关闭 |
| 关节重置扰动 | 位置 ±0.15 rad | 位置/速度扰动为 0 |

注意：当前 mjlab 课程模式按“每种地形一列”生成，因此实际列数为 10；不能把配置中的 20 当成已生成的列数。Play 也没有关闭所有观测噪声、所有延迟或所有终止条件。

## 2. 三个组件怎样合作

```mermaid
flowchart LR
    O[真实仿真观测] --> E[深度编码器与 MoE actor]
    E --> A[29 维动作]
    A --> SIM[MuJoCo / mujoco-warp]
    SIM --> O
    SIM --> BUF[真实 transition 缓冲区]
    BUF --> WM[拟合世界模型]
    BUF --> NEG[策略动作窗口]
    REF[参考动作数据] --> POS[参考动作窗口]
    NEG --> D[AMP 判别器]
    POS --> D
    WM --> IM[32 步想象 rollout]
    E --> IM
    IM --> R[任务奖励与软终止]
    D --> SR[风格奖励]
    SR --> J[累计回报与 critic bootstrap]
    R --> J
    J --> BPTT[沿想象轨迹反向传播]
    BPTT --> E
```

图中的策略回报更新主要作用于 actor；深度编码器另由图像重建损失训练。不能把整条箭头理解成策略损失端到端训练深度编码器。

| 组件 | 学习目标 | 是否需要带到部署端 |
|---|---|---|
| 深度编码器 | 把深度历史压缩为视觉 latent | **需要** |
| MoE actor | 由本体历史与视觉 latent 生成动作 | **需要** |
| 世界模型 | 预测下一机器人状态、接触和视觉 latent | 不需要 |
| AMP 判别器 | 区分策略窗口和参考动作窗口 | 不需要 |
| 独立 critic / failure head | 想象回报估计 / 失败预测 | 不需要 |
| 深度 decoder | 重建图像，训练深度编码器 | 不需要 |
| 参考动作文件 | 训练 AMP 正样本 | 纯策略部署不需要 |

因此，**训练时是世界模型 + AMP，运行时仍是一次编码器推理加一次 actor 推理**；部署端不需要在线规划 32 步，也不需要在线计算 AMP 奖励。

## 3. SuperMimic 的实际训练循环

实现：[parkour/runner.py](../src/instinct_mj/rl/supermimic/parkour/runner.py)。核心类是 `ParkourSuperMimicRunner`。

### 3.1 每次迭代做什么

```text
初始化策略、真实环境、replay buffer、世界模型、critic、判别器
先采集 warmup_steps = 64 个真实向量步

每个 iteration：
    平均采集 2.5 个真实向量步
    进行 10 次世界模型更新
    进行 2 次 AMP 判别器更新
    前 500 次 iteration 不更新 actor
    之后：
        从 replay buffer 取 1024 个起点
        用当前 actor 和冻结参数的世界模型展开 32 步
        计算任务奖励、AMP 奖励、软终止、critic bootstrap
        对累计回报反传，更新 actor
        用想象轨迹的 λ-return 目标拟合独立 critic
    定期记录指标并保存两个 checkpoint 文件
```

世界模型、critic、failure head、判别器在 actor 更新时冻结参数，但仍允许对其输入求导。否则策略无法通过状态变化获得奖励梯度。

### 3.2 真实数据采集

- 使用确定性 `act_inference()`，加标准差 0.1 的动作噪声。
- 收集和想象路径都将动作限制在 `[-20, 20]`。
- `auto_reset=False`，先读取终止前状态，再显式重置结束环境，避免把重置状态当成动力学目标。
- 缓冲区保存状态、动作、前一动作、接触、目标参数、执行器延迟、脚部计时、深度历史和终止标志。
- `buffer_steps=800` 是 800 个**向量步**，不是总共 800 条 transition；1024 环境时约容纳 819,200 条。
- 深度历史在 parkour replay 中压缩为 uint8；模型使用时恢复到 `[0,1]` 浮点值。

### 3.3 世界模型的状态与预测

机器人状态为：

\[
S=(p,R,v,\omega,q,\dot q),\qquad z=E(I_{\mathrm{history}}).
\]

物理根部是 MJCF 自由关节所在的 **`torso_link`**。部分 parkour 文件注释称它为 pelvis，应以 `ParkourSimReader` 的自由关节读取方式与实际 MJCF 为准。

| 内容 | 当前形式 |
|---|---|
| 存储状态 | 位置 3 + 四元数 4 + 线速度 3 + 角速度 3 + 关节位置 29 + 关节速度 29 = 71 |
| 动力学状态增量 | 旋转用 3 维增量，共 70 维 |
| 姿态/位置不变特征 | 70 维 |
| episode context | 29 个关节的执行器 lag + 1 个摩擦统计量 |
| 附加历史上下文 | 前一动作 29 维 |
| 地形输入 | 高度图计算的局部 height scan |
| 视觉状态 | 128 维 latent |
| 网络 | MLP，3 层 2048，LayerNorm + SiLU |
| 输出 | 状态增量、接触 logits、latent 增量 |

世界模型拟合 8 步真实窗口，包括状态误差、接触 BCE 和 latent 误差；同时通过深度重建训练编码器。parkour 的重建目标是缓冲的处理后深度栈，不要套用 shadowing 文档中独立 clean-depth 目标的描述。

当前控制步长为 0.02 s：8 步训练窗口约 0.16 s，32 步想象跨度约 0.64 s。短窗口训练误差小，不代表长展开中的落脚与接触准确。

### 3.4 Actor 与 critic 的优化

概念上 actor 最大化：

\[
J=\sum_{t=0}^{H-1}\gamma^t c_t(r_t^{task}+r_t^{style})
 +\gamma^H c_H V(x_H),
\]

其中 `H=32`、`gamma=0.99`，`c_t` 是由软终止累计得到的存活权重；failure head 启用后会进一步影响终止概率。

- 这不是 PPO，没有 PPO 的概率比裁剪目标。
- actor 通过 BPTT 更新；梯度范数和数值均受裁剪，非有限梯度时跳过参数更新。
- critic 使用单独的网络，由想象轨迹的 λ-return 目标训练，`lam=0.95`。
- 策略类虽然叫 `EncoderMoEActorCritic`，该训练路径用于 bootstrap 的是 runner 独立创建的 `Critic`。
- encoder 的重建更新会改变 latent，世界模型需要持续跟踪这种表示变化。

### 3.5 为什么 iteration 很快

`utd=0.4` 对应每轮平均 `1/0.4=2.5` 个真实向量步。PPO 基线的 `num_steps_per_env=24`。

在环境数相同的条件下，10 万次本任务迭代的真实采样量约等于 1.04 万次 PPO 迭代。加上想象过程不执行真实物理或深度渲染，以及 bf16、TF32、torch.compile，iteration/s 明显不同是合理的。不能把 iteration 数直接当成相同数据量或相同计算量。

## 4. AMP / WASABI 在这里做什么

实现：[style.py](../src/instinct_mj/rl/supermimic/style.py)、[parkour/config.py](../src/instinct_mj/rl/supermimic/parkour/config.py)。

### 4.1 判别器的输入

每帧 67 维：

| 特征 | 维度 |
|---|---:|
| projected gravity | 3 |
| 相对默认姿态的关节位置 | 29 |
| 相对默认速度的关节速度，乘 0.05 | 29 |
| 身体坐标系基座线速度 | 3 |
| 身体坐标系基座角速度 | 3 |

使用 10 帧历史，展平后 670 维。与 actor 不同，AMP 观察基座线速度；**actor 的本体输入没有这 3 维**。

同样采用“按特征块拼接各块历史”的布局，而不是随意把 10 个完整单帧向量直接展平。参考与策略两侧必须采用同一顺序、尺度和根部坐标定义。

### 4.2 正负样本与奖励

- 正样本：环境的 `amp_reference` 参考动作窗口。
- 负样本：从真实 replay 中重建的策略动作窗口，默认从最近 48 个向量步采样。
- 判别器默认 MLP `[1024,512]`，ReLU；每轮 2 个 batch，每 batch 2048。
- MSE 标签是参考 `+1`、策略 `−1`。
- 判别器训练使用真实数据；actor 使用判别器对**想象状态窗口**的奖励梯度。

默认风格奖励：

\[
r_{style}=0.25\max(0,1-0.25(D(x)-1)^2).
\]

这里外层 0.25 是可配置的 `style_reward_coef`。它直接按步加入任务奖励；任务奖励已经乘了 dt。因此比较奖励比例时，应看实际逐步贡献。

当前 `style_logit_weight_decay_coef=0.04` 只控制是否启用该正则，loss 实际乘的是硬编码 1.0。源码注释称这是沿用 WASABI 行为；不能把该参数当作已经严格生效的 0.04 系数。

### 4.3 参考动作配置与上下楼数据

当前 `AmassMotionCfg` 的数据根目录是 `/home/aimech/Datasets`，筛选列表是 `parkour_motion_without_run.yaml`。核对时该列表只选中 `parkour_motion_without_run_retargetted.npz`，文件含 18,982 帧，50 Hz，约 6.3 分钟；文件名不能证明楼梯动作覆盖充足。

该重定向格式包含 `framerate`、`joint_names`、`joint_pos`、`base_pos_w`、`base_quat_w`，速度由加载器估计。增加数据时要按名称对齐关节、保留连续时间轨迹，并将不连续片段分开，避免历史窗口跨拼接边界。

任务能力来自任务目标和动作先验共同作用。若目标是稳定上下楼，优先覆盖上楼、下楼、接近/离开台阶等过渡；不要把增大 AMP 系数当成缺少示范动作的替代方案。当前判别器也没有直接输入台阶高度或脚底支撑关系。

## 5. 部署所需的策略输入输出

### 5.1 网络结构

```mermaid
flowchart LR
    HIST[本体历史 768] --> CAT[拼接 896]
    DEPTH[深度历史 8 x 18 x 32] --> ENC[Conv2d 编码器]
    ENC --> Z[latent 128]
    Z --> CAT
    CAT --> ACT[4 专家 MoE actor]
    ACT --> OUT[动作 29]
    OUT --> MAP[默认姿态 + 逐关节 scale x 动作]
    MAP --> PD[关节位置控制]
```

配置是 `EncoderMoEActorCritic`，4 个专家，actor hidden dims `[256,128,64]`，ELU。深度编码器输出 128，配置为 4 个卷积通道、3×3 kernel、stride 1、padding 1、maxpool，以及 `[256,256]` hidden dims。

### 5.2 本体观测：768 维

每个特征保存 8 帧，顺序**从旧到新**。噪声在缩放前加入；部署端应重现坐标、量纲与尺度，不需要主动给真实传感器额外添加训练噪声。

| 特征块 | 单帧维度 | 历史长度 | 展平维度 | 处理 |
|---|---:|---:|---:|---|
| `base_ang_vel` | 3 | 8 | 24 | 身体坐标角速度 × 0.25 |
| `projected_gravity` | 3 | 8 | 24 | 世界向下单位向量旋转到身体坐标 |
| `velocity_commands` | 3 | 8 | 24 | `[vx, vy, yaw_rate]` |
| `joint_pos` | 29 | 8 | 232 | `q - q_default` |
| `joint_vel` | 29 | 8 | 232 | `(qd - qd_default) × 0.05` |
| `actions` | 29 | 8 | 232 | 前一控制步的归一化动作 |
| 合计 | 96 | 8 | **768** | |

展平布局为：

```text
[8帧角速度, 8帧重力, 8帧命令, 8帧关节位置, 8帧关节速度, 8帧动作]
```

不要替换为 `[第1帧全部96维, 第2帧全部96维, ...]`。历史初始化也应与环境一致：用初始有效观测补齐，不能默认全部填零后立即运行。

当前默认没有 policy observation normalizer。若未来启用，部署和 ONNX 包装必须同步应用；当前 parkour ONNX 加载器没有读取和应用 `policy_normalizer.npz` 的逻辑。

根部以 `torso_link` 为准。实机 IMU 安装坐标、pelvis 坐标与该根部可能不同，需要先变换再组观测。四元数约定和重力方向也要与环境一致。

### 5.3 深度输入：8×18×32

源码：[相机配置](../src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py)、[历史取帧](../src/instinct_mj/envs/mdp/observations/exteroception.py)。

当前处理顺序：

1. 原始深度为 36×64，类型是 `distance_to_image_plane`，不是 RGB 或任意欧氏射线距离。
2. 裁剪 `(top=18, bottom=0, left=16, right=16)`，得到 18×32。
3. Gaussian blur：kernel 3、sigma 1。
4. 按 `[0,2.5] m` 深度范围处理并归一化到 `[0,1]`。
5. 从深度历史中抽 8 帧，帧间隔为 **5 个传感器历史槽位**。

相对最新槽位的抽帧偏移，从旧到新为：

```text
35, 30, 25, 20, 15, 10, 5, 0
```

再叠加实现中的 `(0,1)` 槽位延迟采样。若每个 20 ms 控制步更新一次深度历史，则最旧帧约在 0.7 s 前；应按实际传感器更新时刻验证，不能仅因为“8 帧”就连续取最近 8 帧。

相机 nominal pose 相对于 torso：位置约 `(0.04880,0.01,0.43780)`，旋转配置 `(0.913537,0.004363,0.406737,0)`，`convention="world"`、`ray_alignment="yaw"`。真实相机需要核对内外参、安装角度、视场和这些 API 的坐标语义，不能只对齐图像分辨率。

完整原始 policy observation 为 `768+8×18×32=5376` 维。编码后送给 actor 的是 `768+128=896` 维。

### 5.4 输出：29 维关节位置偏移动作

网络输出不是电机力矩，也不是绝对关节角度：

\[
q_{target}=q_{default}+s\odot a.
\]

当前 action term 使用默认关节姿态作为 offset。主要默认角度：hip pitch −0.312、knee 0.669、ankle pitch −0.363、elbow 0.6、左右 shoulder pitch 0.2、左 shoulder roll 0.2、右 shoulder roll −0.2 rad；未指定关节需以运行时完整数组为准。

`scale` 由 `0.25 × effort_limit / stiffness` 生成，而非统一 0.25：

| 关节类别 | 当前 scale 约值 |
|---|---:|
| hip pitch/yaw、waist yaw | 0.54755 |
| hip roll、knee | 0.35066 |
| ankle、waist pitch/roll、shoulder、elbow、wrist roll | 0.43858 |
| wrist pitch/yaw | 0.07450 |

控制频率为 50 Hz；MuJoCo timestep 0.005 s，decimation 4。部署需要保存与训练一致的 Kp/Kd、动作映射、offset、scale 和控制周期，不要把普通 G1 控制配置直接当成本任务的配置。

训练收集/想象有 `[-20,20]` 动作裁剪，但 `get_inference_policy()` 和当前 ONNX loader 没有显式复现该裁剪，action term 配置也是 `clip=None`。导出并不会自动补上这一步；运行端应明确约定并做一致性验证。

### 5.5 关节顺序是部署接口的一部分

从当前 torso-base MJCF 核验的顺序如下，所有关节观测、动作、默认姿态、scale 和控制增益均须采用相同顺序：

```text
 0 waist_pitch_joint          1 waist_roll_joint           2 waist_yaw_joint
 3 left_hip_pitch_joint       4 left_hip_roll_joint        5 left_hip_yaw_joint
 6 left_knee_joint            7 left_ankle_pitch_joint     8 left_ankle_roll_joint
 9 right_hip_pitch_joint     10 right_hip_roll_joint      11 right_hip_yaw_joint
12 right_knee_joint         13 right_ankle_pitch_joint   14 right_ankle_roll_joint
15 left_shoulder_pitch_joint
16 left_shoulder_roll_joint
17 left_shoulder_yaw_joint
18 left_elbow_joint
19 left_wrist_roll_joint
20 left_wrist_pitch_joint
21 left_wrist_yaw_joint
22 right_shoulder_pitch_joint
23 right_shoulder_roll_joint
24 right_shoulder_yaw_joint
25 right_elbow_joint
26 right_wrist_roll_joint
27 right_wrist_pitch_joint
28 right_wrist_yaw_joint
```

硬件电机顺序应按名称建立双向映射：读取状态时转换到策略顺序，发送目标时转换回硬件顺序。不能只改一张 action map 而保留旧顺序的观测或增益。关联说明见 [Parkour README](../src/instinct_mj/tasks/parkour/README.md)。

## 6. 模型文件分别是什么

| 文件 | 内容和用途 |
|---|---|
| `model_<it>.pt` | 策略参数、策略 optimizer、normalizer（若有）、iteration；Play 加载此文件 |
| `supermimic_state_<it>.pt` | 世界模型、decoder、独立 critic、判别器、failure head、相关 optimizer/统计量；恢复训练使用 |
| `params/agent.yaml` | 当次算法和策略配置 |
| `params/env.yaml` | 当次环境、观测、动作与奖励配置 |
| `git/*.diff` | 训练入口记录的源码差异；不保证覆盖全部 editable 依赖和未跟踪文件 |
| `0-depth_encoder.onnx` | 部署深度编码器 |
| `actor.onnx` | 部署 MoE actor |
| `metadata.json` | 当前导出入口记录 task ID、obs_format、动作/奖励数量 |

恢复训练需要同 iteration 的两个 `.pt` 文件；仅播放不加载 sidecar。Replay buffer 不保存在 sidecar 中，恢复后会重新采集数据。

`metadata.json` **不包含全部部署参数**，例如完整关节名字、Kp/Kd、动作 offset/scale、相机预处理和历史采样规则，需要另行保存。当前 Play 使用当前代码构造配置，不会自动把训练目录中的全部 YAML 重新恢复为运行时配置。

项目里的 `g1_perceptive_shadowing_supermimic_*` 模型属于另一任务，不能因为都有 SuperMimic 就拿来给本 parkour 策略加载。

## 7. 从训练到 ONNX 的操作步骤

以下命令在本机项目路径下使用；换机器时修改 `INSTINCT_REPO` 和数据路径。布尔 CLI 参数需要显式写 `True`/`False`。

### 7.1 设置路径

```bash
export INSTINCT_REPO=/home/aimech/Project/unitree/InstinctMJ
export PARKOUR_RUN="$INSTINCT_REPO/logs/instinct_rl/g1_parkour_supermimic/2026-10-27_02-05-58_supermimic"
export PARKOUR_CKPT="$PARKOUR_RUN/model_100000.pt"
export PARKOUR_ONNX="$PARKOUR_RUN/exported_100000"
cd "$INSTINCT_REPO"
```

### 7.2 启动正式训练

优先使用专用 launcher，避免通用训练 CLI 解析复杂地形配置时的类型问题：

```bash
.venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --task Instinct-Parkour-Target-Amp-SuperMimic-G1-v0 \
  --num-envs 1024 \
  --device cuda:0 \
  --agent.max-iterations 100000
```

当前代码默认最大迭代是 320,000，上面的命令显式覆盖为 100,000。`--agent.*` 只覆盖算法字段；该 launcher 不接受任意 `--env.*` 参数。

恢复训练示例：

```bash
.venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --num-envs 1024 \
  --device cuda:0 \
  --agent.load-run "$PARKOUR_RUN" \
  --agent.load-checkpoint model_100000.pt \
  --agent.max-iterations 120000
```

`max-iterations` 是总目标迭代数，不是“额外迭代数”。更改网络维度或 AMP 输入后，旧 optimizer/判别器状态可能不兼容，需要明确设计迁移方式。

### 7.2.1 通过率评估闭环（每 5k 迭代自动评估并保存最佳）

训练时另开一个进程，用固定种子评估集（10 类地形 × 等级 {2,5,8} × 每格环境数）做分地形分等级评估；每保存一个新 `model_<it>.pt` 就自动评估并追加结果：

```bash
.venv/bin/python -m instinct_mj.scripts.supermimic.evaluate_parkour_terrain \
  --run-dir "$PARKOUR_RUN" \
  --every 1 \
  --watch \
  --watch-poll-s 60 \
  --envs-per-cell 4 \
  --save-best True
```

- 每个 (terrain, level) 格输出：`reached_any`（到达过 ≥1 个目标点，即障碍通过）、`complete`（到达且未提前终止的“全程通过率”，`--save-best` 以此为依据）、`failed`（提前终止比例）、`stalled_when_commanded`（命令期停滞比例）、`net_target_progress`（净目标进展）、`return_per_s` 与各终止项计数；写入 `<run>/eval_parkour/eval_<it>.json` 并追加 `results.csv`。
- 使用训练环境配置（`play=False`，保留物理随机化、推挤与训练终止），关闭课程，把环境固定到指定的 (地形, 等级) 网格，并从修复后的列映射重算命令速度范围；actor 确定性推理、不加训练动作噪声，每个环境只统计首回合。
- `--save-best` 把平均 `complete` 率最高的 checkpoint 复制为 `model_best_parkour.pt`（连同 supermimic sidecar），恢复训练时用 `--agent.load-checkpoint model_best_parkour.pt`。

单点评估示例：

```bash
.venv/bin/python -m instinct_mj.scripts.supermimic.evaluate_parkour_terrain \
  --checkpoint "$PARKOUR_CKPT" --envs-per-cell 4
```

### 7.3 PyTorch 策略播放

```bash
.venv/bin/python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-SuperMimic-G1-Play-v0 \
  --checkpoint-file "$PARKOUR_CKPT" \
  --viewer viser \
  --num-envs 10 \
  --device cuda:0
```

`--viewer` 的语义（见 `src/instinct_mj/scripts/instinct_rl/play.py` 的 `_resolve_viewer_backend`）：

- `native`：本机 MuJoCo 桌面窗口（`mjlab.viewer.NativeMujocoViewer`，内部走 `mujoco.viewer.launch_passive`，运行前会把 `MUJOCO_GL` 设为 `glfw`）。需要有可用的 `DISPLAY`/`WAYLAND_DISPLAY`，窗口标题类似 `MuJoCo : mjlab scene`。
- `viser`：浏览器里的 Web 视角（`mjlab.viewer.ViserPlayViewer` → `viser.ViserServer`），服务默认监听 `8080`，也就是 `http://<host>:8080`，**不会**弹出 MuJoCo 窗口。
- `auto`（默认）：有 `DISPLAY`/`WAYLAND_DISPLAY` 时用 `native`，否则退回 `viser`。

所以本机有桌面、想看 MuJoCo 原生窗口时，显式写 `--viewer native`（或者干脆不写 `--viewer`）。另外 parkour 首次启动要先建地形和边缘缓存，窗口弹出前可能等 1–2 分钟；`--fast-terrain` 可跳过只给惩罚项用的虚拟障碍，`--terrain-seed <n>` 固定地形以便缓存命中。

也可以使用封装脚本：

```bash
.venv/bin/python webplay_parkour_supermimic.py "$PARKOUR_CKPT"
```

明确指定 checkpoint，避免默认“最新运行”的选择与预期不同。`--viewer none --max-steps 1000` 可做无窗口 rollout，但仍是 Play 配置，并不自动生成严格的分地形评估报告。

### 7.3.1 手柄遥操作 + 机器人视角追踪（Teleop Play）

上面的 Play 任务用 `PoseVelocityCommand` 采样地形上的目标点，再按“位姿误差 → 速度”的方式生成 `base_velocity`：手柄写进去的速度会在下一次 `command_manager.compute()` 被重新算掉，机器人仍然只顾着走向采样点。想在 parkour 策略上手动驾驶，用专门的手柄任务：

```bash
.venv/bin/python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file "$PARKOUR_CKPT" \
  --num-envs 1 \
  --use-onnx True \
  --gamepad True \
  --viewer native
```

- 指令项换成 `TeleopVelocityCommand`（`src/instinct_mj/tasks/parkour/mdp/commands/teleop_velocity_command.py`）：手柄通过 `set_teleop_command` 直接发布 `(vx, vy, yaw_rate)`，并在每次 `compute()` 之后重新写回，因此不会被导航指令覆盖；没有手柄输入时指令为 0（原地站立）。
- 默认指令范围：`vx ∈ [0, 1.0]` m/s（训练用 `only_positive_lin_vel_x`，不支持后退）、`yaw ∈ [-1.0, 1.0]` rad/s、`vy = 0`（训练中横向速度恒为 0）。想试横向平移，把 `config/g1/g1_parkour_teleop_play_cfg.py` 里的 `TeleopVelocityCommandCfg.Ranges(lin_vel_y=(-0.4, 0.4), ...)` 放宽，并注意这是分布外输入。
- 训练只采过 `0.45–1.0` m/s 的前进速度，摇杆推到很浅的位置（例如 0.1 m/s）属于分布外、容易晃倒，所以 `min_lin_x=0.45` 会把任何非零前进量抬到至少 0.45 m/s；想要线性映射就设成 0.0。
- 指令带速率限制（`max_lin_accel=3.0` m/s²、`max_ang_accel=6.0` rad/s²）与死区（`stand_deadband=0.05`），更接近训练时的平滑目标跟踪指令；设为 `None` 可改成跟手。
- 视角：`OriginType.ASSET_ROOT` 追踪 `robot`（距离 4 m、仰角 -15°、方位角 180°，即站在朝 +x 的机器人背后）。想要“胸腔视角”可给 `instinct_g1_parkour_teleop_play_cfg(camera_body="torso_link")`，走 `ASSET_BODY`。
- 该任务默认 `episode_length_s = 1e6`（不超时），用手柄 X 键重置机器人；只有 `env_idx=0` 受手柄控制，`--num-envs > 1` 时其余机器人原地站立。
- **单环境抖动（`--num-envs 1`）已修复（根因：BVH 单 group 的二次 raycast）**。现象：`--num-envs 1` 时机器人动作明显高频抖动，`--num-envs ≥ 2` 平滑。根因：深度相机在 `min_distance=0.1` 拒绝近距离命中后，把被拒射线重新 raycast（`grouped_ray_caster.py` 的 hop 逻辑），该二次 raycast 走 `mujoco-warp` 的 BVH 加速 `rays()`；当 `num_envs=1` 时 BVH 只有一个 group，`wp.bvh_get_group_root` 返回的根使二次 raycast 的遍历行为与 N≥2（多 group BVH）不同，导致深度图不同（N=1 多出大量近场命中，miss 数 798 vs 890）→ 策略输入分布外 → 动作抖动。修复：`_raycast_active_rays` 在 `num_envs==1` 时把 BVH 查询根改为 0（从 BVH 根遍历），行为与 N≥2 完全一致（实测 N=1 与 N=128 深度差 = 0.0）。修复后 1 env 恒定 `vx=0.8` 900 步，seed 0 与 seed 7 均 **0 摔 / 0 重置**，每步动作最大变化统计与 128 env 一致（≈0.44 vs 0.45）。
- 忘了加 `--gamepad True` 会打印一条 warning：此时策略只会看到全零指令，看起来像“机器人不动”。
- `--no-obs-noise True` 会关掉 `policy` 观测组的 `enable_corruption`（训练时开着的本体/深度噪声），画面更平滑（实测不改变跌倒频率，只改善观感）。
- **稳定性已定位并修复（根因：play 地形删掉了训练用的边界墙）**。之前的实测（同 seed、300 步 = 6 s：1 env 终止 1–2 次；128 env 共 29 次终止、28/128 台机器人至少摔一次）曾归因于“checkpoint 在 play 地形上不持久稳定”，实际原因是 play 配置把训练配置里每格 30% 概率、5 m 高的边界墙全部删掉了（`ROUGH_TERRAINS_CFG_PLAY`）。策略唯一的视觉观测是 8 帧深度栈（量程 2.5 m），无墙时深度分布外；且 `terrain_out_of_bounds` 只约束整张地图边界，无墙时机器人会走出自己所在难度格子、进入楼梯/沟壑/坡面格子而摔倒。现在 play 地形保留训练墙后（`parkour_env_cfg.py` 里 `ROUGH_TERRAINS_CFG_PLAY` 不再清空 `wall_prob`）：手柄恒定 `vx=0.8` 连续 900 步（18 s），seed 7 与默认 seed 0、`model_100000.pt` 与 `model_40000.pt` 均为 **0 摔 / 0 重置**（修复前每 300 步 1–8 次）。已排除的原因：观测噪声、航向开环、指令速度（0.45 与 0.8）、摩擦随机化、env 数量、地形网格布局。边界墙位于格子内约 ±3 m，属于训练视觉分布的一部分，不要删除（参见 `parkour_env_cfg.py` 中的注释）。实操建议：`max_lin_x ≤ 0.8`；不要在 `vx=0` 时大角度原地转（该组合训练中不存在）。

### 7.4 导出 ONNX

```bash
.venv/bin/python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-SuperMimic-G1-Play-v0 \
  --checkpoint-file "$PARKOUR_CKPT" \
  --num-envs 1 \
  --viewer none \
  --max-steps 1 \
  --export-onnx True \
  --onnx-output-dir "$PARKOUR_ONNX"
```

使用单环境使导出示例 batch 明确为 1。核心产物为 encoder、actor 和 metadata；若导出器生成额外文件，也应保留并检查实际输入输出签名。

### 7.5 使用 ONNX 在相同仿真里验证

```bash
.venv/bin/python -m instinct_mj.scripts.instinct_rl.play \
  Instinct-Parkour-Target-Amp-SuperMimic-G1-Play-v0 \
  --use-onnx True \
  --no-resume True \
  --onnx-model-dir "$PARKOUR_ONNX" \
  --num-envs 1 \
  --viewer none \
  --max-steps 1000
```

`--no-resume True` 在这里表示跳过 `.pt` 加载，直接使用 ONNX；不能同时要求导出 ONNX。

当前加载器优先尝试可用 CUDA provider，否则用 CPU。固定 batch=1 的 ONNX 在多环境下通过逐环境调用兼容，并非真正批量加速。代码还会将观测转到 CPU NumPy，因此它主要用于兼容验证，不能直接作为最终实机延迟优化结果。

即便只用 ONNX，当前 Play 仍构造完整环境和 motion reference sensor，所以可能仍需要本地参考动作文件。**纯策略计算不需要数据集**与**当前仿真启动流程依赖数据集**是两个不同层面。

## 8. 实机运行端还需要实现什么

本仓库已经提供仿真、模型导出和 ONNX 仿真加载路径。上述命令不等于完成了 G1 的电机通信、相机驱动和实时控制程序，也不证明策略已完成实机验证。

运行端至少需要：

1. 读取 IMU、29 个关节位置和速度，变换到策略坐标与顺序。
2. 接收三维速度命令；若使用目标点，需要上层定位与目标到速度的转换。
3. 处理深度图并维护时间戳一致的图像历史。
4. 更新本体历史，编码图像，将 896 维输入送入 actor。
5. 将输出按 offset/scale 转换为关节目标，再映射到硬件顺序。
6. 按约定裁剪动作/目标，使用匹配的控制增益和周期发送命令。
7. 按真实执行的动作维护下一步 `actions` 历史，而不是存入绝对关节目标。

策略循环示意：

```python
# 接口示意，不是可直接运行的机器人驱动程序
state = read_robot_state()
proprio = build_scaled_proprio(state, velocity_command, previous_action)
proprio_history.push(proprio)
depth_history.push_if_new(preprocess_depth(read_depth_frame()))

x = flatten_by_feature_blocks(proprio_history)  # [1, 768]
images = select_depth_history(depth_history)    # [1, 8, 18, 32]
z = depth_encoder(images)                      # [1, 128]
a_raw = actor(concat(x, z))                     # [1, 29]
a = apply_agreed_action_limits(a_raw)
q_target = q_default + action_scale * a
send_joint_targets(map_to_hardware(q_target), kp, kd)
previous_action = a
```

若实机控制器进一步改变了目标或限制了动作，应明确策略历史记录哪一层的动作，并检查由此引入的训练/部署差异。

### 8.1 先做输入级和闭环一致性验证

- 对同一批观测，比较 PyTorch 与 ONNX 的 encoder latent、actor 输出；先定位输入和网络误差，再比较不同轨迹。
- 检查每个特征块的范围、单位、历史次序，尤其是关节顺序和图像帧间隔。
- 对当前运行时导出的关节名、offset、scale、Kp/Kd 做逐关节核对。
- 验证控制和深度采集延迟；不能因为推理耗时小就忽略图像历史过期。
- 在相同种子、地形、命令和终止条件下比较 PyTorch/ONNX 闭环表现。
- 上下楼分别记录通过率、净进展、滑脚、碰撞和失败原因，而不是只统计存活时间。

这些是接口与效果验证步骤；本文未对外部 `instinct_onboard` 的当前版本作完整审计。

## 9. 当前实现的局限与容易误读之处

| 项目 | 需要理解的事实 |
|---|---|
| 高存活率 | 超时前没摔倒，可能是停在障碍前；不等于通过率 |
| 想象奖励高于仿真奖励 | 前者含 AMP，后者只有环境任务奖励；不能直接作数值比值 |
| 想象 survival | 对应 0.64 s 左右的软存活，不是 20 s 回合成功率 |
| 硬阈值奖励 | `dont_wait` 的速度比较没有直接速度梯度；仅增大系数不能修复这一点 |
| 新增环境奖励 | 必须同步实现 SuperMimic 解析奖励，否则 actor 的训练目标不匹配 |
| holdout | 已修复：按地形类型分层、每类内部随机 10%（`build_holdout_mask`），不再按环境编号截尾；`sample_windows` 支持索引集合 |
| 地形映射 | 已修复：从生成器实际列映射取类型（`compute_column_sub_terrains`），curriculum 模式列 i = 第 i 类地形，命令/评估共用 |
| 高度图缓存 | 已修复：key 补入 hfield 数据/尺寸/布局并升级缓存版本 3，避免跨场景复用旧高度图 |
| AMP 正则系数 | logit 正则实际硬编码系数 1.0，不能按配置 0.04 解读 |
| Play 表现 | 与训练环境在围墙、时长、摩擦和重置条件上不同 |
| 版本复现 | 工作区有修改，且相邻 mjlab 为 editable 依赖；应连同依赖版本保存 |

2026-10-27 的运行分析发现：策略在小样本楼梯评估中较好，但中高难度沟壑可能长时间停滞，高箱体仍会失败。该诊断不应直接推广为稳定实机通过能力。详细证据保存在对应运行的 `analysis_2026-10-27/analysis.md`，该分析目录不作为本文 Git 提交的一部分。

## 10. 阅读代码的建议顺序

| 文件 | 重点 |
|---|---|
| [任务注册](../src/instinct_mj/tasks/parkour/config/g1/__init__.py) | 训练/Play 工厂与 runner 选择 |
| [环境配置](../src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py) | 相机、观测、动作、奖励和终止 |
| [策略配置](../src/instinct_mj/tasks/parkour/config/g1/rl_cfg.py) | MoE、深度编码器、PPO 与 SuperMimic 区别 |
| [Parkour runner](../src/instinct_mj/rl/supermimic/parkour/runner.py) | collect / wm_update / style_update / policy_update / save / load |
| [解析 MDP](../src/instinct_mj/rl/supermimic/parkour/mdp.py) | 想象奖励、命令、观测与软终止 |
| [仿真读取](../src/instinct_mj/rl/supermimic/parkour/sim.py) | 根部状态、接触、命令与上下文 |
| [网络](../src/instinct_mj/rl/supermimic/networks.py) | 世界模型、decoder、critic 和归一化 |
| [AMP](../src/instinct_mj/rl/supermimic/style.py) | 判别器损失与风格奖励 |
| [Replay buffer](../src/instinct_mj/rl/supermimic/buffer.py) | 窗口采样、终止 mask 与历史重建 |
| [播放入口](../src/instinct_mj/scripts/instinct_rl/play.py) | PT 加载、ONNX 导出、metadata 和 viewer |
| [ONNX loader](../src/instinct_mj/tasks/parkour/scripts/onnxer.py) | 图像编码、896 维拼接和推理 |
| [资产与执行器](../src/instinct_mj/assets/unitree_g1.py) | 默认姿态、Kp/Kd、lag 和 action scale |

本文中给出的数值对应核对时的配置。针对具体 checkpoint，应同时检查其 `params/agent.yaml`、`params/env.yaml`、导出文件签名及实际环境解析后的数组。
