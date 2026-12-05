# Instinct-Parkour-Target-Amp-Teleop-G1-Play-v0 与 SSR 楼梯任务：奖励函数与训练架构对比

对比对象：

| | A：Instinct-Parkour-Target-Amp-Teleop-G1-Play-v0 | B：SSR 楼梯任务（Instinct-stairs-Teleop-PPO-G1-V0） |
|---|---|---|
| 定义位置 | `/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/__init__.py:86` | `src/instinct_mj/tasks/stairs/config/g1/__init__.py`（`env_entry_point=instinct_mj.rl.stairs_ssr.env:StairsSSREnv`，`runner_entry_point=instinct_mj.rl.stairs_ssr.runner:StairsSSRRunner`） |
| 环境配置 | `g1_parkour_teleop_play_cfg.py` → `instinct_g1_parkour_amp_final_cfg(play=True, shoe=True)` | `instinct_mj/tasks/stairs/config/g1/ssr_cfg.py:env_cfg()`（以 `instinct_g1_stairs_ppo_env_cfg()` 为底） |
| 训练配置 | `g1_parkour_amp_instinct_rl_cfg`（`rl_cfg.py`，`MoEPolicyCfg` + `AmpAlgoCfg`） | `ssr_cfg.py` 内的 `G1StairsSSRRunnerCfg`（网络在 `networks.py`，四优化器在 `algorithm.py`） |
| 本质 | 已训好的 Target-Amp 策略的**手柄回放封装** | 论文 SSR 的**专用楼梯训练架构** |

一句话结论：两者的差别不在"系数高低"，而在**奖励里有没有"踏面几何/落脚事件"这一类信号**，以及**训练架构能不能把不同目标拆开优化**。A 的 29 项奖励是"速度跟踪 + 运动质量正则"，没有任何一项直接给"踩上高一级踏面"付钱；B 的 32 项里有 11 项专门描述支撑相、步长、步宽、落脚软硬。本仓库实测把 A 的奖励栈原样搬到楼梯地形后，上台阶能力始终为 0，而 `valid_step / stagger_bonus / soft_landing_stairs / foot_edge_penalty` 四项奖励在第 21000 轮仍然是 0——这正是"信号缺失"而不是"网络不够大"。

---

## 1. 两个任务实际在做什么

### A：Parkour Target-Amp 的 Teleop-Play 封装

`instinct_g1_parkour_teleop_play_cfg()` 只改三件事（`g1_parkour_teleop_play_cfg.py`）：

1. `commands["base_velocity"]` 换成 `TeleopVelocityCommandCfg`：手柄直写 \((v_x, v_y, \omega_z)\)，`resampling_time_range=(1e6, 1e6)`（不重采样），`velocity_control_stiffness=2.0`、`heading_control_stiffness=2.0`，`max_lin_x=1.0 / max_lin_y=0.0 / max_yaw=1.0`，`num_envs=1`，`episode_length_s=1e6`，只有 `env_idx==0` 受手柄驱动；
2. 相机改为跟随机器人（distance 4.0，elevation −15，azimuth 180）；
3. `pop("push_robot")`，相机 `rejected_hit_behavior` 按是否 legacy depth 取 `"miss"` / `"continue"`。

**奖励栈原样继承训练配置，play 时不参与学习**。所以问"A 的奖励函数"其实就是问 `instinct_g1_parkour_amp_final_cfg` 的奖励（`g1_parkour_target_amp_cfg.py:738`），而"teleop play"这一层对奖励没有任何贡献。

### B：SSR 楼梯任务

- 地形：三列 `flat / stairs_up / stairs_down`（30 / 35 / 35），级高 0.10→0.20 m 课程，踏面默认 35 cm，`max_init_terrain_level=2`；
- 命令：楼梯列限速 0.3–0.7 m/s，朝向 ±30°（`heading_control_stiffness=2.0`）；
- AMP 参考：`assets/motion_reference/stairs_amp_selection.yaml`（69 条，按三列 30/35/35 分组）；
- 奖励：整组替换为论文 Table 6 的 32 项（`ssr_cfg.py` 中 `from ... import rewards_ssr as P` 之后的一整段 `put(...)`）；
- 观测：`proprio_history`（96 维 × 8 帧）+ 单帧 36×36 深度（`mdp.depth`，robust 时加相机错配仿射/平移）；
- critic：399 维 privileged（含 180 维 base 几何标签 + 100 维 foot 几何标签）；
- 回合 20 s、`decimation=4`（200 Hz 物理 / 50 Hz 策略）、4096 envs。

### 任务层面的关键差别

| 维度 | A：parkour teleop | B：SSR stairs |
|---|---|---|
| 机器人要学的行为 | 粗糙地形上按手柄速度走（含少量台阶/沟壑） | 三列楼梯上稳定交替上下、平地类人行走 |
| 地形生成 | `hacked_generator` + `ROUGH_TERRAINS_CFG`，`max_init_terrain_level=5`，另有 `virtual_obstacles` 边缘圆柱 | 三列可控级高/踏面楼梯，列配额 30/35/35 |
| 命令 | 位置+速度混合（`PoseVelocityCommandCfg`，8–12 s 重采样，target_dis 0.4，`only_positive_lin_vel_x=True`，按地形给速度带） | 纯速度命令（楼梯列 0.3–0.7 m/s） |
| AMP 数据 | AMASS 大库（本次改造用单片段 `parkour_motion_without_run_retargetted.npz`） | 69 条楼梯片段，按列分组 |
| 观测 | 7 个观测项各 8 帧历史 + 深度 8×(18×32) | 96 维 proprio × 8 帧 + 单帧 36×36 深度 |
| 训练器 | `instinct_rl` 单 PPO + 一个 AMP 判别器 | SSR 自研四优化器 runner |

---

## 2. 奖励函数差别

### 2.1 结构差别：单目标标量和 vs 三通道加权

A 的奖励是**一个标量**，所有项直接相加：

\[
r_t = \sum_i w_i \, \phi_i(s_t) \cdot \Delta t
\]

B 的奖励是**三个通道**，算法侧按组权重再合成：

\[
r_t = w_{\mathrm{task}} r^{\mathrm{task}}_t + w_{\mathrm{foothold}} r^{\mathrm{foothold}}_t + w_{\mathrm{style}} r^{\mathrm{style}}_t,\qquad (w_{\mathrm{task}}, w_{\mathrm{foothold}}, w_{\mathrm{style}}) = (1.0,\ 0.25,\ 0.5)
\]

其中 `foothold` 与 `style` 分别来自落脚分布模型和 AMP 判别器，`task` 才对应上表的解析项。也就是说 B 的两类"软目标"可以在训练中单独调权、单独预热（`INSTINCT_SSR_STYLE_WARMUP` 默认 800 轮），而 A 里 AMP 风格奖励只是任务奖励的一个加数（`transition.rewards += 0.25 · v`），调风格权重就等于整体改写奖励尺度。

### 2.2 A 的奖励表（29 项，`g1_parkour_target_amp_cfg.py:738` 起）

| 类别 | 项 | 权重 | 关键参数 |
|---|---|---|---|
| 跟踪 | `track_lin_vel_xy_exp` | +3.0 | \(\sigma=0.5\) |
| | `track_ang_vel_z_exp` | +2.0 | \(\sigma=0.5\) |
| | `heading_error` | −1.0 | |
| | `heading_align` | −0.3 | near 0.4 |
| | `dont_wait` | −1.5 | v_cmd_min 0.3 |
| | `stand_vel_penalty` | −1.0 | lin/ang 0.15 |
| | `is_alive` | +3.0 | |
| 足部/步态 | `feet_air_time` | **+2.5** | vel_threshold 0.15 |
| | `feet_slide` | −0.4 | threshold 1.0 |
| | `feet_flat_ori` | −0.5 | |
| | `feet_at_plane` | −0.15 | height_offset 0.058 |
| | `feet_close_xy` | +0.4 | threshold 0.12，\(\sigma=0.2236\) |
| | `impact_velocity` | −5.0 | vz_deadband 0.5 |
| | `volume_points_penetration` | −4.0 | weight_mode mid |
| | `toe_in_penalty` | −5.0 | hip_yaw |
| | `joint_deviation_hip` | −0.5 | hip_roll |
| | `undesired_contacts` | −1.0 | |
| 正则/安全 | `ang_vel_xy_l2` | −0.05 | |
| | `dof_torques_l2` | −1.5e−7 | 腿 |
| | `dof_acc_l2` | −1.25e−7 | 全部 |
| | `dof_vel_l2` | −1e−4 | 全部 |
| | `action_rate_l2` | −0.008 | |
| | `flat_orientation_l2` | −3.0 | |
| | `pelvis_orientation_l2` | −3.0 | |
| | `energy` | −5e−5 | normalize_by_stiffness |
| | `freeze_upper_body` | −0.004 | shoulder/elbow/wrist/waist |
| | `dof_pos_limits` | −1.0 | |
| | `dof_vel_limits` | −1.0 | soft_ratio 0.9 |
| | `torque_limits` | −0.01 | limit_ratio 0.8 |

正奖励 5 项（权重和 10.9），负奖励 24 项。**没有任何一项直接依赖踏面高度、落脚位置、支撑相时长或步长。**

### 2.3 B 的奖励表（32 项，`ssr_cfg.py` + `rewards_ssr.py`）

| 类别 | 项 | 权重 | 关键参数 |
|---|---|---|---|
| 速度跟踪 | `track_lin_vel_xy` | +1.0 | \(\sigma_v=0.10\)（不是 0.5） |
| | `track_lin_shortfall` | −0.5 | command_eps 0.10（线性，补高斯核远场死梯度） |
| | `track_ang_vel_z` | +0.8 | \(\sigma_\omega=0.25\) |
| | `hold_velocity` | −2.0 | fade 0.08 |
| | `forward_progress` | +0.5 | |
| 姿态/站立 | `orientation` | +0.5 | \(\sigma_g=0.01\) |
| | `base_height` | +0.4 | target 0.800 |
| | `tilt_linear` | −1.0 | |
| | `ang_vel_xy` | +0.25 | |
| | `stand_still` | −0.12 | |
| | `still_displacement` | −1.5 | max_disp 0.3 |
| | `dof_vel_still` | −0.6 | ref 1.0 |
| | `dof_acc_still` | −0.3 | ref 20 |
| **步态几何** | `single_support` | +0.2 | stairs_scale 0（楼梯列不算） |
| | `single_support_stairs` | +0.8 | air_target 0.28/0.40，min_lift 0.06 |
| | `stride_length` | +0.5 | target 0.25，stairs 0.20，max_air 0.45 |
| | `support_fraction` | +0.5 | tolerance 0.025，stairs_only |
| | `feet_lateral_distance` | +0.3 | min 0.28，near 0.18 |
| | `foot_landing_soft` | +2.5 | vz_ref 0.5 |
| | `swing_back_penalty` | −0.3 | |
| | `feet_stumble` | −2.0 | |
| | `contact_slippage` | −0.2 | |
| | `feet_air_time` | **−1.0** | 目标 0.45（A 里是 +2.5） |
| | `impact_velocity` | −0.6 | |
| 正则/安全 | `action_rate` | −0.12 | |
| | `action_smoothness` | −0.06 | |
| | `dof_velocity` | −0.96 | |
| | `dof_torque` | −0.6 | |
| | `dof_deviation` | −1.8 | |
| | `dof_pos_limits` | −1.5 | |
| | `dof_vel_limits` | −6.0 | |
| | `dof_torque_limits` | −6.0 | |

正奖励 12 项（权重和 8.25），负奖励 20 项。

### 2.4 逐类差异与后果

| 差异 | A（parkour） | B（SSR） | 造成的后果 |
|---|---|---|---|
| 速度核宽度 | \(\sigma=0.5\) | \(\sigma_v=0.10\)，另加线性 shortfall | A 的核在误差 0.5 m/s 时仍有 0.37 的回报，"慢一点"几乎不亏；B 在楼梯上对速度误差敏感，并用线性项保证远场有梯度 |
| 朝向 | `heading_error −1.0` + `heading_align −0.3` | `hold_velocity −2.0` + `forward_progress +0.5` | A 用"朝向偏差"罚歪；B 直接罚"该走走不动"，对走歪的约束更间接但更强 |
| 腾空时长 | `feet_air_time +2.5`（正向） | `feet_air_time −1.0`（负向） | A 奖励"迈得久"，在 26–35 cm 踏面上会鼓励大跨、踩空；B 反过来限制腾空，配合 `stride_length` 把步长压到 0.20–0.25 m |
| 踏面几何 | 仅有 `feet_at_plane`（用左右脚底射线雷达罚"接触脚不在局部地面上"）与 `volume_points_penetration`（罚穿模），两者都是"别做错" | `single_support_stairs`、`support_fraction`、`stride_length`、`feet_lateral_distance` | A 唯一能感知局部地面高度的是两个**惩罚**项；"踩上高一级踏面"与"在平地上迈一步"在奖励上仍然不可区分（本任务实测 `valid_step`/`stagger_bonus`/`soft_landing_stairs`/`foot_edge_penalty` 四项在 21000 轮仍恒为 0） |
| 落脚质量 | `impact_velocity −5.0`（死区 0.5 m/s） | `foot_landing_soft +2.5`（vz_ref 0.5） | A 只在冲击超过 0.5 m/s 时罚，且是"避免坏事"；B 是"软着陆就给钱"，在台阶下落时提供正梯度 |
| 侧向约束 | `feet_close_xy +0.4`（实现是 `exp(-max(0.12-d,0)/σ²)-1`，即两脚**窄于** 0.12 m 才扣分，最重 −0.4） | `feet_lateral_distance +0.3`（两脚分开 0.28 m 才给满）+ `tilt_linear −1.0` | 两者方向一致（都要站宽），但 A 的阈值只有 0.12 m 且量级只有 0.4；本任务另加的 `feet_spacing`（目标 0.25 m）才补上用户要求的站宽 |
| 姿态表达 | L2 罚（`flat_orientation −3.0`、`pelvis_orientation −3.0`） | 高斯正奖励（`orientation +0.5`、`base_height +0.4`） | L2 罚在偏离大时梯度线性增长，容易把机器人压成蹲姿/僵硬；B 用有界核，且 `base_height` 有实测标定（0.800 m，避免 0.710 的反解循环） |
| 站立 | `is_alive +3.0` + `stand_vel_penalty −1.0` | 无 `is_alive`，用 `base_height`/`orientation`/`stand_still` 表达 | A 的 `is_alive` 是大额常数项，容易主导预算（本任务实测占 28.4%） |

### 2.5 实测证据（本仓库，2026-11-22）

把 A 的奖励栈 + `feet_spacing 0.8` + `soft_landing_stairs 1.0` 迁到楼梯地形（任务 `Instinct-Parkour-Target-Amp-Stairs-G1-v0`）后：

| 检查点 | 下行 | 上行 |
|---|---|---|
| `model_20000`（基线） | 1/2 通过 | 0/2（摔 7 次，dx −0.19，ydrift 1.56） |
| `model_20500` | **2/2 通过**（dz −0.67/−0.68，7–10 踏面，ydrift 0.04–0.15） | 0/2（13 次摔倒，dx +0.03） |
| `model_21000` | **2/2 通过**（dz −0.67/−0.68，9–10 踏面） | 0/2（dz −0.02，dx 0.34，20 s 内 12 次重置） |

训练侧第 21059 轮的奖励统计：

| 项 | 值 | 含义 |
|---|---|---|
| `valid_step` | **0.0000** | "踩到新踏面"事件从未发生 |
| `stagger_bonus` | **0.0000** | 双脚从未分处不同踏面 |
| `soft_landing_stairs` | **0.0000** | 从未在台阶面上落地 |
| `foot_edge_penalty` | **0.0000** | 从未踩到阶沿 |
| `feet_clearance` | 5.48 | 抬脚有，但没抬到高踏面上 |
| `foothold_support` | 15.79 | 支撑在"某个平面"上 |
| `feet_spacing` | 8.29 | 间距项在学习 |

四项为 0 是**同源的**：它们都依赖"踏面高度差"这一事件，而 A 的奖励里除它们之外没有任何项会在机器人踩上高踏面时给出额外回报——策略沿"下台阶"方向（主要靠 `impact_velocity`、`feet_flat_ori` 就能拿分）收敛了，沿"上台阶"方向没有梯度。

---

## 3. 训练架构差距

| 维度 | A：parkour（instinct_rl PPO + Wasabi AMP） | B：SSR（四优化器） |
|---|---|---|
| 策略网络 | `EncoderMoEActorCritic`：深度编码器 `Conv2dHeadModel`（8 帧 18×32 深度 → 1 层 conv，4 个特征图 → MLP 256/256 → 128 维 latent）+ 4 专家 `MoeLayer`（256/128/64） | `Perception`：proprio 768→512/256/128，深度 36×36 conv 32/64/128（k8/4/3，s4/2/2），GRU 256，fusion 512/256/128→48，另有 4 个重建头（base_map 180 / foot_map 100 / next_proprio 96 / velocity 3）；`ActorCritic`：3 专家 147→1024/512/128（门控 128）+ 3 个 critic 399→512/256/128 |
| 记忆机制 | 帧堆叠：8 帧 × 96 维 proprio + 8 帧深度（`history_skip_frames=5`，跨度 0.8 s） | 单帧 proprio + 单帧深度 + GRU 隐态跨步传递（`initial_hidden`），等效感受野由训练决定 |
| 输入维度 | actor 896（768 proprio + 128 latent），critic 同上 + base_lin_vel | actor 147（96 最新 proprio + 48 latent + 3 速度），critic 399 privileged |
| AMP 特征 | 5 项 × 10 帧 = 670 维 | 13 body × (3 pos + 6 ori) + 7 腿 body × 3 vel = 138 维 × 2 帧 |
| 判别器 | 单个 MLP [1024, 512]，`quad` 奖励 \( \mathrm{clamp}(1-(D-1)^2/4, \min 0) \)，梯度罚 5.0，AdamW lr 1e-4，wd 3e-4，logit wd 0.04，系数 0.25 | 2 个按地形分组的 MLP（276→512/256/128），least-squares AMP（真 +1 / 假 −1），梯度罚 20.0，replay 10 万，wd 1e-4 |
| 优化器 | 1 个（PPO），自适应 lr 1e-3，`desired_kl=0.01`，epochs 5，minibatch 4，entropy 0.006 | 4 个（PPO / prediction / foothold / discriminators），lr 5e-4，`desired_kl=0.03`，entropy 0.005，参数集互不重叠且断言 |
| 奖励 → 梯度 | 标量直接进 GAE | 三通道分别算优势，按 (1.0, 0.25, 0.5) 加权后进 PPO（style 通道还有 800 轮预热） |
| 额外监督目标 | 无 | 落脚分布模型（高斯 NLL，1024 样本，接触视界 50）+ 几何标签重建 + 速度估计 |
| 课程/域随机 | `terrain_levels`（`tracking_exp_vel`），相机噪声/延迟、执行器延迟 6 帧 | 三列独立地形课程 + 列配额；DR 斜坡（1500 轮干净 → 3000 轮线性到 1）；`mirror_leg_start` 0.5 重置镜像 |
| 规模 | 2048 envs（历史 run 4096 可跑），24 steps/iter，20 s 回合 | 4096 envs，24 steps/iter，20 s 回合 |
| 终止项 | time_out / terrain_out_bound / base_contact / bad_orientation / root_height / dataset_exhausted | 同上 + `pelvis_low`（骨盆高于较高脚 < 0.35 m） |

### 3.1 三处结构性差距

1. **感知容量与记忆方式**。A 的深度编码器只有 1 层 conv、4 个特征图，靠 8 帧堆叠拿时序；B 是三层 conv + GRU，用隐态做记忆，并且有重建监督把"几何"压进 latent。A 的 critic 用 privileged 观测但只走 MLP；B 的 critic 399 维里含 180+100 维显式几何标签，等于把"踏面在哪里"直接喂给价值函数。
2. **优化目标的可分离性**。A 把所有目标揉成一个标量，`is_alive`（+3.0）这种常数项会占预算大头（实测 28.4%），改动任何一项都要重新平衡全表；B 把 task / foothold / style 分开算优势再加权，可以单独预热、单独调权。
3. **有没有"落脚"这个中间变量**。B 显式学 \(p(\text{落脚点}\mid \text{观测})\) 并用它产生引导奖励（视界 50 步）；A 完全没有落脚概念，只有 `feet_at_plane` 这种"脚底到平面的距离"罚项。

### 3.2 差距与"能不能不改网络就补上"

不许改网络时，A 能借的只有 B 的**奖励项**（以及课程/终止项），不能借 B 的 GRU、落脚模型、分组判别器、四优化器。这也正是本仓库当前的做法：把 B 的 7 项几何奖励移植进 A 的奖励组，权重按实测预算重新标定。

---

## 4. 已实施与建议

已实施（`src/instinct_mj/tasks/stairs/mdp/rewards_ppo.py` + `g1_parkour_stairs_cfg.py:_add_gait_quality_rewards`）：

| 项 | 权重 | 来源 |
|---|---|---|
| `feet_spacing` | +0.8 | 用户要求（双脚 25 cm 间距） |
| `soft_landing_stairs` | +1.0 | 用户要求（台阶面低冲击落脚） |
| `stagger_bonus` | +8.0 | v37 / SuperMimic |
| `foot_heading_penalty` | −3.0 | v37（扣除 G1 默认外八 0.18 rad） |
| `hover_penalty` | −4.0 | v37 |
| `stride_symmetry_penalty` | −6.0 | v37 |
| `arm_symmetry_penalty` | −1.0 | v37 |
| `arm_amplitude_penalty` | −4.0 | v37（相对 `default_joint_pos`，0.30 rad 死区） |
| `stand_still_penalty` | −8.0 | v37 |
| `lateral_velocity_penalty` | −6.0 | v37 |
| `arm_swing` | 0.0 | 废（原实现直接罚关节角绝对值，默认姿态 elbow 0.6 rad 就已超阈值） |

尚未移植、按性价比排序的候选：

1. `single_support_stairs`（+0.8）与 `support_fraction`（+0.5）：直接给"单腿支撑 + 触地比例"付钱，是 B 里最接近"交替上下台阶"的解析项；
2. `stride_length`（+0.5）：把步长压到 0.20–0.25 m，避免大跨踩空；
3. `feet_lateral_distance`（+0.3）：与 `feet_close_xy`（+0.4）方向相反，需要先决定要"窄站"还是"宽站"；
4. 把 `is_alive` 从 +10 往下调、把预算挪给几何项——但要先确认 episode 长度不掉（当前 955/1000 步）；
5. `base_height` 正奖励替代 `flat_orientation_l2` 的强 L2 罚（注意 B 里 0.710→0.800 的坑：0.710 是从蹲姿反解出来的循环值）。

---

## 5. 索引

| 内容 | 位置 |
|---|---|
| Parkour 奖励组（29 项） | `src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:738` |
| Parkour 观测/命令 | 同文件 500–736 行 |
| Parkour PPO/AMP 超参 | `src/instinct_mj/tasks/parkour/config/g1/rl_cfg.py:19-97` |
| Teleop 封装 | `src/instinct_mj/tasks/parkour/config/g1/g1_parkour_teleop_play_cfg.py` |
| Parkour 任务注册（含 Teleop-Play） | `/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/__init__.py:86` |
| SSR 奖励组（32 项） | `src/instinct_mj/tasks/stairs/config/g1/ssr_cfg.py`（`from mjlab.managers import RewardTermCfg` 之后） |
| SSR 奖励函数实现 | `src/instinct_mj/tasks/stairs/mdp/rewards_ssr.py` |
| SSR 网络 | `src/instinct_mj/rl/stairs_ssr/networks.py` |
| SSR 四优化器 | `src/instinct_mj/rl/stairs_ssr/algorithm.py` |
| SSR runner（三通道奖励/DR 斜坡/预热） | `src/instinct_mj/rl/stairs_ssr/runner.py` |
| 本任务奖励组 | `src/instinct_mj/tasks/stairs/config/g1/g1_parkour_stairs_cfg.py` |
| 新奖励函数 | `src/instinct_mj/tasks/stairs/mdp/rewards_ppo.py` |
| 奖励预算探针 | `scripts/stairs/reward_budget_probe.py` |
| 楼梯评估 | `scripts/stairs/eval_stairs.py` |
