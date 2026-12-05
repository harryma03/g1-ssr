# G1 SuperMimic：SSR 落脚预测接入与训练诊断

本次实现了训练时使用的落脚预测与支撑奖励、动作二阶平滑约束，并修复了摩擦随机化和旧检查点续训的一个实际问题。没有完成新策略的长期训练与真机验收，因此不能把这些代码称为“已证实更会下楼、实机不抖”的策略。

## 论文与当前框架的对应关系

研究对象是本地 `docs/2605.30770v1.pdf`，题为 **SSR: Scaling Surefooted and Symmetric Humanoid Traversal to the Open World**。已核对第 4 页的框架图、公式 (1)–(3)，以及附录 A.3–A.6 的奖励、网络和随机化设置。

论文的落脚模块接收特权状态和当前动作，预测左右脚下一次有效接触的二维均值和各向同性标准差。真实未来接触用于高斯负对数似然监督；在摆动阶段，提前评估预测位置附近的整块脚底支撑，落地后评估实际脚底支撑。论文还包含等变编码器、潜空间对称增强和多地形判别器；本次没有复现这些独立贡献。

SSR 使用 PPO 和 AgiBot X2。本项目使用 G1、29 个关节、SuperMimic 世界模型和 BPTT，因此做了以下明确适配：

| 项目 | 论文 | 本次实现 |
|---|---|---|
| 预测器 | ELU MLP `[256,128]` | 相同隐藏层，输入使用现有 G1 状态、地形扫描、动作、前一动作、命令、脚计时器和脚位置 |
| 接触目标 | 第一次有效未来接触，当前基座坐标系 | 当前正在摆动的脚，未来 40 控制步内连续接触 2 步；使用**源时刻根部的重力对齐 yaw 坐标系** |
| 损失 | `error²/(2σ²) + 2 log σ` | 按有效脚屏蔽；无未来接触、终止、超时和跨回合标签不参与监督 |
| 脚底 | X2：22.5 × 10 cm | G1 鞋底碰撞体近似矩形 20 × 7 cm，中心向前 3.9 cm；脚底高度读现有配置的 5.8 cm 偏移 |
| 支撑判定 | 硬阈值 | 记录指标时用硬阈值；BPTT 用 sigmoid 近似，避免零梯度 |
| 不确定性积分 | 离散高斯加权采样 | 二维 3×3 Gauss–Hermite 积分；策略更新时阻断 σ 梯度，防止通过放大不确定性逃避差落脚 |
| 启用时机 | 地形课程门槛，具体值未公开 | 地形等级 ≥2、至少 1000 次有效预测器更新、留出误差 ≤8 cm，再在 2000 次更新内逐渐增加摆动引导 |
| 奖励 | `exp(-(ρL+ρR)²/0.0625)`，组权重 0.25 | 同形式，乘控制 dt；斜坡不施加平脚底支撑奖励 |
| 部署 | 预测器只用于训练 | 深度编码器与 actor 输入、输出、关节顺序保持原接口；不增加真机高度图输入 |

2.5 cm 支撑采样不能配 5 cm 的粗高度图，所以启用时要求 `heightmap_resolution <= 0.025`。首次构建会增加启动时间，之后使用缓存。矩形脚底近似、当前脚朝向代替未来接触朝向、二维高度图无法表达悬空层叠结构，都是需要后续验证的限制。上述未公开的阈值是本项目的工程参数，不是论文原始参数。

## 指定训练的历史

分析目录：`logs/instinct_rl/g1_parkour_supermimic/2026-10-31_22-28-22_supermimic`。为了与实际评估检查点一致，统计固定截止到 **150000** 迭代；以下比较各指标前 100 和末 100 个日志采样点。更新中的日志后来还有更晚的采样，不混入本次检查点统计。

| 指标 | 早期均值 | 末期均值 |
|---|---:|---:|
| 仿真任务奖励 / s | 4.303 | 6.610 |
| 平均地形等级 | 1.714 | 5.971 |
| 已结束回合中的失败终止比例 | 74.25% | 9.75% |
| 回合长度 / 控制步 | 454.2 | 954.0 |
| 世界模型 8 步归一化误差 | 0.605 | 0.306 |
| 32 步留出深度 latent 预测误差 | 0.508 | 0.247 |
| 32 步保持当前 latent 的误差 | 0.917 | 0.544 |
| 解析奖励与仿真奖励绝对差 / s | 0.317 | 0.184 |

策略已学到基本运动，长时视觉预测也优于保持当前图像编码。但课程等级很早就接近 6，之后总奖励的改善不能证明困难下台阶继续改善。32 步预测误差仍显著，原始日志也没有真实落脚支撑率、实际目标关节跳变量或高频振动频谱。

想象总奖励约 12.163/s，不能直接与仿真任务奖励 6.610/s 比较：当前 AMP 风格奖励按控制步直接添加，末期约 0.10175/步，即约 5.087/s。扣除后约为 7.076/s，而且两者来自不同状态分布。本次保留现有风格奖励的定义，没有将差值全部误判为世界模型失真。

运行了一次固定种子、训练环境随机化、20 s、10 类地形 × 等级 `{2,5,8}` × 每格 2 个环境的基线检查。使用原有 `evaluate_parkour_terrain.py` 的定义：完成 = 至少到达一次命令目标且没有失败终止。这是 **60 条回合的小样本筛查**，不是论文的 1000 次穿越成功率，也不等同于完整跨越整个台阶区域。

| 地形 | 等级 2 完成 | 等级 5 完成 | 等级 8 完成 |
|---|---:|---:|---:|
| 普通上台阶 | 2/2 | 2/2 | 2/2 |
| 高上台阶 | 2/2 | 2/2 | 2/2 |
| 普通下台阶 | 0/2 | 0/2 | 0/2 |
| 高下台阶 | 1/2 | 2/2 | 1/2 |
| 方形沟槽 | 0/2 | 0/2 | 0/2 |
| boxes | 1/2 | 1/2 | 0/2 |

等级 8 高下台阶的受命令停滞步比例为 34.2%，boxes 为 35.8%。这些结果支持优先补充下台阶和边缘落脚反馈，但不足以证明新增模块已改善通过率。静站地形不能用“到达目标”解释运动能力；汇总完成率包含该地形，仅保留在原始 JSON，未作为主要结论。

原始统计、曲线和每格结果位于该 run 的 `analysis_ssr_20261101/`。可复现历史统计：

```bash
.venv/bin/python -m instinct_mj.scripts.supermimic.analyze_parkour_history \
  logs/instinct_rl/g1_parkour_supermimic/2026-10-31_22-28-22_supermimic \
  --through-step 150000
```

## 额外发现：摩擦随机化与续训失稳

`tasks/parkour/mdp/events.py` 的摩擦包装函数调用了 mjlab 的随机化函数，却没有继承 `@requires_model_fields("geom_friction")` 声明。事件管理器只检查注册的外层函数，因此没有申请每个仿真环境独立的摩擦存储。

指定检查点保存的摩擦均值为约 0.3644，标准差被压到下限 **0.001**。更换种子和环境数恢复时，新的共享摩擦值在此归一化下严重偏离训练输入；小环境测试中世界模型 8 步误差曾超过 1000。不能用这样的续训状态更新策略。

修复包括：

1. 给外层事件函数声明独立 `geom_friction` 字段，使摩擦真正按环境随机化。
2. 对旧的常量摩擦检查点迁移世界模型、critic、failure head 的对应输入：将旧常量贡献吸收到第一层 bias，清零这一列未学到物理变化的权重与优化器动量，采用新分布的标准化坐标。其他输入和已学到的网络权重保留，actor 不改。
3. 自动增加 500 次迭代的动力学适应期，冻结 actor **及其深度编码器**；恢复的 failure head 重新预热。预热终点保存在 sidecar，恢复中途检查点不会跳过。

这使后续训练有机会学习不同摩擦的动力学，而不是把一个从未训练过的常量输入放大。它不能使旧策略自动获得真机摩擦鲁棒性。

## 启动新增训练

按 2026-11-02 的继续指令，以下命令从指定的 15 万步继续，创建新的 run，目标为总计 **30 万步**，每 **5000** 次保存。原有数据与检查点不覆盖。架构是显式开启的；不带 `foothold-enabled` 时没有落脚预测奖励。

```bash
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --num-envs 1024 --device cuda:0 \
  --agent.load-run /home/aimech/Project/unitree/InstinctMJ/logs/instinct_rl/g1_parkour_supermimic/2026-10-31_22-28-22_supermimic \
  --agent.load-checkpoint model_150000.pt \
  --agent.run-name ssr_foothold \
  --agent.max-iterations 300000 \
  --agent.save-interval 5000 \
  --agent.foothold-enabled True \
  --agent.heightmap-resolution 0.025 \
  --agent.action-smoothness-coef 0.06
```

主要指标：`foothold/heldout_error_m`、`foothold/guidance_scale`、`foothold/heldout_2sigma_coverage`、`sim/landing_support`、`sim/safe_landing`、`sim/target_step_rad`、`sim/target_accel_rad_s2`。无有效落脚时不伪造支撑率；验证样本不足或过期时关闭摆动引导。新模块、优化器和有效更新数随 `supermimic_state_*.pt` 保存，部署模型仍为原来的 `model_*.pt` / ONNX。

实际奖励统计保持原有任务奖励定义。新落脚与平滑奖励进入 SuperMimic 的策略/价值学习；新增真实仿真指标单独记录，避免把额外奖励混进原有解析误差统计。动作二阶惩罚为 `-0.06 * mean((a_t-2a_{t-1}+a_{t-2})²) * dt`，没有在部署端偷偷增加滤波延迟。

## play 时可视化预测落点

预测器只在训练时使用，`model_*.pt` 与 ONNX 导出里没有它；权重保存在同目录的 `supermimic_state_<it>.pt`（`foothold` 条目）。播放时加 `--foothold-viz True` 会：

1. 用 sidecar 中保存的训练配置重建 SuperMimic 解析 MDP（`heightmap_resolution`、脚底矩形、`feet_at_plane` 偏移都与该 run 一致；首次启动按该地形构建全局高度图并缓存）；
2. 恢复 `FootholdPredictor`；本次检查点（`model_300000.pt` / `supermimic_state_300000.pt`）为 150000 次更新、328 维输入；
3. 每个控制步在 `env.step()` 之前推理一次，输入顺序与 `ParkourSuperMimicRunner.collect()` 相同：状态 `S_t`、本步动作 `a_t`、上一步动作 `a_{t-1}`、脚部 air/contact 计时器、以及策略当前观测到的 3 维速度指令；
4. 通过 `env.manager_visualizers` 交给 viewer 绘制，native 与 viser 都支持；`R` 键可开关全部调试几何。

```bash
.venv/bin/instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file logs/instinct_rl/g1_parkour_supermimic/2026-11-02_21-35-22_ssr_foothold_resume/model_300000.pt \
  --num-envs 1 --export-onnx True --use-onnx True --gamepad True --viewer native \
  --gamepad-max-lin-x 0.8 --no-obs-noise True \
  --foothold-viz True
```

绘制含义：

| 图形 | 含义 |
|---|---|
| 橙色 / 青色 | 左脚 / 右脚 |
| 亮 / 淡 | 该脚正在摆动 / 处于支撑相（摆动相的预测才是“未来落脚”，支撑相基本等于当前脚位置） |
| 地面上的矩形 | 预测落点处的脚底矩形，颜色为 SSR 式 (2) 的想象支撑度：绿=完全支撑，红=完全悬空 |
| 半透明圆盘 | 预测位置的 2σ 不确定度（各向同性；最小 1.5 cm，最大 25 cm） |
| 摆动脚上的箭头 | 从当前脚底中心指向预测落点 |

补充说明：

- `--foothold-state-file` 可显式指定 sidecar；不指定时由 `--checkpoint-file` 推出 `supermimic_state_<it>.pt`，找不到同名文件时回退到该目录最新的 sidecar 并打印警告（此时预测器与策略不是同一次迭代）。
- teleop 任务与训练任务的命令输入不完全同源：训练时预测器看到的是 `PoseVelocityCommand` 由目标点推导出的速度指令，teleop 播放时喂入的是摇杆经加速度限幅后的指令。两者都是同一 3 维槽位、范围相近，但预测器从未用摇杆指令训练过，所以这是**诊断可视化**，不能据此宣称部署策略的落脚行为已被验证。
- 站立不动时两脚都在支撑相，预测点会与当前脚位置几乎重合，这是输入分布内的正常结果，不代表预测器失效。
- 该开关只影响显示：策略观测、ONNX 导出、控制时序都不改变；播放每步只多一次预测器前向（外加一次高度图构建/读取）。
- 若某 run 的 `heightmap_resolution` 比脚底 patch 分辨率更粗，代码会打印警告并按 patch 分辨率重建扫描，此时高度扫描输入与训练不一致，结论要谨慎。
- 地形每次随机时高度图缓存不会命中；调试时可用 `--terrain-seed 0` 固定地形，第二次启动即可直接读缓存。

## 2026-11-03 训练诊断与 v2 改进（从 0 重新训练）

### 两个 run 的实际曲线

`2026-11-02_01-29-15_ssr_foothold`（15 万步续训，150k→240k）与
`2026-11-02_21-35-22_ssr_foothold_resume`（240k→300k）的 TensorBoard 标量（前/末 100 个采样均值）：

| 指标 | run A 早期(150k) | run A 末期(240k) | run B 末期(300k) |
|---|---:|---:|---:|
| `foothold/heldout_error_m` | 4.10 cm | 2.83 cm | 2.89 cm |
| `foothold/train_error_m` | 3.99 cm | 2.77 cm | 2.74 cm |
| `foothold/sigma_m` | 3.81 cm | 2.63 cm | 2.60 cm |
| `foothold/heldout_2sigma_coverage` | 0.893 | 0.914 | 0.908 |
| `foothold/guidance_scale` | 0.605 | 1.000 | 1.000 |
| `foothold/valid_fraction` | 0.328 | 0.333 | 0.336 |
| `sim/landing_support` | 0.939 | 0.937 | 0.937 |
| `sim/safe_landing` | 0.912 | 0.910 | 0.910 |
| `sim/terrain_level` | 4.92 | 5.94 | 6.03 |
| `sim/reward` / s | — | 6.6–6.8 | 6.6–6.8 |

判读：

1. 预测器在 24 万步后**完全饱和**：heldout 误差 2.83 → 2.89 cm，训练误差 2.77 → 2.74 cm（几乎相等 ⇒ 不是过拟合，是信息/标签上限），σ 稳定在 2.6 cm，2σ 覆盖 91%（略偏自信，目标 95%）。
2. 2.8 cm 的误差对 G1 鞋底 **20 × 7 cm** 来说已是宽度的 **40%**。台阶踏面只有 25–30 cm，这个量级正好足以让"预测点"落到踏面边缘或下一级踏面上——与 play 可视化中"落点不在台阶面上"的现象一致。
3. `sim/landing_support`、`sim/safe_landing` 从 15 万到 30 万步**没有任何改善**（0.939→0.937、0.912→0.910），地形等级停在 **6.0**（课程 9–10 级）。说明在现有信息下，落脚引导已到瓶颈，继续在同架构上训练不会更好。

### 与论文的差距

`docs/2605.30770v1.pdf`（SSR）的 privileged state（Appendix A.2、Table 12）明确包含：

- `H^b_t`：机体高度图 **18×10**；
- `H^f_t`：**每只脚一张 10×5 的高度图**，即按照 22.5×10 cm 鞋底、**2.5 cm 采样**；
- 另外还有脚部线速度 `[v^f_R, v^f_L]`（6 维）、脚接触状态、手/脚位置等。

我们的预测器只有：1.6×1.0 m、**10 cm** 分辨率的 187 线扫描 + 若干本体特征，
**既没有 2.5 cm 的脚部高度图，也没有脚部速度**。而支撑判定用的是 2.5 cm 采样的鞋底 patch
（本仓库 `SoleSupport`，与论文 Eq. 2 一致）——输入与输出的空间尺度差了 4 倍，
网络无法分辨踏面边缘落点，这与饱和在 2.8 cm 的误差互为印证。

### v2 的改动（只影响训练期预测器）

| 项 | 旧 | v2 |
|---|---|---|
| 地形输入 | 187 线 @10 cm（1.6×1.0 m） | 保留该扫描，再**追加每只脚一张 2.5 cm 高度图**：脚底中心前 0.30 m、后 0.10 m、左右各 0.10 m（0.40×0.20 m，17×9 = 153 点/脚） |
| 脚部运动 | 无 | 每只脚 3 维线速度（脚底中心，含 ω×r，源 yaw 系） |
| 预测器输入维度 | 328 | **640** |
| 目标 / 损失 / 门控 / 支撑判定 | — | 不变（仍为 SSR 的首次持续接触 + 各向同性高斯 NLL + 3×3 Gauss–Hermite 积分） |

实现位置：`parkour/config.py` 的 `foothold_foot_patch_*`、`foothold_foot_velocity`；
`parkour/foothold.py` 的 `foot_patch_offsets` / `foot_height_patch` / `foot_velocity_features`。
脚部 patch 用**根节点 yaw 系**表达（与监督目标同一坐标系，网络可直接把格子对齐到预测位置），
高度仍按 `根 z - 地形 z` 计算并与 `mdp.scan` 一样裁剪，因此不含绝对海拔。
前向延伸到脚前 0.30 m 是对论文 10×5 脚部图的工程调整：0.45–1.0 m/s 行走时，当前摆动脚的落点在前方几十厘米处，仅覆盖鞋底的图看不到目标踏面。

预测器依旧**只用于训练**：策略观测、actor、深度编码器、ONNX 导出接口都不变，
`supermimic_state_*.pt` 里的 `foothold` 条目是唯一产物。

### 从 0 开始的训练命令（本次实际启动）

```bash
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --num-envs 1024 --device cuda:0 \
  --agent.run-name ssr_foothold_v2 \
  --agent.max-iterations 300000 \
  --agent.save-interval 5000 \
  --agent.foothold-enabled True \
  --agent.heightmap-resolution 0.025 \
  --agent.action-smoothness-coef 0.06
```

不带 `--agent.load-run/--agent.load-checkpoint`，因此 `resume=False`，世界模型、策略、预测器全部随机初始化。

实际启动情况（2026-11-03 23:18）：run 目录
`logs/instinct_rl/g1_parkour_supermimic/2026-11-03_23-18-35_ssr_foothold_v2`，进程 PID 147278，
日志 `/tmp/ssr_foothold_v2_train.log`。1024 环境、显存约 **14.4 GiB**、速度约 **2.28 it/s**
（300k 次迭代约 36 小时）。第 450 次迭代时已记录 `foothold/heldout_error_m = 2.56 cm`、
`foothold/sigma_m = 5.0 cm`（随机策略、0 级地形，只能说明指标通路正常，不能当作性能结论），
`sim/landing_support = 0.774`、`sim/safe_landing = 0.626`。

续训说明：若在旧 run 上以新架构续训，`_load_sidecar` 会检测到预测器形状不匹配，保留世界模型/critic/style，
只把预测器重新初始化并清零更新计数（摆动引导在重新通过留出验证前保持关闭）。

### 验收标准（避免过度解读）

- 主指标：`foothold/heldout_error_m` 是否**低于**旧 run 的 2.8 cm 平台（第 15 万步起比较同等地形等级）；
  `foothold/heldout_2sigma_coverage` 是否接近 0.95；
- 效果指标：`sim/safe_landing`、`sim/landing_support` 是否首次出现**上升趋势**，`sim/terrain_level` 是否越过 6；
- 可视化：在 play 中用 `--foothold-viz True` 观察预测点是否落在踏面上（摆动相的亮度标记才是有效预测）。
- 逐项指标的读法、噪声带、台阶（尤其下台阶）效果的诊断清单，见
  [`docs/g1_parkour_tensorboard_guide.md`](g1_parkour_tensorboard_guide.md)。
- 限制：监督目标是**真实首次接触位置**，其中包含策略未来动作带来的不可预知分量，误差存在下界；
  本次改动只能减小"看错地形"的系统性部分。没有真实机器人数据，不能据此宣称实机落脚改善。

## 已完成的验证

- 16 项 CPU 检查通过：首次持续接触、终止/超时屏蔽、环形 replay、源帧坐标、二维高斯 NLL、平地/边缘/缺失地形支撑、预测器冻结后的输入梯度、σ 梯度隔离、动作二阶差分、奖励门控、旧摩擦输入迁移、事件字段声明、落点世界坐标与监督目标帧互逆、可视化几何（支撑度颜色与摆动脚箭头）、每脚 2.5 cm 高度图在 0°/90° yaw 与 batch=1/2 下的坐标与高度、特征维度与脚底速度（含 ω×r 项）。
- v2 预测器的 GPU 集成检查（`check_foothold_training --updates 300 --full-policy-batch 256`，40 环境 × 400 步，临时跑）：新输入 640 维正常采样与拟合，留出误差 **14.90 cm → 5.51 cm**（全新随机初始化网络，300 次更新），2σ 覆盖 0.894；强制开启引导后 32 步 BPTT 梯度有限（18.5），预测器权重在 actor 更新中不变；sidecar 保存/重载更新计数正确（302）；显存峰值 2.27 GiB。旧 sidecar 的 328 维预测器不再报错中断，而是被识别为旧架构并重新初始化（引导会等到重新通过留出验证）。
- 从 0 启动的短跑验证（40 环境、4 次迭代、`--foothold-enabled True`）：`model_2.pt`/`supermimic_state_2.pt`、`model_4.pt`/`supermimic_state_4.pt` 正常写出，sidecar 中 `foothold` 输入维度确认为 **640**，配置中 `foothold_foot_patch*`、`foothold_foot_velocity` 均已记录。
- GPU 集成测试：40 个环境、每环境 400 步采样、200 次预测器更新，再测试 BPTT、预热、日志、保存和恢复。最终一次的留出位置误差从 **26.40 cm 降到 6.46 cm**；另一次未导出测试为 25.88 → 4.79 cm。不同小批次/采样得到的差异说明仍需长期验证。200 次更新尚未达到正式启用门槛，正常引导比例保持 0。
- 播放可视化（2026-11-03 检查）：`model_300000.pt` + `supermimic_state_300000.pt`，`--use-onnx True --viewer none --max-steps 3 --foothold-viz True --terrain-seed 0` 正常启动，恢复 150000 次更新的 328 维预测器；首帧预测左右脚与真实脚底中心相差 2-3 cm，σ 为下界 1.5 cm，想象支撑 0.97-0.99。同一预测在真实 `MujocoNativeDebugVisualizer` 上绘制出 6 个 geom（每脚 1 矩形 + 1 圆盘 + 1 球），站立（双支撑）时按设计不画箭头。这只是可视化通路与数值合理性的检查，不是落脚精度或策略改进的评估。
- 测试专门在临时模型上强制打开引导，确认完整梯度通路；**1024 批次 × 32 步** BPTT 梯度有限，测试进程峰值显存 **5.55 GiB**。这不包含正式 1024 环境、800 步大型 replay 的全部占用。
- 旧模型迁移后真实摩擦标准差 **0.3941**，最终测试初始世界模型 8 步归一化误差 **0.873**。新接触分布和摩擦分布仍需要预热适应，不能跳过预热直接追求奖励。
- 预热期间 actor 和深度编码器参数不变；预测器训练不改变 actor，actor 更新不改变预测器；保存恢复保留更新计数，恢复后必须重新通过留出验证。
- ONNX 深度编码器与 actor 的联合输出，对 FP32 PyTorch CPU 的最大绝对误差 **1.82×10⁻⁶**。与训练环境启用 TF32 的 CUDA 输出差异为 **6.14×10⁻⁴**。上游导出器尝试降级到 opset 12 会打印非致命转换错误，最终保留 opset 18，ONNX Runtime 推理检查通过。
- 现有 `test_standing_command.py` 中两个检查通过，一个旧断言仍要求静站比例 0.05，而任务开始前用户配置已为 0.10；未修改该无关断言。全工作区 diff 检查还发现用户原有训练历史文档的空白问题，本次修改文件的 diff 检查通过。

上述 GPU 测试只用临时模型，不是完成训练的部署候选。基线真实落脚支撑率等测量是在新随机化和短回合下采集，也不是新策略相对旧策略提升的对照实验。

复现：

```bash
.venv/bin/python validation/supermimic/test_foothold.py
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.check_foothold_training \
  --checkpoint logs/instinct_rl/g1_parkour_supermimic/2026-10-31_22-28-22_supermimic/model_150000.pt \
  --output /tmp/g1_foothold_check_new --export --full-policy-batch 1024
```

## 稳定性证据的边界

落脚预测和动作平滑都只是训练约束。“不抖”还取决于控制时序、动作比例、关节映射、相机处理、PD 参数、摩擦与接触模型。原先 sim2sim 深度近距离命中规则已在 `g1_sim2sim_idle_fix_20261031.md` 单独记录；本次继续沿用相同深度接口，不通过修改相机观测掩盖动作问题。

完整训练后应对比相同种子和指令下的下台阶完成率、真实落脚支撑率、受命令停滞比例、静站漂移、目标关节一阶/二阶变化及力矩饱和；再检查 `g1_ctrl` 的真实控制周期与图像时间戳。真机需要先低速、低台阶、受保护条件下取得 IMU、关节位置/速度、目标位置和力矩日志，才能判断振动是否改善。当前没有真机数据，不能承诺实机无抖动。
