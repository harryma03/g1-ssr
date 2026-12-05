# train_stairs 训练任务审计：AMP、台阶课程与 SuperMimic 想象训练

审计日期：2026-11-10。审计对象：`/home/aimech/Project/unitree/staris-mj` 当前工作区，Git HEAD 为 `f3698bc`，包含尚未提交的 stairs 新任务文件。

对应入口：

```bash
cd /home/aimech/Project/unitree/staris-mj
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_stairs
```

本次仅审查源码、配置、69 个动作文件的元数据，运行 CPU 配置/采样检查、地形生成检查及小型反例验证；没有修改训练代码、奖励系数、数据集或已有设计文档，没有启动训练。这里的“真实 rollout”指 MuJoCo 物理仿真产生的轨迹，不是实体机器人实验。

## 1. 结论

**当前实现具备“通过可微世界模型，在想象轨迹中优化上下台阶策略”的计算路径；但任务尚未完整实现所描述的训练约束，也没有足够证据证明这套默认配置可以稳定学会上下台阶。**

需要优先处理的并非 AMP 权重大小，而是以下结构问题：

1. **35% 上阶 / 35% 下阶 / 30% 原始动作只在 YAML 的全局权重中成立，没有在实际训练采样中成立。** 地形初始分配近似各占三分之一，后续又按回报动态改变；分组采样后，组预算会被归一化消掉。
2. **参考动作在环境端分组，判别器和想象奖励没有按地形分组。** 当前是一个无地形条件的共享 AMP 判别器，因此不能严格保证“平地动作只影响平地训练”。
3. **新任务意外改变了动作预处理和时间采样。** 原任务随机从动作中段开始，新任务每次从片头开始；约 379.62 秒的原始动作在最长 20 秒的 episode 内只能覆盖开头附近。自检的实际 AMP 加载分支使用了另一套手工补齐的配置，未覆盖这个差异。
4. **课程升级不要求真正通过台阶，而且换地形后会沿用难度和旧速度范围。** 可以出现“站在阶前但升级”，也可以把平地上的等级直接带到楼梯。

因此，建议先修正训练语义与验证口径，再进行长时间训练。仅增加训练时长、调大 AMP 或提高台阶高度，无法消除上述问题。

## 2. 与需求逐项核对

| 需求 | 本次核查结果 | 判断 |
|---|---|---|
| 35% 上阶 AMP、35% 下阶 AMP、30% 原始 AMP | YAML 权重正确；真实环境/参考帧/判别器样本比例没有闭环约束 | 部分实现 |
| 原始 NPZ 仅用于平地 | 正常配置下，参考动作分配按地形组限制；共享判别器仍将三组混合学习 | 数据分配实现，优化隔离未实现 |
| 只有平地、上阶、下阶三种地形 | 实际生成 10×3 地形，三列类型正确 | 实现 |
| 上阶 AMP 对应上阶场地，下阶 AMP 对应下阶场地 | 分组映射、重置顺序和生成方向正确 | 类型对应实现 |
| 最简单的场地与 AMP 对应 | 最低台阶配置为高 0.13 m、深 0.20 m；缺少可复核的逐片段支撑脚—地形拟合证据 | 合理候选，尚未证明精确匹配 |
| 最难的场地是 AMP 没有的场地 | 最高台阶高 0.20 m，但目前主要只改变高度；没有独立几何留出集 | 课程扩展实现，“未见场地”证明不足 |
| SuperMimic 在想象中学习上下台阶 | Actor 经世界模型状态、接触预测、解析奖励和 AMP 奖励反传 | 路径存在，可靠性待物理仿真验证 |
| 默认任务包含落点预测指导 | `foothold_min_level=0`，但 `foothold_enabled=False` | 默认未启用 |

“原始动作只用于平地”需要明确两个层次：**只在平地环境加载该参考文件**，当前基本满足；**原始动作不通过共享风格目标指导楼梯策略**，当前不满足。不能把两者混为同一项验收。

## 3. SuperMimic 到底能不能在“想象”里训练台阶？

### 3.1 可以优化，但想象需要物理数据支撑

SuperMimic 原论文的基本做法是用刚体仿真状态转移拟合世界模型，再通过短时想象 rollout 的时间反向传播更新策略；并不是只提供参考动作，就能自动得到可靠的接触动力学。[原论文](https://arxiv.org/abs/2610.28480)

本项目 stairs 任务复用的是 `ParkourSuperMimicRunner`，当前路径为：

```mermaid
flowchart TD
    A[策略在 MuJoCo 三类地形上执行] --> B[状态、动作、接触、深度进入回放缓冲]
    B --> C[监督拟合世界模型]
    B --> D[抽取想象起点]
    C --> E[策略与世界模型循环展开 32 步]
    D --> E
    E --> F[解析任务奖励、AMP、可选落点奖励]
    F --> G[沿想象轨迹反向传播更新策略]
    G --> A
    H[按地形分配的 AMP 参考窗口] --> I[共享无条件判别器]
    B --> I
    I --> F
```

Actor 更新时冻结世界模型和判别器的**参数**，并没有切断奖励对想象状态、状态对动作的梯度，因此并非“只有世界模型在训练，策略学不到台阶”。世界模型还能读取地形高度扫描；它不是完全不知道台阶形状。

但需要区分三件事：

| 模块 | 当前学习的内容 | 不能由它单独保证的事情 |
|---|---|---|
| 世界模型 | 从实际执行的状态—动作转移学习动力学、接触和视觉潜变量变化 | AMP 文件没有控制动作、接触力标签，不能替代台阶交互数据 |
| AMP 判别器 | 判断动作窗口是否像参考动作分布 | 不直接证明脚踩在正确踏面、不穿透、不跌落，也不保证连续交替迈阶 |
| Actor 的想象更新 | 沿模型预测优化任务、风格和可选落点目标 | 模型预测的高回报不等于物理仿真中的高通过率 |

如果真实采样主要是台阶前站立、碎步和碰撞，世界模型最可靠的区域也会集中在那里。它可能产生“看起来可以上阶”的外推，但必须通过新的物理 rollout 验证。**AMP 提供动作偏好，地形提供几何，真实仿真提供动力学，三者不能互相替代。**

源码依据：[任务注册](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/__init__.py:13)、[世界模型更新](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/runner.py:385)、[想象展开](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/runner.py:477)、[Actor 更新](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/runner.py:502)。

### 3.2 当前需要重点验证的模型风险

实际配置为 `wm_window=8`、`horizon=32`，控制步长为 0.02 秒，即以约 0.16 秒的训练窗口监督模型，却在约 0.64 秒的策略想象中使用它。这不构成算法错误，但越过阶沿、单脚支撑、落地承重时的多步误差必须单独验证，不能只看一步 MSE 或整体模型损失。

想象中的脚接触是 sigmoid 概率，腾空/接触计时器使用软递推：

```text
air_next     = (air + dt) × (1 − contact_probability)
contact_next = (contact_time + dt) × contact_probability
```

当概率长期处于中间值时，“有一点接触、也有一点腾空”只是可导近似，不是真实支撑状态。它可能影响腾空、滑移和落点奖励的解释。应同时验证接触发生时间、接触持续时间、脚底支撑位置以及状态误差，而不是仅验证接触分类平均准确率。

源码依据：[想象单步与视觉潜变量](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/runner.py:246)、[软接触计时器](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/mdp.py:275)。当前视觉潜变量送入 Actor 前使用 `detach()`，因此也不能把“有深度输入”等同于“视觉表示直接被通阶奖励端到端优化”。这属于表示充分性风险，并非据此判定视觉输入无效。

## 4. 已确认的不合理之处

### 4.1 全局 AMP 比例写对了，但训练中比例失效

69 个文件的组成与 YAML 权重如下：

| 分组 | 文件数 | 组内每文件权重 | 组权重总和 |
|---|---:|---:|---:|
| 原始动作 / flat | 1 | 0.30 | 0.30 |
| up | 24 | 0.35 / 24 | 0.35 |
| down | 44 | 0.35 / 44 | 0.35 |

但约束到某一地形组后，实际采样为：

```text
P(file | terrain_group) = file_weight / sum(weights_in_this_group)
```

例如 up 组每个文件最终都是 `1/24`，而不是保留“总共 35% 的训练预算”。全局参考帧比例随后取决于环境在各地形上的时间占比。

进一步检查发现：

- 自定义 `TerrainImporter.configure_env_origins()` 没有把列比例传给 mjlab 基类，后者回退到等量分列。对默认 2048 个环境实际调用该方法，得到 `[683, 683, 682]`，不是 `[约614, 约717, 约717]`。
- 每次 reset 又启用 `TerrainReturnSampler`，采用 `0.5 × 均匀 + 0.4 × 难例 + 0.1 × 历史`，没有 30/35/35 配额。实测初始概率为 `[1/3, 1/3, 1/3]`；构造三组回报 `[100, 10, 100]` 后得到约 `[0.20, 0.60, 0.20]`。
- reset 概率、环境时间占比、有效参考窗口比例和判别器 loss 权重是不同统计口径；episode 长度不同还会使它们继续分离。

**修正方向：** 明确 35/35/30 是“有效 AMP 窗口预算”还是“各组 loss 的系数”。推荐让判别器按组抽取合法窗口并显式控制预算，Actor 的分组风格目标使用明确的组权重；物理交互可以另设难例采样，但要记录并区分这两个分布。若还要求环境数量严格固定，就另行固定地形配额，不再让当前跨组回报采样器覆盖它。

源码依据：[分组归一化](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/motion_group.py:156)、[自定义地形入口](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/terrains/terrain_importer.py:835)、[mjlab 分列实现](/home/aimech/Project/unitree/mjlab/src/mjlab/terrains/terrain_entity.py:325)、[回报采样](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mdp/curriculums.py:119)。

### 4.2 “按地形采参考”没有传递到 AMP 的优化目标

环境重置时会把 flat/up/down 映射到对应文件组，这部分有效。但 `style_update()` 从所有环境随机抽策略窗口，再独立从全局 `amp_ref` 抽参考窗口，交给同一个判别器。判别器输入只有身体状态历史，没有 terrain group、台阶几何或通过任务信息。

因此，它拟合的是混合分布：

```text
p_reference(window) = Σ group_probability × p_reference(window | group)
```

Actor 在上阶环境中也使用这个混合分布的分数。即使楼梯参考在上阶环境中采集得完全正确，也没有得到 `D_up(window)` 或 `D(window, up)`。这使平地步态成为楼梯想象中的一种可接受风格，削弱了“必须采用上阶步态”的约束。注意，这是**允许混合风格被接受的结构风险**，不等于已经测得策略必然选择平地风格。

**修正方向：** 可以保留 Actor、MoE 和深度编码器，增加条件判别器，或使用三个按组路由的辅助判别器。参考正样本、策略负样本和 Actor 的风格奖励应使用一致的 group；group 应随回放样本保存，不能回查一个已经换过地形的 env 当前类型。

仅让参考和策略使用同一 env 编号，或只调整 YAML 权重，无法使无条件判别器变为条件判别器。如果“任何网络结构都不允许改”也是设计硬约束，就必须承认当前只能保证数据分配，不能宣称实现严格的风格优化隔离；本报告没有执行任何结构修改。

源码依据：[全局 AMP 更新](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/runner.py:448)、[AMP 状态特征](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/mdp.py:255)、[单一判别器及其损失](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/style.py:19)。

### 4.3 动作配置继承不完整，长动作覆盖受到严重限制

stairs 使用的 `TerrainGroupedAmassMotionCfg` 继承通用配置；创建时只指定了目录和选择表，没有保留 parkour 专用配置的若干关键字段。运行时对比结果如下：

| 字段 | 原 parkour 配置 | 实际 stairs 配置 | 影响 |
|---|---|---|---|
| `motion_start_from_middle_range` | `[0.0, 0.9]` | `(0.0, 0.0)` | 每次从片头开始，失去时间覆盖 |
| `motion_interpolate_func` | `motion_interpolate_bilinear` | `None` | 120 Hz 楼梯动作不再先重采样到 50 Hz |
| `ensure_link_below_zero_ground` | `False` | `True` | 初始化参考状态的高度处理发生变化；当前不是首要风格问题 |

本次直接读取 NPZ 得到：

| 数据 | 帧率 | 按 `(帧数−1)/fps` 计算的单文件时长 |
|---|---:|---:|
| 原始 parkour 文件 | 50 Hz | 379.62 s |
| 24 个 up 文件 | 120 Hz | 3.242～6.275 s |
| 44 个 down 文件 | 120 Hz | 2.858～6.142 s |

当前 episode 上限为 20 秒，参考时间在环境 reset 时回到零。因此，原始文件基本只有开头约 20 秒进入参考采样，而不是均匀使用这 379.62 秒；较早失败时覆盖更少。**30% 的“文件权重”不等于 30% 的完整原始数据内容参与学习。**

不插值不会把 120 Hz 动作错误地当成 50 Hz 播放：读取仍使用文件帧率换算时间。但是 50 Hz 观察时会对 120 Hz 源帧取整数索引，出现交替跨 2/3 帧的采样间隔，同时速度来自源帧差分。这改变了参考窗口与策略窗口的统计一致性，需要恢复一致处理或做明确对照，不能宣称只改变了地形和组比例。

**自检盲点：** `check_stairs_task.py --amp` 自己创建配置并手工设置随机起始时间、插值等字段，与真实环境工厂创建的配置不一致。即使该分支通过，也不能证明运行中的动作预处理正确。

源码依据：[真实 motion cfg 构造](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/g1_stairs_env_cfg.py:109)、[原任务专用默认值](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:98)、[通用默认值](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/motion_reference/motion_files/amass_motion_cfg.py:15)、[采样与取整](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/motion_reference/motion_files/amass_motion.py:267)、[自检另建配置](/home/aimech/Project/unitree/staris-mj/scripts/stairs/check_stairs_task.py:440)。

### 4.4 短动作自动换片，AMP 历史可能跨越不连续片段

当前 `dataset_exhausted` 使用 `reset_without_notice=True`：动作播放结束时只重置 motion reference，不把这次换片作为环境终止。参考动作组会保留，但 AMP 的 10 帧观察历史并没有在这一分支同步清空。

这意味着约 3～6 秒的楼梯短动作在存活较长的 episode 中换片后，历史窗口可能拼接“上一动作末尾 + 下一动作开头”，形成数据集中不存在的过渡。其发生频率取决于存活时间，尚未在实际训练中统计；但当前代码没有完整窗口的 motion ID / 时间连续性校验。

**修正方向：** 最直接的办法是从动作库独立抽取同一文件内连续、有效的 10 帧窗口，并附带 group 和 motion ID。这样也能同时解决长动作开头偏置、组预算和跨片拼接问题。若保留在线参考观察历史，换片后应重建历史，并屏蔽历史尚未完整的窗口。

源码依据：[dataset_exhausted 配置](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:992)、[静默重置实现](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/envs/mdp/terminations/general.py:18)、[参考观察历史](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:665)、[参考 FIFO 写入](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/runner.py:346)。

### 4.5 地形换了，速度范围仍可能沿用上一类地形

`assign_velocity_ranges()` 在命令初始化时生成每环境的速度范围。`reset_terrain_type` 修改地形类型后，新的参考动作组会刷新、目标位置会刷新，但训练 reset 路径没有再次刷新速度范围。

用真实方法进行 CPU 反例验证：初始 flat 环境得到 `[0.15, 1.0]`，改成 stairs 后仍保留这一范围；显式调用刷新方法才变成预期 `[0.20, 0.55]`。反过来，stairs→flat 也会继续沿用楼梯范围。

因此，现有文档中“楼梯已被限制在 0.20～0.55 m/s”的描述不适用于全部训练环境。这里没有沿用旧任务的“stand 地形导致楼梯零速度”判断：新任务已去掉该类地形，当前问题是**速度范围缓存过期**；另外仍保留了 10% 随机站立命令。

源码依据：[范围分配](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mdp/commands/pose_velocity_command.py:120)、[重采命令](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mdp/commands/pose_velocity_command.py:212)、[地形切换](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mdp/curriculums.py:160)。

### 4.6 课程可奖励“停住但没摔”，并把平地等级转移到楼梯

升级依据是 episode 内的速度跟踪指数，而不是踏上几级、完成多大高度变化或到达目标平台。当前指数标准差为 0.5，线速度升级阈值为 0.5，降级阈值为 0.25；角速度升级阈值为 0。

考虑“朝向正确、没有侧向速度、命令稳定、原地站满 20 秒”的反例：

```text
tracking_score = exp(−command_speed² / 0.5²)
```

| 前进命令 | 实际前进速度 | 跟踪分数 | 是否超过线速度升级阈值 |
|---:|---:|---:|---|
| 0.20 m/s | 0 | 0.852 | 是 |
| 0.30 m/s | 0 | 0.698 | 是 |
| 0.40 m/s | 0 | 0.527 | 是 |
| 0.55 m/s | 0 | 0.298 | 否，但仍未低于降级阈值 |

边界是约 0.416 m/s。这是确定的数学反例，不是实际失败率；短 episode 的累计值会更低，不能将此表套用于所有跌倒轨迹。但它足以证明当前课程不能以升级作为“已会爬阶”的证据。10% 站立命令也不适合直接参与通阶升级。

还有两个独立问题：

- `max_init_terrain_level=2` 实际会抽取 **0、1、2 三个等级**，不是已有注释说的“最低两个等级”，也不是只从与 AMP 对应的 level 0 开始。
- reset 时先更新当前等级，再重新抽地形类型，并保留同一等级。因此平地获得的高等级可以直接转移给未掌握的上阶或下阶；三类能力没有独立的进度记忆。

**修正方向：** 上阶、下阶各自维护课程，升级至少要求有效前进命令下的连续有效落脚、方向正确的高度进展和到达平台；站立任务单独统计。换类型时恢复该类型已有能力等级，不能沿用平地等级。速度跟踪用于辅助评价，不能单独作为通阶证明。

源码依据：[当前阈值](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:963)、[累计指标](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mdp/commands/pose_velocity_command.py:189)、[升级判断](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mdp/curriculums.py:15)。已有设计说明中关于“命令 0.8、实际 0.4 导致降级”的论证也应修正：仅按当前指数计算为 `exp(−0.4²/0.5²)=0.527`，并不触发该降级条件。

## 5. 地形与奖励设计的进一步风险

### 5.1 地形方向正确，但“参考场地”和“未见场地”证据不完整

本次实际生成默认 10×3 场地，10 项地图检查全部通过：flat 列保持平面、目标平台可找到、上阶向外升高、下阶向外降低。最低/最高等级从出生点到目标平台的高差分别为 `±1.17 m` 和 `±1.80 m`。

因此，不能把失败简单归因于“上下阶方向弄反了”。但也不能由此证明最低场地与动作数据严格一致：NPZ 只有姿态、关节、根位置和帧率等信息，没有原始地形网格和接触标注。已有文档给出 13 cm 高、18～19 cm 深的测量描述，本次没有复算该支撑脚拟合流程；仓库中的自检只是断言配置常数等于 0.13、最高值大于最低值，没有验证“匹配 AMP”或“AMP 从未出现过”。

应保存逐片段的支撑脚检测、拟合高度/深度分布、鞋底穿透与支撑误差，并明确允许的几何容差。将估计的 0.18～0.19 m 深度变成 0.20 m，可以是工程近似，但不宜称为完全相同。

同时，13 cm 高 / 20 cm 深的第一档并非对随机初始策略自然容易。**与熟练示范匹配，不等于对初学策略容易。** 若必须让正式课程 level 0 就是参考台阶，可以在正式课程前做平地预训练、单级过渡训练，或采用经过无穿透验证的参考支撑状态初始化；不要悄悄将一个更低的台阶重新命名为“AMP 原场地”。

困难课程目前主要改变高度，踏面深度固定；“比参考更高”只代表某一维度变化，不能代表复杂布局泛化。可在 up/down 两类内部增加经过验证的深度、级数、平台长度、轻微不均匀高度组合，并保留完全独立的评估布局；仍然只有三种大类地形。

另外，play 默认只有 4 行，train 有 10 行。同一非端点 level 编号不代表相同几何，评估应记录实际 rise/tread，或统一地形配置。

源码依据：[楼梯参数与课程](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/stairs_env_cfg.py:81)、[play 行数](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/stairs_env_cfg.py:190)、[地图检查](/home/aimech/Project/unitree/staris-mj/scripts/stairs/check_stairs_task.py:491)。

### 5.2 默认没有落点预测；启用也不能代替学会台阶动力学

实际解析默认配置：

```text
foothold_enabled     = False
foothold_min_level   = 0
heightmap_resolution = 0.05
num_envs             = 2048
max_iterations       = 320000
```

`foothold_min_level=0` 只是启用之后的等级门槛，不是启用开关。若方案明确需要落点预测，现有入口的相关参数是：

```bash
--agent.foothold-enabled True --agent.heightmap-resolution 0.025
```

仅打开前一个参数会与当前 0.05 m 高度图默认值冲突，落点模块要求分辨率不大于 0.025 m。这里仅列出参数含义，没有启动该配置，也不将“开启落点预测”视为已修复所有问题。

当前可选落点奖励中的 `rise = clamp(h_land − h_now, 0, max)` 只奖励向上变化，不对下阶提供对称的进展指导。若启用它，应分别检查上阶和下阶的行为；下阶需要可控的向下落脚、稳定承重和落地冲击约束，不能简单把负高度变化也无上限地奖励成“下得越多越好”。

源码依据：[默认关闭](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/config.py:21)、[创建门控](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/runner.py:139)、[分辨率检查](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/foothold.py:149)、[向上落点项](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/foothold.py:338)。

### 5.3 原奖励可以支持稳定，但不足以保证“主动迈阶、交替通阶”

| 当前机制 | 对上下台阶的潜在影响 | 审计建议 |
|---|---|---|
| 速度跟踪指数 + `is_alive=3.0` | 在低速命令下，停住也能得到部分正回报；存活与通阶并非同一目标 | 保留必要稳定性，增加真正的方向进展和完成度判断 |
| `dont_wait` 仅在命令大于 0.3 时启用 | 楼梯命令区间包含 0.20～0.30；解析版在零速附近还有 clamp 饱和区 | 审查奖励对动作的梯度，不只看惩罚数值；需要从零速到前进的有效学习信号 |
| `feet_air_time=2.5` | 鼓励单脚支撑/腾空时长，不等价于左右交替踩到下一阶 | 单独记录有效交替落脚、踏面支撑和净进展，防止原地抬脚刷分 |
| 姿态、冲击、能量等惩罚 | 可提高稳定性，也可能在早期抑制尝试 | 按起步、跨沿、落地阶段比较成功与停滞轨迹，不建议整组直接删除 |
| `swing_clearance` | 有上阶抬脚信号，但初始低脚位可能几乎没有梯度；下阶方向门控为零 | 调整过程目标的可达性，分别设计上阶与下阶的阶段信号 |

`swing_clearance` 的一个数值反例：取单只摆动脚、前方已有 13 cm 台阶、脚底还在下层平面、`delta=0.03`、`tau=0.012`、权重 2、`dt=0.02`，则：

```text
每步奖励 ≈ 2 × 0.02 × sigmoid((−0.13−0.03)/0.012)
         ≈ 6.48e−8
对脚底高度的局部导数 ≈ 5.40e−6 / m
```

20 cm 阶高下该导数约降到 `1.58e−8 / m`。这是奖励局部公式的计算结果，**不是完整 Actor 梯度的实测值**；其他奖励和动力学仍会贡献梯度。但它说明“已经加了抬脚奖励”不代表随机策略从低脚位就能获得足够的起步信号。应考虑有界的抬脚过程进展、与阶沿距离相关的目标净空，以及落脚后才结算的有效进展，避免重复抬脚不前进。

此外，默认出生平台宽 2.5 m，机器人先走一段平地才到第一阶。楼梯环境标签并不等于当前已经处于爬阶阶段。即使实现了条件 AMP，也应区分接近台阶、进入台阶、连续上下阶和离开台阶，合理使用对应楼梯片段中的 start/loop/stop；否则会把爬阶姿态提前强加到平台上。

源码依据：[任务奖励配置](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:738)、[解析停滞与腾空项](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/mdp.py:330)、[抬脚函数](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/supermimic/parkour/mdp.py:412)。当前 AMP 已乘 `dt`，最大名义风格奖励为 `7.5×0.02=0.15/步`，不应再将旧版本可能存在的时间尺度问题当成本任务的现存结论。

## 6. 建议按四组工作推进

以下是后续实现建议，本次没有执行。优先级按对结论可信度的影响排列。

### 方法一：使 AMP 的数据、分组和损失形成一致约束

恢复明确的动作预处理配置；按组从原始动作库抽取完整连续窗口，覆盖完整时间轴，排除跨片拼接；在有效窗口或 loss 层落实 35/35/30。再通过条件判别器或分组辅助判别器，把相同组信息传到 Actor 想象奖励。

验收：原始长动作各时间区间均可被采到；组外引用与跨片窗口为零；比例在声明的统计口径下符合配额；改变某组参考数据时，不会直接被路由到另一组的风格奖励。共享 Actor 仍可能通过共享参数产生间接迁移，不应承诺梯度完全互不影响。

### 方法二：让课程表示“真的会走该地形”

修复换地形后的命令范围刷新；上阶与下阶分别保存能力等级；站立 episode 不触发通阶升级。以真实有效落脚、台阶方向上的高度/距离进展、到达平台和失败率共同决定课程，速度指数只作为辅助。

参考几何应有可复核的支撑脚拟合报告；将“参考台阶课程”和“进入该课程前的基础训练”分开。困难布局需要明确参数范围和独立留出集，不能只用“比 0.13 大”定义未见任务。

验收：原地站立与原地交替抬脚均不能升级；平地晋级不能把楼梯等级带高；切换类型后命令、参考组、出生位置和课程状态一致。

### 方法三：先验证世界模型的台阶接触，再扩展想象训练

在真实回放中提高接近第一阶、脚尖碰沿、有效单脚支撑、成功落地、受控下阶的覆盖，保留失败样本。先检查短想象，再依据留出误差和实测通过率决定是否延长 horizon，避免只增加想象长度。

从相同起点、相同动作序列对比 MuJoCo 与世界模型的 1/8/16/32 步预测；分别统计 up/down、课程等级、接触阶段。新增或调整 AMP 后，还应验证想象中选出的动作改善是否在仿真中兑现。只看世界模型整体损失降低，不足以验收。

验收：在未参与模型拟合的轨迹上，脚底高度、落脚位置、接触时刻和身体速度误差可接受；没有“想象中穿过阶沿但获得高奖励”的系统性情况；相同 checkpoint 的真实通过率随优化提高。误差阈值须依据踏面可用支撑裕度事先确定，不能训练后挑阈值。

### 方法四：按上阶/下阶阶段修正奖励，并验证类人交替

在前述数据与课程问题解决后，再逐项调整奖励：上阶关注摆动抬脚、越沿、踏面稳定承重和身体跟进；下阶关注受控下降、落脚支撑和减小冲击。对低速停滞提供可导、不会鼓励冲撞的进展信号；将交替性与有效落脚绑定，不能奖励空踩或原地换脚。

如果使用落点预测，明确启用参数，验证头部精度后再逐步增加其权重，分别处理上下阶方向。保留姿态与能耗约束作为稳定性来源，通过对照判断是否需要降低某项权重；不建议一次性删除全部惩罚或把 AMP 放大到主导全部目标。

验收：除了通过率，还报告左右有效落脚交替率、重复踏同一级比例、脚尖撞沿次数、脚底滑移、落地冲击、机身姿态，以及零速度站立表现。视频观感与定量指标应来自同一 checkpoint、同一地图和同一命令。

## 7. 长时间训练前的验收清单

| 层次 | 最少检查 | 失败时意味着什么 |
|---|---|---|
| 实际配置 | 从 `TrainConfig.from_task()` 路径导出最终 cfg；检查 motion 参数、默认落点开关及数据目录 | 自检或文档检查的不是将要执行的任务 |
| AMP 数据 | 按组/文件/时间区间统计有效窗口；检查 motion ID 连续性 | 权重正确仍可能覆盖错误内容 |
| 分组目标 | 判别器输入或路由中存在组信息，想象奖励使用相同组 | 环境配对没有进入优化约束 |
| reset 一致性 | 改变类型后核对 command ranges、reference group、origin、level | 任务标签与实际训练条件错位 |
| 课程 | 站立、碎步、失败、成功通阶的可控反例 | 等级增长不能解释为能力增长 |
| 模型预测 | 按方向与接触阶段验证 1/8/16/32 步 | 平均 MSE 掩盖阶沿接触错误 |
| 真实行为 | 固定地图、命令与随机种子，分别评估上阶/下阶通过率和交替性 | 想象高回报可能未迁移到仿真 |
| 泛化 | 与参考拟合场地分离的固定留出布局；记录实际 rise/tread | 不能支持“走过 AMP 未见场地”的结论 |

建议先做当前配置的可复现基线，再依次比较方法一、方法二、方法三、方法四的增量版本，保持训练预算与评估条件一致。不要同时改多个奖励后，仅凭总回报变高判断改进。

## 8. 本次验证记录与边界

- 原有默认自检：**66 项通过，0 项失败**。验证了配置、文件组和模拟 reset 配对，不证明条件 AMP、真实比例或通阶能力。
- 实际地形生成检查：**10 项通过，0 项失败**。确认地形方向、平面和目标平台；未执行物理机器人 rollout。
- 运行时配置对比：确认落点预测默认关闭、2048 环境、8 步模型窗口/32 步想象、新旧 motion 配置差异。
- 69 个 NPZ 元数据检查：文件数与帧率如前文；上阶片段根高度净变化均为正，下阶均为负。这只是方向一致性证据，不是逐阶高度与支撑可行性证明。
- CPU 反例：确认实际分列 `[683,683,682]`、回报采样比例可偏离目标、速度范围不会随 terrain type 自动更新、静止可满足课程升级的数值条件。

检查使用已有的 `/home/aimech/Project/unitree/InstinctMJ/.venv/bin/python`，通过 `PYTHONPATH=/home/aimech/Project/unitree/staris-mj/src` 显式导入本次仓库源码，并验证导入路径。当前检查到的 `staris-mj` 目录没有 `.venv/bin/python`，也没有训练日志目录；因此用户所列命令还存在本地解释器准备问题，不能据此声称训练已经启动。检查环境仅检测到 CPU，未进行 GPU 端到端验证；这不等于用户机器没有 GPU。

可复核的现有检查入口为：

```bash
cd /home/aimech/Project/unitree/staris-mj
MUJOCO_GL=egl MPLCONFIGDIR=/tmp/staris_mpl PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=/home/aimech/Project/unitree/staris-mj/src \
/home/aimech/Project/unitree/InstinctMJ/.venv/bin/python -B \
scripts/stairs/check_stairs_task.py --terrain
```

本报告中的反例和源码问题足以否定“所有需求已经实现”的强表述，但不能据此断言 SuperMimic 不可能学会上下台阶。是否达到稳定、交替、类人的真实通阶能力，仍需在修正后的实际训练与独立评估中证明。
