# `Instinct-stairs-Teleop-SuperMimic-G1-V0` — 设计说明

把 staris-mj 的 parkour SuperMimic 训练任务重构成**纯台阶任务**：只有平地 / 上台阶 / 下台阶三种地形，
AMP 参考动作按 **35% 上台阶 + 35% 下台阶 + 30% 原始平地 parkour** 混合，且每个机器人的参考动作只能来自
它脚下那种地形。训练网络、观测、奖励、终止、域随机化、SSH 落脚头、SuperMimic 超参全部原样继承。

> 本任务是在**不修改 InstinctMJ** 的前提下做的：改动只落在 `staris-mj` 里，并且 parkour 任务
> （`Instinct-Parkour-*`）保持注册、行为不变（`scripts/stairs/check_stairs_task.py` 里有回归断言）。

---

## 1. 需求 → 实现对照

| 需求 | 实现 | 位置 |
|---|---|---|
| 35% 上台阶 AMP / 35% 下台阶 AMP / 30% 原始 npz AMP | 选择表 `stairs_amp_selection.yaml`：flat 0.30（1 个文件）/ up 0.35（24 个）/ down 0.35（44 个），每组预算均分到组内文件 | `assets/motion_reference/stairs_amp_selection.yaml`、`scripts/stairs/build_amp_selection.py` |
| 构建上台阶 AMP 合适的场地 | `PerlinInvertedPyramidStairsTerrainCfg`：中心平台最低，向外每级 +0.13 m（level 0），踏面 0.20 m | `tasks/stairs/config/stairs_env_cfg.py` |
| 构建下台阶 AMP 合适的场地 | `PerlinPyramidStairsTerrainCfg`：中心平台最高，向外每级 −0.13 m | 同上 |
| 原始 npz 的 AMP **只用平地**训练 | ①`flat` 列的比例 = 0.30，与 flat 动作预算一致；②按地形列分组采样，flat 动作只可能落到平地列上 | `mdp/motion_group.py`、`mdp/events.py` |
| 地形只有 3 种 + 上下台阶课程学习 | `curriculum=True`（一列一种地形，行=难度）；level 0 = AMP 台阶几何，顶层 = AMP 里不存在的台阶 | `stairs_env_cfg.py` |
| 最简 = AMP 对应场地；难 = AMP 没有的场地 | riser 从 **0.13 m**（实测 AMP）线性升到 **0.20 m**（AMP 里不存在，45°），踏面固定 0.20 m | 同上（`step_height_range=(0.13, 0.20)`） |
| 删除原任务其它地形 | 10 列地形整体替换成 3 列；`velocity_ranges`、随机速度地形随之收敛到这 3 列 | `stairs_env_cfg.py`、`g1_stairs_env_cfg.py` |
| 训练网络不允许修改 | 环境 cfg 由 parkour 工厂派生，agent cfg 继承 `G1ParkourSuperMimicRunnerCfg`；自检脚本逐字段断言网络一致 | `g1_stairs_env_cfg.py`、`config/g1/rl_cfg.py` |
| 不允许影响 InstinctMJ 的训练 | 只改 `staris-mj`；没有改任何共享运动/训练模块（只新增子类）；parkour 任务与其 AMP 表保持原样 | 全部新增文件 |

---

## 2. 关键测量（这些数字决定了所有默认值）

### 2.1 AMP 台阶的几何：rise ≈ 0.13 m，tread ≈ 0.18–0.19 m

对 `assets/motion_reference/stairs/*.npz`（68 条，120 fps，只有 `base_pos_w` / `base_quat_w` /
`joint_pos`）做两种独立测量：

1. **基座高度平台**：把 base z 平滑后找出静止平台（\(|\dot z|\) 低于 25 分位），相邻平台的高差与
   前进方向上的间距即 rise / tread。
2. **足端 FK**：用 `assets/resources/unitree_g1/xml/g1_29dof_torsobase_popsicle.xml` 逐帧 FK
   出 `*_ankle_roll_link` 位置，用足端速度做支撑段检测，同一只脚相邻支撑点的高差/水平间距（跨 2 级）。

结果（24 条上台阶 / 44 条下台阶）：

| 量 | 上台阶 | 下台阶 |
|---|---|---|
| 每级 rise（中位数） | **0.13 m** | **0.13 m**（−0.13） |
| 每级 tread（中位数） | **0.17–0.19 m** | **0.18–0.19 m** |
| 水平前进速度（中位数 / 范围） | **0.40 m/s**（0.26–0.53） | **0.38 m/s**（0.19–0.65） |

因此 level 0 取 `step_height = 0.13 m`、`step_width = 0.20 m`（0.18–0.19 在 0.05 m 水平网格上取整），
坡度约 33°。

### 2.2 哪种生成器是“上台阶”

`perlin_pyramid_stairs_terrain` 写的是**同心环形**，高度在**中心平台**取极值；`height_field_to_mesh`
把 spawn origin 放在中心平台，`PoseVelocityCommand` 的目标在 3.7 m 外的平坦边界上。所以机器人总是
**从中心向外走**：

* `inverted=True`（`PerlinInvertedPyramidStairsTerrainCfg`）：中心最低 → 向外升高 = **上台阶**
* `inverted=False`（`PerlinPyramidStairsTerrainCfg`）：中心最高 → 向外降低 = **下台阶**

这一点由实际生成的网格验证（`check_stairs_task.py --terrain`）：

| 列 | level 0 目标相对 spawn | level 9 |
|---|---|---|
| `stairs_up` | **+1.17 m**（爬升） | **+1.80 m** |
| `stairs_down` | **−1.17 m**（下降） | **−1.80 m** |
| `flat` | 0.000 m（网格高度差 0.00e+00） | 0.000 m |

### 2.3 为什么命令速度要从 0.15–0.80 收到 0.20–0.55 m/s

命令范围对齐实测参考速度（0.40 / 0.38 m/s），使跟踪误差 \(\|e\| \le 0.15\) m/s 时
\(\exp(-\|e\|^2/0.5^2) \ge 0.91\)，速度跟踪才有可能稳定达标。平地列保留 parkour 的 0.15–1.0 m/s。

> **修正（审计 §4.6）**：早期文档写“命令 0.8 而实际 0.4 会被反复降级”是**错的**：
> \(\exp(-(0.4)^2/0.5^2)=0.53\) 恰好高于降级阈值 0.25，单靠速度跟踪并不会降级。
> 真正的问题在反方向——**跟踪分数高并不代表爬了台阶**（见 §4 的行程门控）。

---

## 3. AMP 混合与“按地形匹配参考动作”

### 3.1 预算

\[
w_{\text{file}} = \frac{\text{budget}_{\text{group}}}{\#\text{files in group}},\qquad
\sum_{\text{flat}} w = 0.30,\ \sum_{\text{up}} w = 0.35,\ \sum_{\text{down}} w = 0.35
\]

`AmassMotion` 用 `torch.multinomial(self._motion_weights, …)` 逐环境抽一个动作文件，所以
`motion_weights` 是**每文件被选中的概率**（不是帧数加权）。默认：

| 组 | 文件 | 预算 | 每文件权重 |
|---|---|---|---|
| `flat` | 1 | 0.30 | 0.300000 |
| `up` | 24 | 0.35 | 0.014583 |
| `down` | 44 | 0.35 | 0.007955 |

选择表沿用原有 schema（`selected_files` + `motion_weights`）——注意键名不是 `weights`——
**新增**一个键 `motion_groups`（每文件一个组名）。未加这个键时 `AmassMotion` 照常工作，
所以同一份 yaml 对 parkour 代码仍然可读。

**预算到底由谁决定（审计 §4.1 的关键澄清）**

硬性分组之后，组内的归一化会消掉组权重的绝对值——`up` 组每个文件最终都是 `1/24`。所以
`motion_weights` 里的 0.30/0.35/0.35 **只决定组内各文件的相对概率**（这里恰好是组内均匀）；
真正让“35/35/30”在训练中成立的是**环境侧的列配额**：

\[
\text{参考窗口占比}(g) = \frac{\#\text{envs on column } g}{\#\text{envs}} \times 1
= 0.30 / 0.35 / 0.35
\]

因此这条链路有三段、缺一不可：①`assign_terrain_quota` 把环境按 30/35/35 分列 → ②每个环境只用
本列对应的动作组（`TerrainGroupedAmassMotion`）→ ③列终身固定（移除 `reset_terrain_type`）。
只要任一段缺失，实际预算就会偏离 YAML。

### 3.2 按地形列分组采样（“平地动作只在平地训练”）

`TerrainGroupedAmassMotion` 只重写 `_sample_assigned_env_motion_selection`：

先按环境分组把全局权重掩码，再在组内归一化、逆 CDF 采样：

\[
p_f^{(i)} = \frac{w_f\,M_{g_i,f}}{\sum_{f'} w_{f'}\,M_{g_i,f'}},\qquad
M_{g,f} = \mathbb{1}[\text{group}(f) = g]
\]

`-1` 表示该环境不受约束（回到全局 30/35/35）。若某组全部权重为 0，则该行回退到全局分布，不会
出现“从全 0 向量采样”的退化。

### 3.3 为什么要一个 reset 事件

mjlab 的 reset 顺序是：

```
curriculum -> sim.reset -> scene.reset(传感器, 含 motion_reference) -> mode="reset" 事件
```

也就是说**运动参考的重新采样发生在 `reset_terrain_type` 改地形列之前**。如果只在采样时读地形列，
配对会滞后一个 episode。因此新增 `resample_motion_reference`（`mode="reset"`）事件，插在
`reset_terrain_type` 之后、`reset_base` 之前：

1. 读刚选定的 `terrain.terrain_types`；
2. 用 `COLUMN_TO_MOTION_GROUP`（`flat→flat`、`stairs_up→up`、`stairs_down→down`）映射成组；
3. `set_env_motion_group(env_ids, groups)`；
4. 再调一次 `MotionReferenceManager.reset(env_ids)`，让动作、起始时间、原点按正确分组重采样
   （`env_origins` 已被 `reset_terrain_type` 更新）。

`dataset_exhausted` 的静默重采样（`reset_without_notice=True`）也会走同一路径，所以一条 clip 播完后
仍然只会从同一组里换一条，不会“串组”。

---

## 4. 地形与课程

* 每个 cell 8 × 8 m（`horizontal_scale=0.05`、`vertical_scale=0.005`、`slope_threshold=1.0`），
  cell 内 1 m 平坦边界 + 2.5 m 中心平台；`curriculum=True` 时生成器**一列一种地形**（`num_cols`
  被忽略，但 `terrain_out_of_bounds` 会用 `num_cols` 估地图尺寸，所以显式写 3）。
* 环境按 `proportion` 分列：0.30 / 0.35 / 0.35。**这一步必须显式做**：`TerrainImporter.configure_env_origins()`
  调基类时丢掉了比例，mjlab 基类于是回退成**等分**（2048 环境 → 683/683/682）。因此任务里加了
  `assign_terrain_quota`（`mode="startup"`）事件，按比例重写 `terrain_types` / `env_origins`，
  实测 2048 环境得到 **614 / 717 / 717**。
* 难度 = 行：`difficulty = i/(num_rows-1)`，`step_height = rise_min + difficulty*(rise_max-rise_min)`。
  * level 0：rise 0.13 m / tread 0.20 m = **AMP 实测台阶**（最简方案）
  * level 9：rise 0.20 m / tread 0.20 m ≈ 45° = **AMP 里不存在的台阶**（难方案）
* `flat` 列 `noise_scale=[0.0, 0.0]` → 任何难度都严格平面（给定 30% 平地动作一个名副其实的平地）。
* 台阶列默认 `perlin_cfg=None`，即台阶面严格平面，让 level 0 与参考动作的接触面完全一致；
  需要 sim2real 粗糙度时用 `INSTINCT_STAIR_NOISE` 打开。
* `max_init_terrain_level = 2`：初始等级在 **{0, 1, 2} 中均匀抽取**（不是“只取最低两级”，也不是只从
  level 0 开始）。level 0 仍是最简、即参考动作对应的台阶。
* **每列固定、不再按回报换列**：parkour 的 `reset_terrain_type`（50% 均匀 + 40% 难 + 10% 历史）
  已从本任务移除。原因是它会把每列环境数推离 30/35/35，而本任务的 AMP 预算正是由“列 = 动作组”
  实现的——一旦列漂移，参考动作的实际占比随之漂移。现在每个环境终身属于一列，课程只在这一列内部
  升降**难度等级**，因此“平地能力”不会被带到楼梯上（审计 §4.6 的第二条也由此消失）。
* **等级升降要求真实行程**（`stairs_curriculums.terrain_levels_by_travel`）：升级需同时满足
  速度跟踪达标 **且** 距出生点水平位移 > 2.0 m（中心平台半对角线 1.77 m，目标在 3.7 m 外的远端平台），
  降级条件为跟踪差或位移 < 0.5 m；`is_standing_env` 的站立 episode 既不升级也不降级。
  这样“站在第一级前不动”不再能刷等级（审计 §4.6 的数值反例）。
* **play 地形与训练同样 10 行**：早期版本 play 用 4 行，同一个 level 编号在 play 里更陡，
  评估数字不可比；现在两边行数一致，`--terrain-level i` 在 play 与 train 指同一几何。
* **台阶命令的低速盲区**：`dont_wait` 原本只在命令 > 0.3 m/s 时生效，而台阶命令是 0.20–0.55，
  低端三分之一完全没有防停滞项。本任务把 `v_cmd_min` 覆盖为 **0.15**（只改本任务的 reward cfg，
  想象侧解析奖励从同一份 params 读取，两侧一致）。
* `foothold_min_level` 从 3 改为 **0**：parkour 的 0–2 级是粗糙/空隙等“落脚无所谓”的地形，而本任务
  每一列都是台阶，level 0 正是参考动作对应的台阶，若仍从 3 级才开 SSH 落脚引导，等于在最需要它的
  地形上关掉了它。平地上该奖励的 stance baseline（`foothold_reward_baseline=1.0`）使完全支撑的脚
  恰好得 0，不会误伤平地行走。

---

## 5. 网络与训练架构（不变的部分）

* policy：`MoEPolicyCfg` —— 深度图 Conv2d 编码器（8×18×32 → 128）+ 4 专家 MoE actor
  `[256,128,64]`，actor 输入 896；critic 为 runner 内的 `MLP[256,128]`（302 维特权特征）。
* 算法：SuperMimic（世界模型 MLP 3×2048 + 32 步 BPTT 想象，不跑 PPO）+ AMP 判别器
  `MLP[1024,512]`，风格奖励 `0.15 * clamp(1 − 0.25(D−1)^2, 0)`。
* runner：`ParkourSuperMimicRunner`（同一实现），落到 `logs/instinct_rl/g1_stairs_supermimic/`。

自检脚本对 agent cfg 做逐字段 diff，除下列三项外必须完全一致：

| 字段 | 本任务 | parkour |
|---|---|---|
| `experiment_name` | `g1_stairs_supermimic` | `g1_parkour_supermimic` |
| `run_name` | `stairs_supermimic` | `supermimic` |
| `foothold_min_level` | 0 | 3 |

---

## 6. 训练 / 续训 / 播放

```bash
# 训练（foothold-enabled 与 heightmap-resolution 是硬性参数）
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_stairs \
  --num-envs 1024 --device cuda:0 \
  --agent.max-iterations 300000 --agent.save-interval 5000 \
  --agent.run-name stairs_v1 \
  --agent.foothold-enabled True --agent.heightmap-resolution 0.025

# 续训（改地形/奖励后先热世界模型）
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_stairs \
  --num-envs 1024 --device cuda:0 \
  --agent.load-run /abs/.../logs/instinct_rl/g1_stairs_supermimic/<run> \
  --agent.load-checkpoint model_50000.pt --agent.wm-only-iters 50500

# 手柄播放
.venv/bin/instinct-play Instinct-stairs-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file <run>/model_<it>.pt --num-envs 1 \
  --use-onnx True --gamepad True --viewer native --no-obs-noise True \
  --terrain-type stairs_up --terrain-level 0
```

`--terrain-type` 用 `flat` / `stairs_up` / `stairs_down`（或唯一子串 `up` / `down`）。
play 与 train 现在都是 10 行，`--terrain-level i` 在两边指同一几何（0 = AMP 台阶，9 = 最陡）。

---

## 7. 验证状态

已在本机执行并通过（`scripts/stairs/check_stairs_task.py --amp --terrain`，**123 项**；
不含 `--amp/--terrain` 的快速版 96 项）：

1. AMP 表：30/35/35、权重和为 1、组文件数 1/24/44；
2. 地形配置：恰好 3 列、比例 0.30/0.35/0.35、`curriculum=True`、`num_cols=3`、level 0 rise=0.13、
   tread=0.20、方向类正确；
3. 环境接线：地形替换、命令范围三列全覆盖、随机速度地形删除、分组 buffer、事件顺序
   `resample_motion_reference → reset_base`、`reset_terrain_type` 已移除、`assign_terrain_quota`
   为 `startup` 事件、课程为 `terrain_levels_by_travel`；**动作预处理 8 个字段与 parkour 一致**
   （审计 §4.3）；parkour 任务仍 10 列、课程仍是 `tracking_exp_vel`、未收到任何新事件；
4. 网络一致性：agent cfg 逐字段 diff 仅 3 项差异；
5. 配对采样：每种组约束下 12000 次采样 **0 次越组**，组内每个文件都可被选到，无约束时回到 30/35/35；
6. 事件逻辑（mock scene）：列 → 组映射、一次性 `manager.reset`、采样结果与环境地形逐一对齐；
7. **真实 AMP buffer 初始化**：69 个 npz 全部加载（33,111 帧 / 662 s = 平地 379.6 s + 台阶 282 s），
   组内权重 0.35/0.30/0.35，按组 `reset` 后 300/300 环境的动作都在各自组内且起始时间有限，
   去掉约束后回到 30/35/35；
8. 真实地形生成（10×3 = 30 个 cell）：30 个 cell 全部找到 50 个目标平坦贴片，上/下台阶目标高差
   ±1.17 m（level 0）/±1.80 m（level 9），平地列高度差 0；
9. **训练语义（mock）**：`assign_terrain_quota` 对 2048 环境写出 **614/717/717** 且列内连续；
   命令范围随列映射（平地 1.0 / 台阶 0.55）；`terrain_levels_by_travel` 的四个反例
   （站住不升级、停住反降一级、走完 3 m 升级、站立命令按兵不动）；
10. **AMP 起始时间覆盖**（审计 §4.3 的实证）：把 300 个环境约束到 flat 组后，
    起始时间最大到 **341 s**（片长约 380 s），即 `motion_start_from_middle_range=[0,0.9]` 生效，
    不再只覆盖片头。

**几何可复核性**（审计 §5.1）：`scripts/stairs/measure_amp_stairs.py` 用两种**独立**方法复算：

| 组 | 方法 | rise 中位数 | tread 中位数 |
|---|---|---:|---:|
| up | 骨盆高度平台 | +0.131 | 0.180 |
| up | 足端 FK 支撑段 | +0.133 | 0.192 |
| down | 骨盆高度平台 | −0.136 | 0.187 |
| down | 足端 FK 支撑段 | −0.132 | 0.181 |

`--expect-rise 0.13 --expect-tread 0.20 --tol 0.03` 通过（0.18–0.19 的实测踏面在 0.05 m 网格上取整为
0.20）。仍未证明的是“逐帧鞋底支撑与地面严格贴合”，见 §9。

**未在本机执行的**：完整环境实例化与真实训练。本机 `torch.cuda.is_available() == False`，
`mujoco_warp` 要求 CUDA，`EnvCls(cfg, device="cuda:0")` 直接报 `No CUDA GPUs are available`。
因此 env 级（传感器/管理器/事件在真实 env 中的注册）与训练曲线需在训练服务器上确认。

---

## 8. 可调旋钮

| 环境变量 | 默认 | 作用 |
|---|---|---|
| `INSTINCT_STAIR_TREAD` | 0.20 | 踏面深度 |
| `INSTINCT_STAIR_RISE_MIN` | 0.13 | level 0 的 rise（= AMP 台阶） |
| `INSTINCT_STAIR_RISE_MAX` | 0.20 | 顶层 rise（AMP 里没有的台阶） |
| `INSTINCT_STAIR_NOISE` | 0.0 | 台阶面 Perlin 粗糙度（0 = 严格平面） |
| `INSTINCT_STAIR_PLATFORM_WIDTH` | 2.5 | 中心平台宽度 |
| `INSTINCT_MOTION_DIR` | 仓库 `assets/motion_reference` | 动作数据根目录 |

AMP 预算重算：`scripts/stairs/build_amp_selection.py --flat 0.25 --up 0.40 --down 0.35`
（改预算不会自动改地形比例；若两者不一致，“机器人数 = 动作数”的对称性会破坏，请一起改
`STAIRS_TERRAINS_CFG` 的 `proportion`）。

---

## 9. 已知权衡与后续可做项

* **踏面 0.20 m 相对 G1 鞋底 0.206 m 偏窄**：这正是 parkour 任务已经踩过的坑，SSR 落脚奖励为此
  裁掉脚跟（`foothold_patch_heel_cut = -0.06`，只要求前掌支撑），本任务直接继承该设置。
* **上/下台阶命令速度**按参考速度收紧；若希望覆盖更快上楼（参考数据里有 0.53 m/s 的上楼 clip），
  可把 `stairs_up` 的 `lin_vel_x` 上界抬到 0.60，代价是课程推进变慢。
* **`flat` 列没有粗糙度**：若平地出现 sim2real 退化，可给 `flat` 列设 `noise_scale=[0.0, 0.05]`
  （仍随难度增加，level 0 满足“AMP 对应的平地”）。
* 未做的事：`evaluate_parkour_terrain.py` 仍是 parkour 专用工具（可传 `--task` 复用，但默认与地形名
  面向 10 列 parkour），本次没有为本任务单独改它，避免动 parkour 侧文件。
* **实测踏面 0.18–0.19 m，配置 0.20 m**：属于 0.05 m 水平网格上的取整，不是“完全相同”。若要在
  数据/配置一致性上更严格，可把 `INSTINCT_STAIR_TREAD` 设为 `0.18` 或 `0.19`（网格会取整到
  0.20/0.15 像素宽度，实际地面略有差异），并用 `measure_amp_stairs.py --expect-tread` 复核。

---

## 10. 审计（`docs/STAIRS_SUPERMIMIC_AUDIT_20261110.md`）跟进

审计提出的结构问题按"能否在不改网络的前提下修"分成三类。**硬约束：训练网络不允许修改**，
所以需要改网络的建议只做文档记录，不做实现。

### 10.1 已修（本次提交）

| 审计条目 | 问题 | 修法 |
|---|---|---|
| §4.1 | 环境列分配退化成 1/3-1/3-1/3，30/35/35 只在 YAML 里成立 | 新增 `assign_terrain_quota`（startup）按比例重写 `terrain_types`/`env_origins` → 614/717/717 |
| §4.1 | 按回报换列（`reset_terrain_type`）把列数推离配额 | 从本任务移除该事件，列终身固定；等级仍在列内升降 |
| §4.1 | "预算"口径不清 | 文档 §3.1 明确：YAML 权重只管组内相对概率，实际预算 = 列配额 |
| §4.3 | stairs 的动作 cfg 继承了通用默认值：从片头开始、不重采样到 50 Hz、`ensure_link_below_zero_ground=True` | cfg 改为继承 parkour 的 `AmassMotionCfg` 子类（8 个字段逐项断言与 parkour 相等）|
| §4.3 | 自检用另建配置，验证不到真实预处理 | `--amp` 自检改为从 `load_env_cfg()` 取出真实 cfg 再建 buffer，并新增加起始时间覆盖断言（最远 341 s / 380 s）|
| §4.5 | 换地形后速度范围沿用旧值 | `refresh_command_ranges()` 在每次 reset 的配对事件里重算，mock 验证 flat→stairs 由 1.0 变 0.55 |
| §4.6 | 站着不动也能升级（速度跟踪的数学反例） | 新课程 `terrain_levels_by_travel`：升级需跟踪达标**且**离出生点 > 2.0 m；停住 < 0.5 m 反降一级；站立命令不参与 |
| §4.6 | 平地等级会被带到楼梯 | 列固定后每个环境只属于一列，等级天然按列独立 |
| §4.6 | `max_init_terrain_level=2` 实际抽 0/1/2 三级 | 文档改为"在 {0,1,2} 中均匀抽取" |
| §4.6 | "命令 0.8 会被降级"的错误论证 | 文档 §2.3 已更正：跟踪 0.53 > 0.25 不会降级，真正问题是升级不看行程 |
| §5.1 | 缺少可复核的"AMP 对应台阶"证据 | 新增 `scripts/stairs/measure_amp_stairs.py`（平台法 + 足端 FK 两种独立估计，可 `--expect-*` 断言）|
| §5.1 | play 4 行 / train 10 行，同一 level 几何不同 | play 改为与 train 同 10 行，`--terrain-level i` 两边同义 |
| §5.3 | `dont_wait` 在 0.20–0.30 m/s 命令上完全不生效 | 本任务把 `v_cmd_min` 覆盖为 0.15（环境与想象两侧同源）|
| **首跑实测** | `root_height` 终止用绝对 0.5 m 阈值，而上台阶列 spawn 平台在 **z=−1.17**（level 0）：35% 的环境出生即判死 | 本任务把 `minimum_height` 覆盖为 **−2.0**（最低地板 −1.80 + 站立根高 0.79 → −1.01，留 1 m 余量）；想象侧读同一参数 |

### 10.2 未修：需要改网络或训练算法（按硬约束不改）

| 审计条目 | 说明 | 当前状态 |
|---|---|---|
| §4.2 | 共享、无地形条件的判别器：flat 步态在楼梯想象中被视为可接受风格 | **结构性限制，未修**。要真正隔离需条件判别器（组 one-hot / FiLM）或三个组路由判别器，属于网络改动。当前只保证"数据分配 + 环境侧预算"，不能宣称"风格优化隔离" |
| §4.4 | 短动作（3–6 s）在 20 s episode 内换片时，AMP 的 10 帧历史可能跨片拼接 | **未修**。正解是从动作库独立抽"同文件连续 10 帧窗口"，属于 AMP 观测/回放管线改动；当前 `reset_without_notice` 只重采参考、不清历史 |
| §5.3 | `swing_clearance` 在 13 cm 台阶、初始低脚位时梯度极小（约 5.4e-6 / m） | **未修**（共享 parkour 奖励，改它会影响 parkour 任务）。需要"有界抬脚过程进展 + 与阶沿距离相关的目标净空"，属于奖励函数重写 |
| §5.1 | 困难课程只改 rise、未覆盖踏面/级数/平台长度，且没有独立留出布局 | **未修**（只做了 rise 0.13→0.20 的一维课程）。`INSTINCT_STAIR_TREAD` 可手动改，但没有留出集与评估协议 |
| §5.2 | `foothold_enabled` 默认 False | **保持默认 False**（与 parkour 一致）。训练命令必须显式 `--agent.foothold-enabled True --agent.heightmap-resolution 0.025`；`rise` 项只奖励向上变化，下阶方向未单独设计 |

### 10.3 训练前的建议验收（对齐审计 §7）

1. 启动后从 `params/env.yaml` 复核：3 个 sub_terrain、`stairs_amp_selection.yaml`、
   `dont_wait.v_cmd_min = 0.15`、课程是 `terrain_levels_by_travel`。
2. 日志里应出现一次 `[terrain-quota] envs per column [614, 717, 717]`（1024 环境时约 [307, 358, 359]）。
3. 前 1–2 万迭代观察：`terrain/terrain_level_mean` 是否只在"真的走起来"后才上升；
   `episode_length` 是否随等级上升而下降；上/下台阶列的完成率需单独统计，不能只看总回报。
4. 用同一 checkpoint、同一地图、同一命令做上/下台阶与平地的对照评估（`--terrain-type stairs_up|stairs_down|flat`）。

---

## 11. 地形可视化工具（无机器人）

两个脚本都是只读工具，不改训练代码：

```bash
# A) 静态图：俯视地图（难度行 × 3 种地形）+ 剖面 + 3D
MUJOCO_GL=egl python scripts/stairs/view_terrain.py --levels 0,5,9        # -> ./terrain_view/*.png
MUJOCO_GL=egl python scripts/stairs/view_terrain.py --mode text --levels 0,9 --col stairs_up   # 纯终端 ASCII
MUJOCO_GL=egl python scripts/stairs/view_terrain.py --mode obj  --levels 0                    # 导出 .obj

# B) 交互式“播放地形”（无机器人、无策略、无物理）
python scripts/stairs/play_terrain.py                                   # MuJoCo 窗口（需 DISPLAY）
python scripts/stairs/play_terrain.py --viewer viser --port 8090        # 浏览器，可走 SSH
python scripts/stairs/play_terrain.py --viewer none                     # 只打印几何表格
python scripts/stairs/play_terrain.py --levels 0,9 --col stairs_up --no-markers --walls
```

`play_terrain.py` 编译的是**训练环境同一份 spec**（`FiledTerrainGenerator.compile`），再按
`--levels/--col` 删掉不需要的 cell，可选加 spawn/目标标记；默认删掉 5 m 高的边界墙（`--walls` 保留，
那才是深度相机看到的样子）。三列颜色：`flat` 灰、`stairs_up` 红（向外升高）、`stairs_down` 蓝（向外降低）。

它会打印**在编译后的模型上射线实测**的几何：

```
level       column  spawn z    riser    tread  steps    total
    0         flat    +0.00   planar        -      0   +0.00m
    0    stairs_up    -1.17  +13.0cm   20.0cm      9   +1.17m
    0  stairs_down    +1.17  -13.0cm   20.0cm      9   -1.17m
    9    stairs_up    -1.80  +20.0cm   20.6cm      9   +1.80m
```

**重要口径（本次踩坑）**：`FiledTerrainGenerator._terrain_meshes`（供虚拟障碍边缘用）是**重采样后的
辅助网格**，不是物理面。按它测会得到 ~12.8 cm 踏面 / 6.5 cm 级高，看起来像“陡了一倍”的假象；真实物理面是
30 个 **hfield** geom。对编译后模型做 `mj_ray` 采样的结果是 **13.0 cm / 20.0 cm（level 0）**，与
`STAIRS_TERRAINS_CFG` 和 AMP 实测一致。所以任何“地形到底多陡”的结论都必须基于编译后的模型。

采样细节：hfield 是双线性插值面，**采样步长要与 hfield 分辨率（0.05 m）一致**，比它更密会把竖面摊成斜坡；
级高用「总高差 / 台阶数」计算，避免被采样相位影响。

### 11.1 分列日志（判断“台阶列到底会不会爬”）

runner 现在按**地形列**各打一组 scalar（列名直接取自任务的地形生成器，所以 parkour 任务也会自动得到它自己的 10 列）：

| scalar | 含义 |
|---|---|
| `terrain_level/<列名>` | 该列环境的平均课程等级 |
| `ep_len/<列名>` | 该列在本日志窗口内结束的 episode 的平均长度（控制步） |
| `term_frac/<列名>` | 这些 episode 中「终止（摔倒）」而非超时的比例 |

为什么必需：`sim/terrain_level` 是三类地形的混合均值，**一个停在上台阶列不动的课程会被健康的平地列掩盖**。
控制台行也会在列数 ≤ 4 时追加紧凑的 `lvl[flat=.. stair=.. down=..]`。

健康的上台阶列应表现为：
1. `ep_len/stairs_up` 持续上升；
2. `term_frac/stairs_up` 下降，并逐渐接近平地的水平；
3. `terrain_level/stairs_up` 在约 2 万迭代时 > 1–2。

若三条都停滞（尤其等级恒为 0、`ep_len` 只有几十步），说明不是“跑得不够久”，而是台阶列没有学习信号——
优先检查 `swing_clearance`/抬脚、`dont_wait` 低速段的惩罚，以及课程升级门控（是否真的走出了 > 2 m）。

注意：**代码改动只影响新启动的进程**。已经在跑的 run 不会突然出现这些 scalar；要么等下一次 run，
要么从最新 checkpoint resume 到一个新的 run 目录（推荐，权重不丢）。

### 11.2 手柄播放：出生在第一级台阶前的平地

`instinct-play` 的出生点是 cell 的 **中心平台**（2.5 m 宽），所以播放时机器人要先在平地上走约 1.25 m 才开始爬阶，
不利于观察“第一步能不能上”。新增 `scripts/stairs/play_stairs.py`，复用 `instinct-play` 的整套播放循环
（手柄 / ONNX / native 或 viser 查看器 / 落脚可视化），只多做一件事：把被钉住那一列的
`terrain.terrain_origins[level, column]` 沿 +x 平移 `platform_half − --spawn-distance`，使机器人
**站在第一级台阶前的平地上**（默认 0.35 m），朝向 +x 正对台阶。平移写进 `terrain_origins`，所以
每次 reset 后仍然有效（钉住 cell 的冻结钩子会用同一份数据重算 `env_origins`）。

```bash
python scripts/stairs/play_stairs.py \
  --checkpoint-file logs/instinct_rl/g1_stairs_supermimic/<run>/model_50000.pt \
  --gamepad --viewer native --gamepad-max-lin-x 0.8 \
  --terrain-type stairs_up --terrain-level 0
```

真实地图上的实测（射线采样）：出生点高度 = 平台高度（相对 0.000 m），第一级抬升在 **前方 0.31 m**，
方向正确（`stairs_up` 抬起 +0.07 m、`stairs_down` 下降 −0.07 m，0.07 是 hfield 采样造成的半级台阶）。
`--spawn-mode center` 回到中心平台；`--spawn-distance` 调间距（≥ 平台半宽会拒绝并告警）。
