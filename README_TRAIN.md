# staris-mj — G1 台阶感知运动（Parkour / Stairs / SuperMimic / SSR 落脚）

本仓库包含两个训练任务（网络与训练算法完全相同，只有地形与 AMP 参考混合不同）：

| 任务 | 地形 | AMP 参考混合 | 说明 |
|---|---|---|---|
| `Instinct-Parkour-Target-Amp-SuperMimic-G1-v0` | 10 列混合 parkour 地形 | 70% parkour / 15% 上 / 15% 下 | 原任务，未改动 |
| **`Instinct-stairs-Teleop-SuperMimic-G1-V0`** | **平地 / 上台阶 / 下台阶 三列** | **30% 平地 / 35% 上 / 35% 下（按地形配对）** | 纯台阶任务，见 `docs/STAIRS_TASK.md` |

配套播放任务：`Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0`、
`Instinct-stairs-Teleop-SuperMimic-G1-Play-v0`。

- 策略网络：**MoE actor**（`EncoderMoEActorCritic`，4 个专家 + gate 路由）+ 深度图编码器
- 训练算法：**SuperMimic**（世界模型 + BPTT 想象回报，不跑 PPO）+ **AMP 风格判别器**
- 特权信号：**SSR 想象力落脚引导**（foothold predictor）

> 训练出来的 `model_*.pt` 可以直接用对应的 `...-Teleop-SuperMimic-G1-Play-v0` 播放，
> **不需要改任何网络结构**。
>
> **台阶任务快速开始**（细节见 `docs/STAIRS_TASK.md` 与
> `src/instinct_mj/tasks/stairs/README.md`）：
>
> ```bash
> # 训练
> MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_stairs \
>   --num-envs 1024 --device cuda:0 \
>   --agent.max-iterations 300000 --agent.save-interval 5000 --agent.run-name stairs_v1 \
>   --agent.foothold-enabled True --agent.heightmap-resolution 0.025
>
> # 不训练也能验证重构正确性（123 项断言，含真实 AMP 加载、训练语义与地形生成）
> MUJOCO_GL=egl .venv/bin/python scripts/stairs/check_stairs_task.py --amp --terrain
> ```

---

## 1. 环境准备（不含任何数据下载）

### 1.1 前置仓库

本仓库依赖 `mjlab` 与 `instinct_rl`：

| 依赖 | 来源 | 说明 |
|---|---|---|
| `mjlab` | **同级目录 `../mjlab`**（editable） | 需要单独 clone 一次 |
| `instinct_rl` | `pyproject.toml` 里的 git 依赖 | `uv sync` 自动拉取 |

```bash
mkdir -p ~/Project/unitree && cd ~/Project/unitree
git clone https://github.com/mujocolab/mjlab.git
git -C mjlab checkout 8bb2bc9e1        # 本仓库验证过的提交
git clone git@gitee.com:jiujiucc/staris-mj.git
cd staris-mj
```

### 1.2 uv 环境

```bash
uv sync                                # 生成 .venv，装好 torch / mujoco / warp / mjlab ...
source .venv/bin/activate
```

### 1.3 运动参考数据（**已内置，无需下载**）

AMP 判别器需要的参考动作已经放在仓库里：

```
assets/motion_reference/
├── parkour_motion_without_run.yaml                  # 选择表 + 采样权重
├── parkour_motion_without_run_retargetted.npz       # 原始 parkour（379.6 s）
└── stairs/                                          # 68 个楼梯动作（282 s）
    ├── stairs_climbing_*_up_*_retargetted.npz       # 24 个上台阶（108.1 s）
    └── stairs_climbing_*down*_retargetted.npz       # 44 个下台阶（174.4 s）
```

**采样占比（`motion_weights`，按"文件被选中的概率"）**：

| 组 | 文件数 | 时长 | 采样权重 |
|---|---:|---:|---:|
| 原始 parkour | 1 | 379.6 s | **0.70** |
| 上台阶 | 24 | 108.1 s | **0.15**（每个 0.00625） |
| 下台阶 | 44 | 174.4 s | **0.15**（每个 0.00341） |

> 注意 yaml 的键名是 **`motion_weights`**（不是 `weights`）。`motion_weights` 缺省时每个文件等概率，与帧数无关。

这些 npz 由 `Datas/{up_stairs_csv,down_stairs_csv}` 的 CSV 转换而来：

```bash
.venv/bin/python -m instinct_mj.scripts.supermimic.convert_datas_csv_to_npz \
  --subdirs up_stairs_csv down_stairs_csv \
  --out-dir assets/motion_reference/stairs \
  --datas-yaml /tmp/datas.yaml --existing-yaml /tmp/ig.yaml \
  --framerate 120
```


代码里的路径解析顺序（`g1_parkour_target_amp_cfg.py`）：

1. 环境变量 `$INSTINCT_MOTION_DIR`
2. `<repo>/assets/motion_reference`      ← **默认命中这里，开箱可用**
3. `/home/aimech/Datasets`（作者本地路径，仅作兜底）

**所以 clone 完不需要再准备任何数据。**

---

## 2. 训练

### 2.1 一条命令

```bash
cd ~/Project/unitree/staris-mj

MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --task Instinct-Parkour-Target-Amp-SuperMimic-G1-v0 \
  --num-envs 1024 \
  --device cuda:0 \
  --agent.max-iterations 300000 \
  --agent.save-interval 5000 \
  --agent.run-name parkour_v1 \
  --agent.foothold-enabled True \
  --agent.heightmap-resolution 0.025 \
  --agent.action-smoothness-coef 0.06
```

**两个参数是硬性要求**（不写会直接报错）：

| 参数 | 不写的后果 |
|---|---|
| `--agent.foothold-enabled True` | SSR 落脚引导不启用（默认 `False`） |
| `--agent.heightmap-resolution 0.025` | 高度图 0.05 与 foothold 的初始化断言冲突 → `ValueError` |

显存：`--num-envs 1024` 约 **14.4 GB**；`--num-envs 2048` 约 **27.9 GB**。
磁盘：每个 checkpoint 约 **169 MB**（`model_*.pt` 23 MB + `supermimic_state_*.pt` 146 MB），
`save-interval 5000` 在 300k 迭代下约 **10 GB**。

### 2.2 续训

```bash
RUN=/abs/path/to/logs/instinct_rl/g1_parkour_supermimic/<时间戳>_parkour_v1

MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --task Instinct-Parkour-Target-Amp-SuperMimic-G1-v0 \
  --num-envs 1024 --device cuda:0 \
  --agent.load-run "$RUN" \
  --agent.load-checkpoint model_10000.pt \
  --agent.max-iterations 300000 --agent.save-interval 2000 \
  --agent.run-name parkour_v1_r2 \
  --agent.foothold-enabled True --agent.heightmap-resolution 0.025 \
  --agent.action-smoothness-coef 0.06
```

- `--agent.load-run` 必须是**绝对路径**（相对路径会被当作日志根目录下的正则）
- 续训会**重置地形课程**（`terrain_levels` 不存 sidecar），前 1–2k 迭代 terrain_level 会从 0 重新爬
- `weight_curriculum` 按 `self.it` 继续走，不会重置

### 2.3 训练阶段（正常现象）

| 迭代 | 发生什么 |
|---:|---|
| 0–500 | **只训世界模型**，actor 冻结（`wm_only_iters=500`），`policy/*` 指标是 `nan` |
| 500–3k | actor 开始更新；`toe_in_penalty` 课程从 −1.0 起步 |
| ~3k | `foothold/guidance_scale` 从 0 爬到 1 |
| ~10k | 地形等级到 4 → **foothold 摆动支才真正启用**（`foothold_min_level=4`） |
| 20.5k | `toe_in_penalty` 课程走到满额 −5.0 |

---

## 3. 播放

```bash
CKPT=logs/instinct_rl/g1_parkour_supermimic/<时间戳>_parkour_v1/model_100000.pt

.venv/bin/instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file $CKPT \
  --num-envs 1 \
  --export-onnx True --use-onnx True \
  --gamepad True --viewer native \
  --gamepad-max-lin-x 0.8 \
  --no-obs-noise True \
  --foothold-viz True \
  --terrain-seed 0 --terrain-type pyramid_stairs --terrain-rows 10 --terrain-level 8
```

| 参数 | 作用 |
|---|---|
| `--use-onnx True` | 用导出的 ONNX 推理（`--export-onnx True` 先导出） |
| `--gamepad True` | 速度指令来自手柄；`--gamepad-max-lin-x` 限制最大前进速度 |
| `--foothold-viz True` | 显示 SSR 预测落点（**要求 checkpoint 的 `supermimic_state_*.pt` 里有 `foothold`**，即训练时开过 `foothold-enabled`） |
| `--terrain-rows 10` | 地形行数；不加的话行号只能 0..3，`--terrain-level 8` 越界 |
| `--terrain-type pyramid_stairs` | `pyramid_stairs` = 上台阶；`pyramid_stairs_inv` = 下台阶 |

**验证要点**

1. 手柄回中 5 秒：脚不应离地（原地踏步 = 奖励漏洞，检查 `foothold` 摆动支的命令门控）
2. 上台阶能连续 2–3 级
3. 脚不横着踩、机身不转 90°

---

## 4. 网络与训练结构

```
深度图 8×18×32 (8 帧历史)
      │
      ▼
 DepthImageEncoder (Conv2d 8→?→128)          ← 每帧编码，历史拼成 8×128
      │
      ├── actor 输入 896 维 ──► MoE actor [256,128,64] × 4 专家 + gate
      │                          └─► 29 维关节位置目标
      │
      └──（critic 走 302 维特权特征，独立 MLP [256,128]）
```

| 组件 | 结构 |
|---|---|
| 世界模型 `wm` | MLP 3×2048 SiLU + LayerNorm，444 → 238 |
| 落脚预测器 `foothold` | MLP + 高斯头，输入脚底地形 patch + 本体状态 |
| 判别器 `style` | MLP [1024, 512] ReLU，10 帧 AMP 窗口 |
| 失败头 `fail_head` | MLP，用于采样终止（想象与真实对齐） |

训练时 actor 用 **BPTT over imagination**（32 步）更新，世界模型 / critic / 判别器在该阶段冻结。

---

## 5. 奖励集（29 项）

| 项 | 权重 | 作用 |
|---|---:|---|
| `track_lin_vel_xy_exp` | 3.0 | 前进速度跟踪 |
| `track_ang_vel_z_exp` | 2.0 | 偏航角速度跟踪 |
| `is_alive` | 3.0 | 存活 |
| `heading_error` | −1.0 | 命令偏航 |
| `heading_align` | −0.3 | 机身朝向 vs 目标方向（大角度不饱和） |
| `dont_wait` | −1.5 | 有前进命令时禁止停滞 |
| `stand_vel_penalty` | −1.0 | 零命令时禁止漂移 |
| `foothold` | coef 4.0 | SSR 落脚（前掌支撑 + 抬升 + 横移罚 + 命令门控） |
| `feet_air_time` | **2.5** | 单脚支撑/腾空时长（鼓励大步与抬脚） |
| `impact_velocity` | −5.0 | 落地冲击（**含 0.5 m/s 死区**，抬脚上台阶不被罚；>0.5 的重砸仍重罚） |
| `toe_in_penalty` | −5.0 | **单侧**髋 yaw 内八惩罚（G1：左<0 / 右>0 为内八） |
| `joint_deviation_hip` | **−0.5** | 仅 hip_roll 偏离（抬腿/重心转移几乎免费） |
| `feet_slide` | −0.4 | 接触中滑动 |
| `volume_points_penetration` | −4.0 | 腿体积点插进障碍（速度×深度，含脚底前/中/后权重） |
| `feet_flat_ori` | −0.5 | 脚底不平行地面 |
| `feet_at_plane` | −0.15 | 脚离地高度 |
| `feet_close_xy` | +0.4 | 双脚别太近 |
| `flat_orientation_l2` / `pelvis_orientation_l2` | −3.0 | 姿态保持 |
| 其余 9 项 | 很小 | 力矩/加速度/速度/限位/动作平滑等正则 |

### `foothold`（SSR 落脚引导）的关键参数

| 参数 | 值 | 作用 |
|---|---:|---|
| `foothold_reward_coef` | **6.0** | 落脚奖励上限系数（原 4.0） |
| `foothold_rise_coef` | **2.0** | 奖励"落在更高地形"，让落点倾向踏面（原 0.8） |
| `foothold_lateral_step_coef` | **0.35** | 横移惩罚稍微放松，避免误伤必要的调整（原 0.5） |
| `foothold_min_level` | **3** | 地形等级 ≥3 就启用摆动引导（原 4） |
| `foothold_future_steps` | **50** | 前瞻 1.0 s（原 0.8 s），让预测落点够得着下一级踏面 |
| `foothold_batch` | **2048** | 预测器每次更新的窗口数（原 1024） |
| `foothold_lr` | **7e-4** | 预测器学习率（原 5e-4） |
| `foothold_reward_variance_swing` | **0.03** | 摆动支的高斯方差（原与 stance 共用 0.0625）：踏面 0.30 m、脚长 0.206 m 时窗口仅 ~9 cm，把 "差 5 cm" 的得分从 0.37 压到 0.12，逼它放准 |

> 抬升项与摆动项叠加后：落 30 cm 踏面 ≈ 0.18/步，落台阶前平地 ≈ 0.10/步 → **上台阶的收益约为落平地的 1.8 倍**。

### `swing_clearance`（解析独有：给"抬脚"这个**尝试**付钱）

整个奖励里唯一 **process-based** 的项：它奖励"摆动脚在前方地形之上抬够了"，**不要求最后落成功**。

```
h_ahead  = 地形高度(脚前方 lookahead=0.12 m)
step     = clamp(h_ahead - h_脚下, 0, 0.4)           # 前方有多高的台阶
clear    = (踝高 - sole_offset) - h_ahead            # 脚底相对前方地形的净空
bonus    = sigmoid((clear - delta)/tau)              # delta=0.03, tau=0.012
r        = coef * Σ_feet bonus * min(step/ref, 1) * (1 - c_foot)
```

| 参数 | 值 | 含义 |
|---|---:|---|
| `swing_clearance_coef` | **2.0** | 权重（`0` 关闭） |
| `swing_clearance_delta` | 0.03 m | bonus=50% 时的净空（≈脚尖半径） |
| `swing_clearance_tau` | 0.012 m | sigmoid 宽度（−3/+0/+6 cm → 0.08/0.5/0.92） |
| `swing_clearance_lookahead` | 0.12 m | 在脚前多远处取地形（≈半步） |
| `swing_clearance_ref` | 0.10 m | 台阶高度达到此值时"台阶门控"饱和 |
| `swing_clearance_sole_offset` | 0.048 m | 踝到鞋底的垂直偏移 |

**9 cm 台阶上的收益**：

| 抬脚（踝高） | 净空 | 每步 |
|---:|---:|---:|
| 4.8 cm（踩在台阶前） | −9.0 cm | **0.000** |
| 15 cm | +1.2 cm | +0.0066 |
| 17 cm | +3.2 cm | **+0.0195** |
| 18 cm | +4.2 cm | **+0.0263** |

> 为什么必须有这一项：摔倒的期望代价（`is_alive` 0.06/步 × 32 步 ≈ −1.9，加上其他项归零）与被追的收益同量级，
> 而"尝试"的动作成功率远低于盈亏平衡点（约 0.71）→ **不抬脚才是最优解**。
> 这一项让"抬起来"本身就发钱，策略可以在不成功的情况下积累梯度。

### 步态时长日志（`gait/*`）

以前只有 `feet_air_time` 的奖励值，看不到**摆动到底多久**。现在在"接触上升/下降沿"精确统计：

| tag | 定义 |
|---|---|
| `gait/swing_duration_mean` | 抬脚→落地的时间（接触上升沿的 air 计时器） |
| `gait/stance_duration_mean` | 落地→抬脚的时间（接触下降沿的 contact 计时器） |
| `gait/cycle_duration_mean` | 两者之和（同脚两次接触的间隔） |
| `gait/duty_factor` | 支撑 / 周期 |

**为什么要它**：SuperMimic 的想象窗口 \(H=32\) 步 = **0.64 s**（论文 §4.3 证明 32 是最优，加长反而更差），
所以一个台阶步态周期必须装进 0.64 s。参考楼梯动作约 **0.55 s/级**，而我们的步态是 1.0–1.4 s → 装不下。

### `feet_air_time` 权重 2.5 → 1.0

- 论文 Table A.6 **没有这一项**
- 它是 \(\min(T_{支撑}, T_{摆动})\) 的奖励，**权重高会鼓励长摆动**，与"装进 0.64 s"的目标相反
- 降权只是"不再奖励长摆动"，**不保证**摆动变短——要保证需要用时长带奖励或相位钟（见下一节）

### Return-based terrain sampling（论文 D.1 的地形版）

`src/instinct_mj/tasks/parkour/mdp/curriculums.py :: TerrainReturnSampler`

- 分箱 = `(地形列, 难度等级)`，每箱维护 episode return 的 EMA
- 重置时重新抽**地形列**（难度仍由课程控制），分布为：

\[
P = 0.5\cdot\text{uniform} + 0.4\cdot\mathrm{softmax}(-25\,G/G_{\max}) + 0.1\cdot\text{history}
\]

- 实测（10 列中 2 列低回报）：这两列的重置占比从 **0.20 → 0.52（2.6 倍）**
- 未观测过的箱按"已观测均值"处理，避免被误判成最难
- 事件 `reset_terrain_type` 必须排在 `reset_base` **之前**（它改写 `env_origins`）
- 日志：`terrain/return_sampler_G_mean` / `G_max` / `updates`

### `volume_points_penetration` 现在会出现在日志里

它以前不在 `imagination/reward_term/` 下（单独计算、不进 `t` 字典），从日志看不到它在台阶上有多大。
现在 `policy_update` 会把它写进 `terms`，于是 **`imagination/reward_term/volume_points_penetration`** 可直接读。

---

**权重课程**（`weight_curriculum`）：`toe_in_penalty` 在前 20k 迭代内从 −1.0 线性升到 −5.0，避免一开始就把"抬腿"罚死。

---

## 5.5 踏面宽度课程（两阶段，`INSTINCT_STAIR_WIDTH`）

评估结论（`instinct-supermimic-eval-terrain`，v8 @105k）：

| 地形 | 台阶高度 | 踏面 | 通过率 |
|---|---:|---:|---:|
| `pyramid_stairs_inv` | 0.09 m | 0.30 m | **0.12** |
| `pyramid_stairs_inv_high` | 0.18 m | 1.50 m | **0.88** |

**它能把腿抬到 18 cm，却在 9 cm 上摔——瓶颈是"在 30 cm 踏面上把落点放准"，不是抬腿高度。**

所以训练分两阶段（无需改代码，用环境变量切换）：

```bash
# Stage 1：宽踏面 0.45 m —— 先学会"上/下台阶"这个动作
INSTINCT_STAIR_WIDTH=0.45 MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour ...

# Stage 2：默认 0.30 m —— 再学"在窄踏面上放准"
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour ...
```

- 只影响 `pyramid_stairs` / `pyramid_stairs_inv` 两列（`_high` 保持 1.5 m）
- 值会写进 `params/env.yaml`，可复现
- 换地形会**使虚拟障碍的边缓存失效**，首次启动会重新提取边（几分钟，之后缓存）

---

## 6. 日志指标怎么读

| 指标 | 含义 | 健康区间 |
|---|---|---|
| `imagination/reward_term/foothold` | 落脚奖励占比 | 正，约 5–9% |
| `imagination/reward_term/toe_in_penalty` | 内八惩罚 | −0.001 ~ −0.0003（越大越糟） |
| `imagination/reward_term/feet_air_time` | 抬脚/大步 | > 0.002 |
| `sim/terrain_level` | 地形课程等级（0–9） | 10k 后应 > 4，30k 后 5–6 |
| `sim/terminated_fraction` | 摔倒比例 | < 0.15 |
| `sim/landing_count` | 落地次数（步频） | 过高 = 小碎步 |
| `sim/safe_landing` / `sim/landing_support` | 落脚质量 | > 0.95 |
| `foothold/heldout_error_m` | 落脚预测误差 | < 0.05 |
| `wm/contact_bce` | 世界模型接触预测 | < 0.5 较好 |

---

## 7. 常见问题

| 现象 | 原因 / 处理 |
|---|---|
| `ValueError: foothold needs heightmap-resolution 0.025` | 训练时忘了 `--agent.heightmap-resolution 0.025` |
| `ValueError: ... has no foothold entry` | 播放时加了 `--foothold-viz True`，但该 run 训练时没开 `foothold-enabled` |
| `ValueError: No run directories found` | `--agent.load-run` 用了相对路径或 `...` 占位符，必须绝对路径 |
| `torch.AcceleratorError: CUDA error: device-side assert` | 某些内核越界。加 `CUDA_LAUNCH_BLOCKING=1` 重跑可定位到具体行 |
| 前 500 迭代 `policy/*` 是 `nan` | 正常，`wm_only_iters=500` |
| 续训后 `terminated_fraction` 突然变高 | 正常，地形课程被重置，1–2k 迭代恢复 |
| `instinct-play ... --help` 断言失败 | `tyro` 与某个 `clip=[...]` 的 tuple 注解不匹配，只影响 help 渲染，不影响训练/播放 |

---

## 8. 目录速查

```
src/instinct_mj/
├── tasks/parkour/                 # 本任务（env cfg / mdp / commands / terrains）
├── rl/supermimic/
│   ├── parkour/                   # 本任务的 runner / mdp / foothold / viz
│   ├── style.py                   # AMP 判别器
│   ├── mdp.py, networks.py        # 共享的基础设施
│   └── terrain.py                 # 高度图扫描
├── scripts/supermimic/train_parkour.py
├── scripts/instinct_rl/{train,play}.py
└── assets/motion_reference/       # AMP 参考动作（已内置）
```
