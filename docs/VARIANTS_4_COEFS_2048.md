# 四组系数设计（从零训练，4×GPU，2048 envs，只存 model）

> **目标**：在**不修改本机代码**的前提下，用四组不同的**奖励系数 / AMP 系数**在服务器上分别**从零训练**，找出能让 G1 敢上台阶的系数组合。
> **分工：本机跑对照组 G0（全默认），服务器跑四组处理 G1–G4。**
>
> **统一条件**
> - `num_envs = 2048`
> - **全部从零开始**（不加载任何 checkpoint）
> - `max_iterations = 300000`，`save_interval = 7500`
> - **只保存 `model_*.pt`，不保存 `supermimic_state_*.pt`**
> - 四组各占一张空闲 GPU（`CUDA_VISIBLE_DEVICES=0/1/2/3`）
> - 宽踏面 `INSTINCT_STAIR_WIDTH=0.45`

---

## 0. 前提与机制

### 0.1 为什么"不改代码"也能改系数

| 参数类别 | 覆盖方式 | 例子 |
|---|---|---|
| **agent 系数**（96 个字段） | CLI：`--agent.<field> <value>` | `--agent.swing-clearance-coef 5.0` |
| **env 奖励系数** | **外部启动脚本**改 `cfg.env.rewards[...]`（脚本放仓库外，`~/parkour_variants/`） | `volume_points_penetration: -4.0 → -1.0` |
| **地形宽度** | 环境变量 | `INSTINCT_STAIR_WIDTH=0.45` |
| **GPU / 轮数 / 存盘间隔** | `--device` 或 `CUDA_VISIBLE_DEVICES` / `max_iterations` / `save_interval` | — |

### 0.2 对照组跑在**本机**，服务器只跑四组处理

| 机器 | 跑什么 | 系数 |
|---|---|---|
| **本机**（RTX 4090） | **G0 对照**（全默认） | clearance 2.0、vp −4.0、dont_wait −1.5、rise 2.0、var_sw 0.03、air 2.5、is_alive 3.0 |
| **服务器**（4 张空闲卡） | **G1 / G2 / G3 / G4**（四组处理） | 每组各改一处，见 §1 |

没有本机这条对照，就无法判断"改善来自系数"还是"来自新增的 `swing_clearance` 项本身"——而后者恰恰是未知的（v8/v9 都在它出现之前启动）。

而这一点恰恰是未知的：`swing_clearance` 是刚加的，**至今没有任何一次从零训练用过它**（v8/v9 都在它出现之前启动）。

从零训练的两个正常现象：

| 现象 | 说明 |
|---|---|
| 前 500 迭代 `policy/*` 全是 `nan` | `wm_only_iters=500`，世界模型预热期不更新 actor |
| 地形等级从 0 爬起 | `max_init_terrain_level=5` 随机初始化，约 5–10k 迭代回到 5–6 |

### 0.3 只保存 model：`supermimic_state` 一律删除

`runner.save()` **总是**同时写 policy（22 MB）和 sidecar（139 MB），没有开关，只能外部清理。

因为**四组都是从零训练、不需要续训**，sidecar 可以直接删光：

```bash
# ~/parkour_variants/rm_state.sh —— 后台常驻，每 60 s 清一次
while true; do
  find ~/Project/unitree/InstinctMJ/logs/instinct_rl/g1_parkour_supermimic \
       -name 'supermimic_state_*.pt' -delete
  sleep 60
done
```

**代价（必须接受）**：训练中断后**无法续训**（world model / critic / 判别器 / 落点预测器只存在于 sidecar）。
已保存的 `model_*.pt` 仍可用于 **play 与 eval**，只是不能再接着训。

磁盘占用对比（300k 迭代、每 7500 存一次 = 40 个点）：

| | 单组占用 |
|---|---:|
| 只存 model（本方案） | 40 × 22 MB ≈ **0.9 GB** |
| 若同时存 sidecar | 40 × 139 MB ≈ 5.6 GB（+6×） |

---

## 1. 四组设计（服务器）

四组共享同一基线，**只在下列维度上各改一处**，因此每组回答一个独立的假设。本机的 G0 是它们的共同对照。

| 组 | 名称 | 改的系数 | 从 → 到 | 假设 |
|---|---|---|---|---|
| **G1** | 净空加码 | `swing_clearance_coef` | 2.0 → **5.0** | "给尝试付钱"力度不够（**收益侧**） |
| **G2** | 惩罚解绑 | `volume_points_penetration` / `dont_wait` | −4.0 → **−1.0** / −1.5 → **−0.8** | 靠近台阶本身在被罚（**隐性成本侧**） |
| **G3** | 踏面偏好 | `foothold_rise_coef` / `foothold_reward_variance_swing` / `feet_air_time` | 2.0 → **3.5** / 0.03 → **0.02** / 2.5 → **4.0** | 落在踏面还不值得（**落点侧**） |
| **G4** | 摔倒更便宜 | `is_alive` / `swing_clearance_coef` | 3.0 → **2.0** / 2.0 → **3.0** | 失败代价太高，不敢赌（**风险侧**） |

四组刚好覆盖期望值的四个角：**收益↑ / 隐性成本↓ / 落点价值↑ / 失败成本↓**。
（对照 G0 = 四个角都不动，跑在本机。脚本里仍保留 `--group G0`，本机直接用。）

### 1.1 G1｜净空加码

9 cm 台阶、抬脚 17 cm（踝高）时：

| `swing_clearance_coef` | 每步奖励 |
|---:|---:|
| 2.0（默认） | +0.0195 |
| **5.0** | **+0.049** |

- **只看一个数**：`imagination/reward_term/swing_clearance` 是否从 ~0.002 升到 0.005–0.015
- **反指标**：`sim/terminated_fraction > 0.15`（开始乱迈）→ 停

### 1.2 G2｜惩罚解绑

| 项 | 从 | 到 | 理由 |
|---|---:|---:|---|
| `volume_points_penetration`（env） | −4.0 | **−1.0** | 脚尖蹭立面就重罚 → 学到"别靠近台阶" |
| `dont_wait`（env） | −1.5 | **−0.8** | 站着罚 0.007/步，比尝试失败便宜太多 |

- **只看一个数**：`imagination/reward_term/volume_points_penetration`（本版新增，以前读不到）
  若在台阶上是 −0.01 以上，说明它就是主要阻力
- **反指标**：`sim/landing_count` 明显上升（又变碎步）→ 解绑过头

### 1.3 G3｜踏面偏好

| 项 | 从 | 到 | 效果（9 cm 台阶） |
|---|---:|---:|---|
| `foothold_rise_coef` | 2.0 | **3.5** | 抬升奖励 0.0086 → **0.0378**/步 |
| `foothold_reward_variance_swing` | 0.03 | **0.02** | 5 cm 落点误差的得分 0.125 → **0.044** |
| `feet_air_time`（env） | 2.5 | **4.0** | 0.0095 → **0.0152**/步 |

- **只看一个数**：`imagination/reward_term/foothold` 是否从 0.030 升到 0.04+
- **反指标**：`safe_landing < 0.92`（落点更差）→ 0.02 太苛刻

### 1.4 G4｜摔倒更便宜（风险侧）

| 项 | 从 | 到 | 效果 |
|---|---:|---:|---|
| `is_alive`（env） | 3.0 | **2.0** | 32 步窗口内的摔倒代价 −1.92 → **−1.28**（−33%） |
| `swing_clearance_coef` | 2.0 | **3.0** | 抬脚奖励 +50% |

这一组同时压低"摔倒的代价"和抬高"尝试的收益"，是四组里对 EV 方程**两端同时动刀**的一组。

- **只看一个数**：`dont_wait` 是否从 −0.007 降到 −0.004 以内（敢停、也敢试）
- **反指标**：`terminated_fraction > 0.18` 或 `episode_length < 850` → 它开始"乱赌"

---

## 2. 启动（四张卡并行）

脚本已随仓库提供（**新增文件，不改动任何项目代码**）：

```
scripts/parkour_variants/
├── launch_variant.py      # 单组启动器：--group G0|G1|G2|G3（含 --dry-run）
└── run_all.sh             # 一条命令拉起四组（各占一张卡）+ sidecar 清理守护
```

### 2.1 一条命令拉起四组

```bash
cd ~/Project/unitree/staris-mj

# 服务器：四组处理 G1..G4（默认就是这个集合）
GPUS="0 1 2 3" bash scripts/parkour_variants/run_all.sh

# 本机：对照组 G0（单独一条，跑在本机的 4090 上）
INSTINCT_STAIR_WIDTH=0.45 MUJOCO_GL=egl .venv/bin/python \
  scripts/parkour_variants/launch_variant.py --group G0 --num-envs 1024
```

> 本机只有一张卡，对照跑 1024 envs 即可（2048 会挤掉显存）；关键是**系数全默认**，env 数不影响对照的有效性。

`run_all.sh` 会自动做三件事：

| # | 动作 |
|---|---|
| ① | 设置 `INSTINCT_STAIR_WIDTH=0.45`、`MUJOCO_GL=egl`、`expandable_segments` |
| ② | 启动 **sidecar 清理守护**（每 60 s 删 `supermimic_state_*.pt`，只留 `model_*.pt`） |
| ③ | 每组一个进程，`CUDA_VISIBLE_DEVICES=<gpu>` 绑定到不同卡，日志写到 `~/parkour_variants/logs/G0..G3.out` |

### 2.2 先验证配置（不训练）

```bash
for G in G0 G1 G2 G3; do
  INSTINCT_STAIR_WIDTH=0.45 .venv/bin/python scripts/parkour_variants/launch_variant.py --group $G --dry-run
done
```

实测输出：

```
[G0] envs=2048 iters=300000 save=7500 resume=False | clearance=2.0 rise=2.0 var_sw=0.03 | is_alive=3.0 vp=-4.0 air=2.5 dont_wait=-1.5 | stair_width=0.45
[G1] envs=2048 iters=300000 save=7500 resume=False | clearance=5.0 rise=2.0 var_sw=0.03 | is_alive=3.0 vp=-4.0 air=2.5 dont_wait=-1.5 | stair_width=0.45
[G2] envs=2048 iters=300000 save=7500 resume=False | clearance=2.0 rise=2.0 var_sw=0.03 | is_alive=3.0 vp=-1.0 air=2.5 dont_wait=-0.8 | stair_width=0.45
[G3] envs=2048 iters=300000 save=7500 resume=False | clearance=2.0 rise=3.5 var_sw=0.02 | is_alive=3.0 vp=-4.0 air=4.0 dont_wait=-1.5 | stair_width=0.45
```

### 2.3 运行状态

```bash
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
ls -d logs/instinct_rl/g1_parkour_supermimic/*_v11_G*
tail -f ~/parkour_variants/logs/G0.out
```

停止：

```bash
pkill -f launch_variant.py
pkill -f 'supermimic_state'
```

## 3. 资源与时间

| 项 | 1024 envs（v9 实测） | **2048 envs（本方案）** |
|---|---:|---:|
| 显存/组 | ~14 GB | ~18–22 GB（需独占一张 ≥24 GB 卡） |
| 速度 | 1.1–1.7 it/s | 0.8–1.2 it/s |
| 300k 迭代 | — | **约 3.5–4.5 天/组** |

四组并行（4 张卡）→ **总墙钟约 4 天**；若串行（1 张卡）→ 约 16 天。

**OOM 降级顺序**：`--num-envs 1536` → `--agent.heightmap-resolution 0.05` → `--num-envs 1024`。

`wm_batch = 2048` 与 `num_envs` 无关（想象批次固定），所以 2048 envs 只增加仿真开销，不增加梯度内存。

---

## 4. 验收

### 4.1 中期（60k / 120k，每组各一次）

```bash
# v9 及四组都在 0.45 踏面上训练，评估必须带同样的 env var
INSTINCT_STAIR_WIDTH=0.45 .venv/bin/instinct-supermimic-eval-terrain \
  --checkpoint logs/instinct_rl/g1_parkour_supermimic/<run>/model_60000.pt \
  --levels 1 2 3 5 --envs-per-cell 8 --episode-length-s 20 --device cuda:0 \
  --out-dir eval_<group>_60k
```

### 4.2 终期（300k）

同上，把 checkpoint 换成 `model_300000.pt`，`--out-dir eval_<group>_300k`。

### 4.3 统一对比表

| 组 | `pyramid_stairs_inv` lv1 | lv2 | lv3 | lv5 | `stalled` | `dont_wait` | `landing_count` | `terminated` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **G0（本机对照）** | | | | | | | | |
| G1 净空加码 | | | | | | | | |
| G2 惩罚解绑 | | | | | | | | |
| G3 踏面偏好 | | | | | | | | |
| G4 摔倒更便宜 | | | | | | | | |
| 参考：v8@105k | 0.75 | 0.12 | 0.12 | 0.00 | 0.17–0.26 | −0.008 | 5,900 | 0.120 |

**成功判据（任一组达到即算突破）**：`_inv` **lv2（0.09 m）≥ 0.5**，或 **lv3（0.11 m）≥ 0.3**。

---

## 5. 判定矩阵

| 观测 | 结论 | 下一步 |
|---|---|---|
| G0 已能上台阶 | `swing_clearance` 足够 | 直接切 0.30 窄踏面做 Stage 2 |
| G1 明显最好 | 收益侧是瓶颈 | clearance → 7–8，并对 bonus 加 clamp 防"空踢" |
| G2 明显最好 | 惩罚是隐性阻力 | 永久 vp −1.0，复查 `undesired_contacts` |
| G3 明显最好 | 落点精度是瓶颈 | 切 0.30，`var_sw` 再降到 0.015 |
| G4 明显最好 | 失败代价太高 | 正式 `is_alive 2.0`，并放宽 termination 阈值 |
| 四组接近且都上不去 | 系数不是瓶颈 | 改用参考轨迹（shadowing 策略作教师 / 加台阶跟踪奖励） |

---

## 6. 清理与回滚

```bash
# 停止全部
pkill -f launch_variant.py
pkill -f 'supermimic_state_\*'

# 只留最后 5 个 model（每组）
for d in logs/instinct_rl/g1_parkour_supermimic/*_v11_G*/; do
  ls -1 "$d"model_*.pt | sort -t_ -k2 -n | head -n -5 | xargs -r rm -f
done

du -sh logs/instinct_rl/g1_parkour_supermimic/*
```

每个 run 的 `params/env.yaml` + `params/agent.yaml` 会自动记录**覆盖后**的系数，四组配置天然可复现。
