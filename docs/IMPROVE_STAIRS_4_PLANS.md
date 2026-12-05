# 上下台阶无效：4 个**零代码改动**的改进方案

> 适用对象：`Instinct-Parkour-Target-Amp-SuperMimic-G1-v0`
> 约束：**不修改本仓库任何源码**，全部通过「CLI 参数」或「仓库外的 cfg 覆盖脚本」实现。

---

## 0. 现状与证据（基线 = `v7_scratch_r2` @ 35.8k）

| 指标 | 值 | 说明 |
|---|---:|---|
| `sim/terrain_level` | 5.95 | 课程已到 6，说明**平均**能爬 |
| `sim/terminated_fraction` | 0.175 | |
| `sim/landing_count` | 8,444 | 落地次数，**步频**代理 |
| `imagination/reward_term/foothold` | +0.0171（7.1%） | 落脚奖励已生效 |
| `imagination/reward_term/feet_air_time` | +0.0035（1.4%） | 偏小 |
| `imagination/reward_term/impact_velocity` | −0.0006 | 死区已生效 |
| `imagination/reward_term/toe_in_penalty` | −0.00035 | 反推内八 0.29°，**不是问题** |
| `imagination/reward_term/dont_wait` | −0.0081（3.3%） | **停滞偏多** |
| `style`（AMP） | +0.098（**40.5%**） | 预算最大项 |

### 为什么"上不去台阶"

四个力同时存在：

1. **AMP 拉力**：参考动作 83% 是平地行走，`style` 占 40% 预算 → 越像平地走路越赚钱，抬腿是"不像"。
2. **抬脚税**：`impact_velocity` 对"抬得高 → 落得快"收费（虽有 0.35 死区，17 cm 台阶落地 \(v_z\approx0.55\) 仍被罚）。
3. **落脚奖励对"上踏面"没有额外收益**：落平地与落踏面都拿 \(q\approx1\) 的摆动奖励；只有 `rise` 项给一点点，量级远小于前两项的成本。
4. **没有任何一项奖励"抬脚净空"**：抬 0.15 m 与抬 0.02 m 的奖励相同 → 优化器选省力的。

→ 策略的"最优解"就是**小碎步 + 不抬腿**。

---

## 共同前提

### (1) 奖励表可以在"仓库外"覆盖

`rl/supermimic/mdp.py` 用 `rm.get_term_cfg(n).weight / .params` 读取**同一张奖励表**，所以只要在调用 `launch_training` 之前改 `cfg.env.rewards["rewards"][term].weight/.params`，**仿真奖励与想象奖励会同时改变**，等价于改源码。

最小覆盖脚本（放在仓库外，例如 `/tmp/launch_planB.py`）：

```python
import dataclasses, tyro
from instinct_mj.scripts.instinct_rl.train import launch_training
from instinct_mj.tasks.parkour.config.g1.g1_parkour_target_amp_cfg import (
    instinct_g1_parkour_amp_final_cfg as make_env,
)
from instinct_mj.rl.supermimic.parkour.config import ParkourSuperMimicRunnerCfg

TASK = "Instinct-Parkour-Target-Amp-SuperMimic-G1-v0"
env  = make_env(play=False, shoe=True)
R    = env.rewards["rewards"]          # MultiRewardCfg 的 "rewards" 组

# ---- 按方案改这里 ----
R["impact_velocity"].params["vz_deadband"] = 0.55
R["feet_air_time"].weight = 3.0
R["joint_deviation_hip"].weight = -0.5
# ---------------------

agent = ParkourSuperMimicRunnerCfg()
agent.load_run = "/abs/path/logs/.../2026-11-07_16-00-30_v7_scratch_r2"
agent.load_checkpoint = "model_34000.pt"
agent.max_iterations = 300000
agent.save_interval = 5000
agent.run_name = "planB_lift"
agent.foothold_enabled = True
agent.heightmap_resolution = 0.025
agent.resume = True
launch_training(TASK, dataclasses.replace(env_cfg, agent=agent, num_envs=1024, device="cuda:0"))
```

> `params/env.yaml` 会把覆盖后的值原样记录下来，**可复现**。

### (2) `foothold` / `style` 的系数本身就在 agent cfg，**纯 CLI 就能改**

```bash
--agent.style-reward-coef 0.07
--agent.foothold-reward-coef 7.0 --agent.foothold-rise-coef 2.0
```

### (3) 通用注意

- 改奖励尺度后 critic 需要几百步适应；`critic/value_loss` 首值升高属正常。
- 续训会重置地形课程（`terrain_levels` 不入 sidecar），前 1–2k 迭代 `terrain_level` 从 1 爬回。
- **一次只改一个方案**，否则无法归因。

---

## 方案 A｜AMP 让位（最简单：1 个 CLI 参数）

### 目标
把 40% 的预算从"像 mocap 走路"里拿回来，交给台阶相关的项。

### 改动
```bash
--agent.style-reward-coef 0.07        # 0.15 → 0.07
```

### 预期效果
| | 现在 | 改后 |
|---|---:|---:|
| `style` 每步 | +0.098 | **+0.046** |
| `style` 占比 | 40.5% | **~23%** |
| 留给 task 的预算 | 59.5% | **77%** |

### 为什么有效
AMP 判别器的正样本是 379 s 里 83% 的平地行走；`style` 梯度（\(\partial r/\partial D\approx0.089\)/单位）与落脚奖励上限同量级。降权 = 允许"抬腿"这种 mocap 里罕见的姿态。

### 验收
- 40k 时 play：能否上 1–2 级
- 代理：`landing_count` 是否继续下降、`feet_air_time` 是否上升
- 反指标：`action_rate_l2`、`feet_slide` 若明显变差 → 步态变得毛糙，回 0.10

### 风险
步态可能变得"不自然"（抖动、摆臂乱）。若 sim2real 在意观感，最低别低于 0.08。

---

## 方案 B｜抬脚解绑（3 个参数，需覆盖脚本）

### 目标
把"抬脚"这件事的**边际成本**打到 0，并把它的**边际收益**提高 1 倍。

### 改动
```python
R["impact_velocity"].params["vz_deadband"] = 0.55   # 0.35 → 0.55（17cm 台阶落地不再罚）
R["feet_air_time"].weight = 3.0                     # 1.5 → 3.0
R["joint_deviation_hip"].weight = -0.5              # -1.0 → -0.5（重心转移更便宜）
```

### 量化后的账（单步，上 17 cm 台阶）
| 项 | 现在 | 改后 |
|---|---:|---:|
| `impact_velocity`（落地 \(v_z=0.55\)） | −0.020 | **0.000** |
| `feet_air_time`（0.4 s 摆动） | +0.0035 | **+0.007** |
| `joint_deviation_hip` | −0.0003 | −0.00015 |
| **抬脚净收益** | **−0.017** | **+0.007** |

### 为什么有效
这是唯一一项**直接给"抬脚"定价**的改动。前两项配合后，抬腿从"亏"变"赚"。

### 验收
- `imagination/reward_term/impact_velocity` 应接近 0（不是变负）
- `feet_air_time` 应到 **0.006–0.010（2.5–4%）**
- `landing_count` 应降到 **7,000 以下**

### 风险
死区 0.55 意味着"0.55 m/s 以内的落地都不罚"——真机上这已经算硬着陆。**缓解**：只放大死区、不要降权重（保持 −5.0），这样 >0.55 的重砸仍然重罚。

---

## 方案 C｜落脚奖励向"踏面"倾斜（4 个 CLI 参数）

### 目标
让"落在踏面上"比"落在台阶前的平地"**明显更值钱**，消除当前的等价关系。

### 改动
```bash
--agent.foothold-reward-coef 7.0        # 4.0 → 7.0
--agent.foothold-rise-coef 2.0          # 0.8 → 2.0
--agent.foothold-lateral-step-coef 0.25 # 0.5 → 0.25（别把必要的横向调整也罚死）
--agent.foothold-min-level 6            # 4 → 6（只在难地形塑形，早期不干扰）
```

### 量化后的账（单步）
| 情形 | 摆动项 | `rise`（×2.0×coef 7×dt） | 合计 |
|---|---:|---:|---:|
| 落在**台阶前的平地** | +0.056×1.75 ≈ 0.098 | 0 | **≈0.098** |
| 落在 **30 cm 高的踏面** | ≈0.098 | 0.30×2.0×1×7×0.02 = **0.084** | **≈0.182** |

**上台阶的收益 ≈ 落平地的 1.9 倍**（现在几乎相等）。

### 为什么有效
`q_swing` 只度量"落点下方平不平"，对"落点更高"无感；`rise` 是唯一区分二者的项，但它现在只有 +0.011（0.8 coef）。把 coef 与 rise 同时提到 7.0/2.0 后，它才够和"留在平地"的收益拉开差距。

### 验收
- `foothold` 占比应从 7.1% 升到 **12–16%**
- `landing_count` 下降、`safe_landing` 不降
- 若 `track_lin_vel_xy_exp` 明显下降（<0.04）→ foothold 抢了跟踪的预算，把 coef 退回 5.0

### 风险
落脚项过强会让机器人"只顾踩准、不管走快"。用 `track_lin` 占比（应维持 18% 以上）当护栏。

---

## 方案 D｜两阶段课程（先松后紧，不改代码，只改 launch 顺序）

### 目标
第一阶段只求"敢抬腿、能上去"，第二阶段再把它打磨成"稳"。避免一次性把所有严格约束都加上去。

### Stage 1（从 `model_34000.pt` 续训到 60k）
```
style_reward_coef        0.07        （方案 A）
impact vz_deadband       0.55        （方案 B）
feet_air_time weight     3.0         （方案 B）
joint_deviation_hip      -0.5        （方案 B）
foothold_reward_coef     7.0         （方案 C）
foothold_rise_coef       2.0         （方案 C）
dont_wait weight         -0.8        （从 -1.5 放宽，鼓励在台阶前试错）
```

### Stage 2（60k → 300k，从 Stage 1 的 checkpoint 续训）
```
style_reward_coef        0.12        （回调，恢复自然度）
impact vz_deadband       0.35        （收紧，要求软着陆）
feet_air_time weight     2.0         （回调）
dont_wait weight         -1.5        （恢复抗停滞）
foothold_reward_coef     5.0         （回调，别让落脚主导）
```

### 为什么有效
单一静态权重很难同时满足"早期探索"和"后期稳定"。`weight_curriculum` 只覆盖 `toe_in_penalty` 一项；两阶段把其余项也做成"课程"，但不需要写代码。

### 验收
| 阶段 | 判据 |
|---|---|
| Stage 1 末（60k） | play 能连续上 **2–3 级**；`landing_count` < 7k |
| Stage 2 末（120k） | 连续上 3 级且 `terminated_fraction` < 0.12；`foothold` 回到 7–9% |

### 风险
两次改动尺度 → 两次 critic 适应期（各 300–500 迭代）。可接受。

---

## 推荐执行顺序

| 顺序 | 做什么 | 时间成本 | 信息量 |
|---|---|---|---|
| **1** | **方案 A**（1 个参数，纯 CLI） | 一次 40k 的 play 验证 | 判断 AMP 是不是主因 |
| **2** | **方案 C**（4 个 CLI 参数） | 同上 | 判断"落点收益不足"是不是主因 |
| **3** | **方案 B**（3 个覆盖参数） | 同上 | 判断"抬脚税"是不是主因 |
| **4** | **方案 D**（A+B+C 分两阶段） | 60k+60k | 最终方案 |

> 如果只想跑一次：直接上 **方案 D 的 Stage 1**（A+B+C 全开），它把三个已确认的阻力一次拆掉。

---

## 统一验收标准（play，`--terrain-type pyramid_stairs --terrain-rows 10 --terrain-level 5`）

| 检查 | 通过 |
|---|---|
| 手柄回中 5 秒 | 脚**不离地**（不原地踏步） |
| 上台阶 | 连续 **2 级以上**不摔 |
| 落脚 | `--foothold-viz` 的预测落点出现在**踏面上** |
| 姿态 | 不横踩、机身不转 90° |

## 回滚

所有改动都在 launch 参数/脚本里，**没有文件被修改**：

- 想回基线：直接用原命令从 `v7_scratch_r2/model_34000.pt` 续训
- 想对比：每个方案各自一个 `run-name`，`params/env.yaml` 记录完整系数
