# G1 上下台阶训练记录（2026-11-22）

任务：在 `Instinct-Parkour-Target-Amp-G1-v0`（PPO + Wasabi AMP）的基础上，把地形换成 SSR 的三列楼梯
（`flat / stairs_up / stairs_down`），AMP 数据只保留 `parkour_motion_without_run_retargetted.npz`
单片段，并从 `g1_parkour/2026-11-15_22-33-22/model_20000.pt` 续训。

---

## 1. 当前交付物

| 项 | 值 |
|---|---|
| **首选检查点** | `logs/best_checkpoints/model_25000_parkour_stairs.pt`（24 条台阶试验 **19/24**，最优） |
| 次选 | `logs/best_checkpoints/model_26500_parkour_stairs.pt`（16/24；平地横向误差更小 0.009–0.011 m） |
| 第三 | `g1_parkour_stairs/2026-11-22_03-11-29/model_24500.pt`（15/24） |
| 摔倒 | 三个候选在 24 条试验中均 **0 次摔倒** |

复现评估：

```bash
PYTHONPATH=src MUJOCO_GL=egl /home/aimech/Project/unitree/InstinctMJ/.venv/bin/python \
  scripts/stairs/eval_stairs.py --task Instinct-Parkour-Target-Amp-Stairs-G1-v0 \
  --checkpoint logs/best_checkpoints/model_25000_parkour_stairs.pt \
  --terrains stairs_up,stairs_down --levels 0 --trials 6 --seconds 20 \
  --command straight --straight-speed 0.4
```

---

## 2. 判据与成绩单

`scripts/stairs/eval_stairs.py` 的通过条件（2026-11-22 定稿）：

- `peak` 判据：`up_peak = max(z) - z[0]`、`down_peak = min(z) - z[0]`，`|peak| >= 0.3 m`
  （早期用"结束时 dz"，但机器人爬上金字塔顶再从另一面下来会让 dz 回到 0，实测 13 个踏面却 dz −0.11）
- `treads >= 3`：踩到的不同踏面数
- `alt >= 0.7`：严格交替率（相邻两次落脚必须换脚）
- 不摔倒

**同一协议（6 trials × 2 地形 × 2 出生点 = 24 条）下的候选对比**

| 检查点 | 通过 | 说明 |
|---|---|---|
| `model_25000` | **19/24 (79%)** | 首选；此前 12 条那次也是 12/12 |
| `model_26500` | 16/24 (67%) | 平地横向误差更小（0.009–0.011 m） |
| `model_24500` | 15/24 (63%) | |
| 20000–23000（训练早期） | 1/4 – 4/12 | 基本不具备上台阶能力 |

**`model_26500` 的分场景明细（24 条）**

| 场景 | 通过 | 失败主因 |
|---|---|---|
| 上行，出生点距台阶 1.25 m | 5/6 | 一条 alt 0.67、treads 14 |
| 上行，出生点 0.35 m | 2/6 | alt 0.55–0.68 / 卡住后反复重置（eps 15–277） |
| 下行，出生点 1.25 m | 4/6 | alt 0.66–0.69（差 0.01–0.04） |
| 下行，出生点 0.35 m | 5/6 | 一条 alt 0.67 |

失败项几乎全部落在 **alt 0.62–0.69**（门槛 0.70）或 **laterr 0.05–0.22 m**（要求 ≤ 0.05 m），
**没有一次摔倒**，`peak` 也全部达标（上行 +0.43~+0.74、下行 −0.69~−0.89）。
换句话说：**爬得上去、下得来、稳；差的是"严格交替"和"横向偏差"。**

---

## 3. 任务构造（最终版本）

### 3.1 环境

`src/instinct_mj/tasks/stairs/config/g1/g1_parkour_stairs_cfg.py`：

```
instinct_g1_parkour_amp_final_cfg(play, shoe=True)     # parkour 原始奖励栈/网络/AMP
  → _apply_stairs_overrides            # 三列楼梯地形、命令范围、终止项、配额课程
  → _replace_motion_reference          # 单片段 AMP（parkour_only.yaml）
  → _rebalance_rewards_for_ppo         # 任务项权重重平衡
  → _add_foothold_rewards              # 落脚相关（沿用楼梯任务）
  → _add_gait_quality_rewards          # 本次新增：步态质量 10 项
  → _start_at_full_quota               # 跳过平地预热，直接 30/35/35
```

- 地形：`flat / stairs_up / stairs_down`，级高 0.10–0.20 m，踏面 0.35 m
- 命令：楼梯列 0.3–0.7 m/s，平地 0.15–1.0 m/s；`rel_standing_envs = 0.15`
- 终止项新增 `pelvis_low`（骨盆高于较高踝 < 0.35 m 即终止，防跪姿刷存活奖励）
- 地形课程：`terrain_levels_by_travel` + `stair_quota_stage`（**已改为 `stages=((0.0,(0.30,0.35,0.35)),)`**）

### 3.2 奖励（关键项）

| 项 | 权重 | 作用 |
|---|---|---|
| `track_lin_vel_xy_exp` / `track_ang_vel_z_exp` | 3.0 / 2.0 | 速度跟踪 |
| `is_alive` | 10.0 | 存活（原 7.0，实测总奖励为负会上调） |
| `swing_clearance` | **6.0** | 朝前方坎高的抬脚（v37 的 `swing_clearance_coef`） |
| `stagger_bonus` | 8.0 | 双支撑且双脚在不同踏面 |
| `valid_step` | **12.0**（`alternation_scale 3.0`） | 踩上新踏面；交替踩 = 4.0，同一只脚连踩 = 1.0 |
| `feet_spacing` | 0.8 | 双脚间距 25 cm（`exp(-((d-0.25)/0.05)^2)`） |
| `soft_landing_stairs` | 1.0 | 落到台阶面的 |v_z| 低（`vz_ref 0.8`） |
| `feet_clearance` | 0.5（原 2.0） | 平地抬脚基线，让位给 `swing_clearance` |
| `hover_penalty` | −4.0 | 滞空 > 0.12 m |
| `foot_heading_penalty` | −3.0 | 内八/外八（已扣 0.18 rad 默认外八） |
| `stride_symmetry_penalty` | −6.0 | 左右迈步距离对称 |
| `arm_symmetry_penalty` / `arm_amplitude_penalty` | −1.0 / −4.0 | 手臂对称、幅度限制（0.30 rad 死区，相对默认姿态） |
| `stand_still_penalty` / `lateral_velocity_penalty` | −8.0 / −6.0 | 静止不抖、无横向命令时不横移 |
| `dont_wait` / `stand_hop` / `flight_penalty` | −5.0 / −10.0 / −8.0 | 停顿、原地跳、双足腾空 |

---

## 4. 今天修掉的真实 bug（都有实测证据）

1. **平地预热课程在续训时把楼梯关掉了**（影响最大）。`staged_terrain_quota` 用
   `env.common_step_counter` 计步，48 000 步纯平地预热 = 2 000 轮，而**续训进程 counter 从 0 重开**。
   运行中的 run 到 21559 轮（counter 37 416）时 2 048 个 env **全在平地列**，所以
   `valid_step` / `stagger_bonus` / `soft_landing` / `foot_edge` 日志恒 0.0000——不是函数坏，是批次里没有台阶。
   修复：`_start_at_full_quota()` 把阶段表改成一步到位 `((0.0, (0.30,0.35,0.35)),)`，并保留该项用于补平缺额列。
   修复后 mean reward 327→3.75、回合 968→210（之前的高分全是"只在平地走"刷的）。
2. **`eval_stairs.py` 的 `_pin_cell` 被地形课程撤销**：钉住楼梯后 reset 时课程又把 30/35/35 重分配，
   于是"钉住的楼梯"其实跑在平地上（实测 root z 恒定 0.81 m 走 160 步）。修复：`cfg.curriculum = {}`（`--keep-curriculum` 可关）。
3. **`swing_clearance` 的 `lift` 忘了减脚踝偏移**：`ankle_roll_link` 在脚底上方 0.058 m，
   不减它会在摆动第一厘米就饱和，退化成"付钱给摆腿"。修复后该项占比从 2.4% 降到 1.6%。
4. **`arm_swing` 罚的是 `|q|` 而不是相对默认姿态的偏差**：默认 elbow 0.6 rad 就已超阈值，
   静止也扣 −0.17/步（占预算 21.8%）。用 `arm_amplitude_penalty` 替代，`arm_swing` 权重归 0。
5. **评估口径**：`--command walk` 会采样 ±1.17 rad/s 的 yaw 命令，"整段没动"是受命令转圈；
   改用 `--command straight --straight-speed 0.4`；通过判据从"结束 dz"改成"峰值"。

---

## 5. 试过但**无效**的（下一次别重复）

| 尝试 | 结果 |
|---|---|
| `alternation_penalty`（直接罚同脚连踩） | 好策略 −0.00142/步、坏策略 −0.00197/步，只有 1.4× 区分度 → 会白罚正常步态，权重设 0 |
| `foot_alternation_bonus`（用 `current_air_time`） | 恒 0：contact sensor 的 update 在 reward manager **之后**跑，奖励项里读到的是上一步缓冲 |
| 学习率 1e-3 → 5e-4 → 2e-4，`desired_kl 0.01 → 0.02` | 都没能阻止交替率下滑（v5 的 27000 = 2/12；v6 的 31000 = 0/12，而峰值一直正常） |
| `alternation_scale` 3.0 → 2.0 | 27000 = 5/12，与 3.0 的 9/12 无统计差别（eval 本身有 ±2~3 条抖动） |
| `climb_bonus` 势函数（历史） | 单腿跳（右 148 vs 左 9） |
| 加大 `stagger_coef`（历史） | 全面退化 |

**核心结论**：从 `model_26500` 继续训练会**稳定地**丢掉交替能力，与奖励系数、学习率都无关。
原因未确定，最可能是 PPO 在近平台策略上继续优化时找到"同一级踏面垫两步"这个更省力的局部解；
交替压力只来自 `valid_step` 这一条稀疏事件项（每千步十几次），压不住。

---

## 6. 剩余差距与建议

| 差距 | 现状 | 建议 |
|---|---|---|
| 严格交替率 | 0.62–0.89（门槛 0.70） | 交替信号要**稠密**：在单支撑相对对侧脚做"朝前上方抬起"的塑形，而不是事件计数 |
| 横向误差 | 0.02–0.13 m（要求 ≤ 0.05） | `foot_center_lateral` 目前已 −2.5；可改为对"落脚点横向偏离上一落脚点"的差分项 |
| 静止姿态蠕变 | −0.107 m / 5 s | 加 `base_height` 项（SSR 表 6 里是 0.4，target 0.800），或对骨盆高度做 IK 型约束 |
| 低速跟踪偏慢 | 0.6→0.496 m/s（83%） | 提高 `track_lin_vel_xy_exp` 权重或收紧 sigma（当前 std 0.5） |
| 上台阶出生点很近时卡住 | 2/6 | 这是 `pelvis_low`（0.35 m）在低姿态时反复终止；**已问用户是否放宽到 0.28，未回复前不改** |

---

## 7. 结论

- **能稳定上下台阶**：24 条试验 0 次摔倒，上行峰值 +0.43~+0.74 m、下行 −0.69~−0.89 m，踩到 5–15 个踏面。
- **平地行走可用**：速度跟踪 83%、tilt 0.04 rad、横向误差 1 cm 级、手臂对称轻摆。
- **不满足的判据**：严格双脚交替（0.62–0.89 vs 0.70 门槛）与跨级横向误差（5–13 cm vs 5 cm）。
- 最佳检查点已冻结，后续任何实验都不会覆盖它。
