# 怎么看 G1 Parkour SuperMimic 的 TensorBoard —— 以及"上下台阶为什么差"

对象 run：`logs/instinct_rl/g1_parkour_supermimic/2026-11-03_23-18-35_ssr_foothold_v2`
（1024 环境、从 0 训练、每 5000 次迭代保存、上限 300000，`--foothold-enabled True --heightmap-resolution 0.025`）。

本文只讲**怎么读**和**怎么判断**，不替代逐地形评估。文中所有数字都取出自本仓库的 run 或
`analysis_ssr_20261101/baseline_eval/results.csv`，可以自己复核。

---

## 0. 五分钟版

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/tensorboard --logdir logs/instinct_rl/g1_parkour_supermimic/2026-11-03_23-18-35_ssr_foothold_v2 --port 6006
```

先只看四条线，按顺序：

| 顺序 | 曲线 | 想回答的问题 | 期望 |
|---|---|---|---|
| 1 | `wm/err_8step`、`latent_gap/step_32_pred` vs `_copy` | 想象是否可信 | 8 步误差下降并稳定，预测优于"保持当前 latent" |
| 2 | `sim/terrain_level`、`sim/reward`、`sim/terminated_fraction` | 课程与任务是否在推进 | 等级上升、奖励上升、失败率下降（三者会互相牵制） |
| 3 | `foothold/heldout_error_m`、`sim/safe_landing` | 落脚预测/支撑质量 | 误差下降；safe_landing 上升 |
| 4 | `sim/target_step_rad`、`sim/target_accel_rad_s2` | 动作是否抖 | 下降后稳定 |

**一眼判断"台阶还不行"的组合**：`sim/terrain_level` 卡在 ~6、`sim/safe_landing` 在 0.89–0.91 抖动、
`foothold/heldout_error_m` 在 2.8–3.1 cm 平台、`sim/target_accel_rad_s2` 仍在 400 rad/s² 量级。
这四条同时出现时，继续同配置多训大概率只是重复旧 run 的饱和曲线（本项目 15 万→30 万步就是这样）。
本 run 在约 1.0×10^5 次迭代时恰好落在这个形态：heldout ≈3.1–3.3 cm、safe_landing ≈0.89
（单窗口在 0.87–0.91 之间跳）、support ≈0.92、level ≈6.0、accel ≈400–410 rad/s²。

---

## 1. 这个 run 里都有什么

```
2026-11-03_23-18-35_ssr_foothold_v2/
├── events.out.tfevents.*        # TensorBoard 标量（下面所有 tag）
├── params/agent.yaml            # 训练超参快照（含 foothold_* 全部开关）
├── params/env.yaml              # 环境/地形/奖励权重快照
├── git/*.diff                   # 启动时的代码 diff（复现用）
├── model_5000.pt …              # 部署用检查点（策略+编码器+normalizer），每 5000
├── supermimic_state_5000.pt …   # 训练状态：世界模型/critic/style/预测器/优化器/更新计数
└── eval_parkour/                # 如果你跑过逐地形评估才会出现（results.csv + 每档 JSON）
```

- **横轴 step = 训练迭代（iteration）**，不是仿真步。`perf/sim_steps` 才是累计仿真步：本 run 在
  第 99950 次迭代时是 **2.56×10^8**，即平均每次迭代 ≈ 2560 个环境步（1024 环境 × ~2.5）。
- 本次 `log_interval = 50`：所有曲线**每 50 次迭代一个点**，所以一条 100 点的曲线只覆盖 5000 次迭代。
  比较趋势时至少取 100–200 点（5k–10k 迭代）。
- 保存节奏 5000 → 逐地形评估时可直接对应到 `model_5000.pt … model_300000.pt`。
- `supermimic_state_*.pt` 里的 `foothold` 条目才是预测器权重（`model_*.pt`/ONNX 里没有）。

---

## 2. 指标字典（按"它回答什么问题"分组）

代码位置：`src/instinct_mj/rl/supermimic/parkour/runner.py::learn`（记录）与 `collect`/`wm_update`/
`policy_update`（计算）。单位与定义如下。

### A. 世界模型与深度编码（"想象像不像真的"）

| tag | 含义 | 判读 |
|---|---|---|
| `wm/loss` | 世界模型总损失（状态 + 接触 BCE 的加权） | 单调下降后平坦，不用于横向比较不同架构 |
| `wm/err_8step` | 8 步 rollout 的**归一化**状态误差（按各分量 std） | 越低越好；本仓历史：0.6→0.30；v2 在 0.29–0.33 |
| `wm/contact_bce` | 足部接触预测 BCE | 缓慢下降；>1.0 说明接触很难预测（台阶/边缘正是这种） |
| `latent/err_window` / `latent/err_8step` | 深度 latent 的窗口/8 步误差 | 与 `latent_gap/step_8_*` 一起看 |
| `latent/recon_l1` | 深度重建 L1（编码器自监督） | 下降即编码器在学 |
| `latent_gap/step_{1,8,16,32}_pred` | 留出环境下 32 步 latent 预测误差 | 主指标之一 |
| `latent_gap/step_{…}_copy` | 同上，但"复制当前 latent"的基线 | **`_pred` 必须低于 `_copy`**，否则视觉预测无用 |
| `fail/bce_train` | 失败（termination）预测头 BCE | 下降表示世界模型开始能预判摔倒 |

### B. 策略 / 价值 / 风格（"优化目标是否健康"）

| tag | 含义 | 判读 |
|---|---|---|
| `policy/loss` | BPTT 策略损失 | 前 `wm_only_iters`（本 run = 500）次迭代为 `nan`，属正常 |
| `critic/value_loss` | 价值回归损失 | 同上 |
| `policy/grad_norm` | 梯度范数（裁剪前） | 突然爆到 1e2 以上要警惕 |
| `imagination/reward` | 想象轨迹上的**每秒**奖励 | 参考量级 10–12.5/s |
| `imagination/survival` | 想象轨迹的预测存活概率 | **⚠ 这是世界模型的乐观预测，不是真实成功率**；v2 在 0.99 |
| `style/d_policy` / `style/d_reference` | 判别器对策略/参考动作窗口的 logit | 两者接近 0 表示判别器分不清（风格项已饱和）；差距过大表示风格项在主导 |
| `fail/bce_train` | 见上 | |

### C. 仿真任务（"真实环境里发生了什么"——最可信的一组）

| tag | 含义 | 判读 |
|---|---|---|
| `sim/reward` | **每秒**仿真任务奖励（原始 `sum(weighted terms)`） | 上升后饱和；与 `imagination/reward` 不可直接比较（不同状态分布） |
| `sim/analytic_reward_abs_gap` | 解析奖励 vs 仿真奖励的**绝对差/秒** | 世界模型偏差的代理；本仓历史 0.32→0.18；v2 约 0.16 |
| `sim/episode_length` | 回合长度（控制步） | 越长越稳；梯度下降同时会拉长它 |
| `sim/terminated_fraction` | 已结束回合里"失败终止"的比例 | 越低越好；v2 早期 0.34 → 0.05–0.12 |
| `sim/terrain_level` | **所有环境**的地形等级均值（初始化上限 `max_init_terrain_level=5`） | 见 §4.1：均值 ≠ 台阶等级 |
| `sim/action_second_difference` | `mean((a_t-2a_{t-1}+a_{t-2})²)`（未加权） | 平滑性；只在开启落脚/平滑项时记录 |
| `sim/target_step_rad` | 目标关节一阶差分的 RMS（rad） | 抖动；本仓 ~0.08–0.11 |
| `sim/target_accel_rad_s2` | 目标关节二阶差分的 RMS（rad/s²） | 抖动；本仓 ~230–410 |

### D. 落脚预测与支撑（SSR 模块，训练期）

| tag | 含义 | 判读 |
|---|---|---|
| `foothold/heldout_error_m` | 留出环境上预测落点与**真实首触位置**的平均距离（m） | 主指标；本仓饱和在 2.8–3.1 cm |
| `foothold/train_error_m` | 训练环境上的同一误差 | 与 heldout 接近 ⇒ 不是过拟合，是信息/标签上限 |
| `foothold/sigma_m` | 预测的高斯 σ 均值 | 应与误差同量级（σ≈误差 ⇒ 校准良好） |
| `foothold/heldout_2sigma_coverage` | 误差 ≤ 2σ 的比例 | 目标 0.95；0.89–0.91 表示略偏自信 |
| `foothold/nll` | 高斯 NLL | 与 σ 联动，不要单独解读 |
| `foothold/valid_fraction` | 每个采样批次里"有有效未来触地标签"的（环境×脚）比例 | 本仓 ~0.33：只有正在摆动的脚才有标签 |
| `foothold/validation_valid` | 留出环境上的有效样本数 | <32 时关闭验证（`heldout_error_m` 会缺失） |
| `foothold/guidance_scale` | 引导强度 0→1（课程等级、≥1000 次更新、留出误差 ≤8 cm、2000 次更新斜坡） | =1 表示"完全开启"；=0 表示当前没有摆动引导 |
| `sim/landing_support` | **首触时刻**落地脚脚底 patch 的硬支撑比例（0–1） | 所有地形平均；本仓 0.90–0.94 |
| `sim/safe_landing` | 上述支撑 ≥0.75 的落点比例 | 所有地形平均；本仓 0.87–0.91 |
| `sim/landing_count` | 该日志窗口内"首次触地"事件数（含左右脚） | **窗口内求和**（窗口步长固定，所以它≈每步落地频率×窗口）：早期 1.7 万、后期 ~6000，说明步态变"整"了；不要当成功/失败数 |

### E. 想象奖励的分项（"策略到底被什么驱动"）

`imagination/reward_term/<term>`：每个奖励项的**加权后每步**贡献（×50 ≈ 每秒）。重点看：

- `track_lin_vel_xy_exp`、`track_ang_vel_z_exp`、`heading_error`、`dont_wait`：前进/转向；
- `feet_at_plane`、`feet_flat_ori`、`feet_slide`、`feet_close_xy`、`feet_air_time`：足部行为；
- `stand_still`、`stand_vel_penalty`、`is_alive`、`p_fail_mean`：保守/生存项；
- `foothold`：SSR 落脚项（`w=0.25`，×dt）；`style`：AMP 风格项；
- `action_smoothness`：动作二阶平滑惩罚。

### F. 性能

`perf/it_per_s`（~2.3）、`perf/lr`、`perf/sim_steps`、`perf/wall_h`、`perf/max_mem_gb`（~14.4 GiB）。

---

## 3. 判读顺序：三层，别跳

### 第一层：想象 → 现实没有断裂

```
wm/err_8step ↓ 且稳定   —— 否则 BPTT 优化的是"另一个世界"
latent_gap/step_32_pred < latent_gap/step_32_copy
fail/bce_train ↓        —— 失败头开始能预判摔倒
sim/analytic_reward_abs_gap ≤ 0.2/s
```

一旦这一层坏了（例如换随机化、换摩擦、换地形分辨率后 `wm/err_8step` 跳到 >1），
后面的 `imagination/*` 全部不可信，**只看 `sim/*`**。

### 第二层：任务与课程

```
sim/reward ↑（本仓 ~6.6/s 饱和）
sim/terminated_fraction ↓（本仓 0.34 → 0.05–0.12）
sim/episode_length ↑（本仓 ~790 → ~990 控制步）
sim/terrain_level：确认"卡在几级"，并对照 params/env.yaml 的地形列映射
```

注意 `sim/reward` 的分母是时间：它是"每秒"奖励，回合变长后总奖励上升会更明显，
所以要同时看 `episode_length` 和 `terminated_fraction`，避免把"活得更久"误读成"动作更好"。

### 第三层：落脚与抖动

```
foothold/heldout_error_m ↓（平台 = 信息上限）
foothold/heldout_2sigma_coverage → 0.95
foothold/guidance_scale = 1（引导真正开启）
sim/landing_support ↑ / sim/safe_landing ↑（>0.95 / >0.92 才算明显好于历史）
sim/target_step_rad ↓、sim/target_accel_rad_s2 ↓
```

**噪声带（重要）**：对 100 点窗口（=5000 次迭代）统计，旧 run 末期的波动为
`landing_support` σ≈0.005（0.924–0.952）、`safe_landing` σ≈0.007（0.892–0.932）、
`heldout_error_m` σ≈0.26 cm（2.3–3.5 cm）。
**因此：support 差 <0.01、safe_landing 差 <0.015、误差差 <0.3 cm 都算噪声**，不要当成"变好/变坏"。

---

## 4. 台阶专项：为什么"上下台阶"不好

### 4.1 先分清"上台阶"和"下台阶"，`sim/terrain_level` 做不到这件事

`sim/terrain_level` 是 1024 个环境的**均值**，而且初始化上限是 5（`max_init_terrain_level=5`），
所以它在训练早期主要由**初始化分布 + 自动升降级**决定，不是能力指标；均值停在 6 也**不说明**台阶到了 6 级。
台阶只是地形生成器里的少数列：`pyramid_stairs`、`pyramid_stairs_high`、`pyramid_stairs_inv`、
`pyramid_stairs_inv_high`。

真正的证据在逐地形评估（`instinct-supermimic-eval-terrain`，固定 (地形, 等级) 网格）。下面是
`2026-10-31_22-28-22_supermimic/analysis_ssr_20261101/baseline_eval/results.csv`
（150k 检查点、每格 2 个环境、20 s、固定种子）里台阶四行的实测：

| 地形 | 等级 | complete | failed | stalled_when_commanded | 结论 |
|---|---:|---|---:|---:|---|
| `pyramid_stairs`（上） | 2/5/8 | 1.00 / 1.00 / 1.00 | 0 | 0.039 / 0.021 / 0.011 | 通过 |
| `pyramid_stairs_high`（上，高） | 2/5/8 | 1.00 / 1.00 / 1.00 | 0 | 0.012 / 0.036 / 0.070 | 通过 |
| `pyramid_stairs_inv`（下） | 2/5/8 | **0.00 / 0.00 / 0.00** | 0.5 / 0 / 0 | **0.153 / 0.230 / 0.262** | 不敢下、磨蹭 |
| `pyramid_stairs_inv_high`（下，高） | 2/5/8 | 0.50 / 1.00 / 0.50 | 0.5 / 0 / 0 | 0.030 / 0.192 / **0.342** | 4 级起明显退化 |

所以：**上台阶基本没问题，短板是下台阶**，尤其是"下台阶时被命令前进却在原地磨蹭"：
`pyramid_stairs_inv` 的 `stalled_when_commanded` 从 2 级的 **15.3%** 升到 8 级的 **26.2%**，
`pyramid_stairs_inv_high` 在 8 级达到 **34.2%**；而 `complete` 在 `pyramid_stairs_inv` 上三档都是 0。
你看到的"上下台阶不好"，更准确的描述是"下台阶的下降决策与边缘落脚不好"。
字段定义见 `src/instinct_mj/scripts/supermimic/evaluate_parkour_terrain.py`。

### 4.2 七个原因（每条都给"看哪条曲线 + 如何确认"）

① 是数据层面的前提（聚合曲线看不出台阶），② 是"预测器本身"，
③④ 是"训练信号与真实世界不一致"，⑤⑥ 是"策略行为层"，⑦ 是本次从日志里直接测到的"信号占比"。
如果只能查一条，先查 ⑦（脚本 30 秒），再查 ①（逐地形评估）。

**① 课程均值掩盖 + 台阶样本稀疏（最容易被忽略）**

- 现象：`sim/terrain_level` 停在 6，看起来"课程饱和"；其实各列差异很大。
- 机制：课程按环境各自升降级，均值和逐地形通过率无关；台阶只占 1024 个环境的一部分。
- 确认：跑逐地形评估（§5.3），看 `pyramid_stairs_inv*` 的 `complete / stalled_when_commanded`。
- 影响：所有 `sim/*` 聚合指标都被平地/rough 稀释（见 ④）。

**② 落脚预测精度停在"信息上限"，且只监督摆动脚**

- 现象：`foothold/heldout_error_m` 2.8–3.1 cm 平台，`train_error_m` 与之几乎相等
  （旧 run 2.77 vs 2.83 cm），`sigma_m` ≈ 2.6–3.0 cm，`2σ coverage` 0.89–0.91。
- 机制：① 训练/留出误差相等 ⇒ 不是过拟合，是"输入信息 + 标签中未来动作噪声"决定的下界；
  ② G1 鞋底 20×7 cm、踏面 25–30 cm，**3 cm 误差相当于鞋底宽度的 40%**，足以把落点从踏面推到边缘；
  ③ `valid_fraction≈0.33`：只有摆动脚有标签，支撑相的预测点没有监督（与 SSR 一致，所以可视化里
  支撑相的点只作参考）。
- 确认：`train_error_m` 与 `heldout_error_m` 的差；`sigma_m` 是否与误差同量级。
- 备注：v2 已把 SSR privileged state 里的"每只脚 2.5 cm 高度图 + 脚部速度"补进输入（328→640 维），
  这条曲线是否**低于 2.8 cm** 就是 v2 的主要验收点。

**③ 想象支撑判定对"边缘"偏乐观（训练信号与真实结果不一致）**

- 现象：`sim/safe_landing` 在 0.87–0.91 徘徊、`sim/landing_support` 0.91–0.94，
  两者"看起来还行"，但下台阶的 `stalled` 在恶化。
- 机制：`SoleSupport.deficiency(..., imagined=True)` 把落地脚底放在**脚底 patch 内的最高地形**
  （论文 Eq. 2 的 `h_f(p)=max_k h_k(p)`），再对 2σ 的 9 个高斯节点取期望。
  预测点在踏面边缘时，"取最高点"会把"半只脚悬空"评成"可踩"。
- 确认：`imagination/reward_term/foothold`（想象）与 `sim/safe_landing`（真实首触硬判据）
  的趋势是否一致；若想象项升、真实项不升，就是它。
- 注意：这是**论文定义**，改它等于改奖励语义，需要单独实验，不能顺手改。

**④ 世界模型太乐观，BPTT 看不到台阶的真实失败**

- 现象：`imagination/survival` ≈ **0.993**，而真实 `sim/terminated_fraction` 是 **0.05–0.12**；
  `wm/err_8step` 0.29–0.33，`sim/analytic_reward_abs_gap` ≈0.16/s。
- 机制：BPTT 在"想象"里优化 32 步，想象里几乎不会摔 ⇒ 台阶边缘的真实惩罚（摔倒、脚悬空）
  很难进入梯度；策略于是学到"在想象里可行"的下台阶方式。
- 确认：把 `imagination/survival` 与同窗口 `sim/terminated_fraction` 画在一起；若差距长期 >0.85，
  说明想象没有覆盖失败模式。

**⑤ 奖励结构让"停在台阶前"变成划算的选择**

- 现象：`sim/reward` 6.6/s 饱和、`episode_length` 上升、`terminated_fraction` 下降，
  但逐地形 `stalled_when_commanded` 在下台阶上升（`pyramid_stairs_inv` 15%→26%，
  `pyramid_stairs_inv_high` 8 级 34%）。
- 机制：若 `imagination/reward_term/*` 里 `is_alive`、`stand_still`、`stand_vel_penalty`、
  `feet_at_plane`、`feet_flat_ori` 的合计权重相对 `track_lin_vel_xy_exp`/`dont_wait` 偏大，
  策略"多站一会儿、慢慢挪"就能拿到大部分奖励；而 `dont_wait` 只在 `v_cmd>0.3` 且 `v<0.15` 时罚，
  下台阶前的犹豫恰好落在这个缝里（速度刚好在 0.15 附近）。
- 确认：用 §5.2 的脚本导出最近一条日志的 `imagination/reward_term/*`，算每项占比，
  比较 `track_lin_vel_xy_exp + dont_wait` 与 `is_alive + stand_*` 的比值。

**⑥ 目标关节仍然很"抖"，下台阶第一步就偏**

- 现象：`sim/target_step_rad` 0.10–0.11 rad、`sim/target_accel_rad_s2` 380–410 rad/s²
  （旧 run 30 万步时 0.112 rad / 407 rad/s²，**没有改善**）；`action_smoothness_coef=0.06` 已开启。
- 机制：下台阶是"短时高频"动作（收腿、放脚、重心切换），抖动直接变成落点误差；
  而预测器输入含上一动作 `a_{t-1}`，动作抖 → 预测抖 → 引导信号抖。
- 确认：`target_accel_rad_s2` 与 `safe_landing` 的窗口级负相关；play 里用 `--foothold-viz True`
  直接看摆动脚箭头是否来回跳。

**⑦ 落脚项在总奖励里只占 ~1.6%，梯度被"活着 + 风格"淹没（本次实测）**

用 §5.2 的脚本导出本 run 约 10 万步时的想象奖励构成（×50 = 每秒）：

| 项 | / 步 | / 秒 | 说明 |
|---|---:|---:|---|
| `style`（AMP） | +0.101 | **+5.06** | 风格奖励，权重 0.15 |
| `is_alive` | +0.060 | **+3.00** | 固定项，只要不终止就给 |
| `track_lin_vel_xy_exp` | +0.050 | +2.50 | 前进追踪 |
| `track_ang_vel_z_exp` | +0.038 | +1.88 | 转向追踪 |
| **`foothold`** | +0.0039 | **+0.196** | SSR 落脚项（权重 0.25 × dt） |
| `stand_still` | +0.0039 | +0.197 | 静站奖励 |
| `dont_wait` | −0.0019 | −0.096 | 只罚 `v_cmd>0.3 且 v<0.15` |
| `feet_slide` / `feet_flat_ori` | −0.0010 / −0.0009 | −0.051 / −0.047 | 足部几何 |
| `action_smoothness` | −0.00006 | −0.003 | 二阶平滑 |
| 合计（`imagination/reward`） | — | ≈12.3 | |

两个可以直接读出来的事实：

1. **`foothold` 的理论上限只有 0.25/s**（权重 0.25 × dt），实测 0.196/s ⇒ 平均
   `exp(−ρ²/0.0625)≈0.78`（即平均 ρ≈0.12，"大部分落点看起来还行"）。
   与 `is_alive`(3.0) + `style`(5.06) 相比，**它在总奖励里约占 1.6%**。
2. 论文里这个权重是在它自己的奖励集合下调出来的；搬到本仓库的奖励集合（风格项 0.15 + 生存项）
   后，落脚项的相对份额被压得更低。**预测器再准，也很难在这种配比下改变下台阶的行为**。

- 确认：跑一次 §5.2 的脚本，看 `foothold` 占比是否长期 <3%。
- 若要改：这是**奖励权重实验**，必须做对照（同迭代、同地形等级的逐地形评估），
  不能只看训练奖励——权重一动，总奖励曲线就没有可比性了。

### 4.3 一个反直觉的坑：v2 的留出误差"先小后大"

| 迭代 | `foothold/heldout_error_m` | `sim/terrain_level` | `sim/safe_landing` |
|---:|---:|---:|---:|
| 5 000 | **1.89 cm** | 6.45 | 0.895 |
| 20 000 | 2.98 cm | 5.94 | 0.857 |
| 40 000 | 3.58 cm | 5.96 | 0.878 |
| 60 000 | 2.93 cm | 6.06 | 0.905 |
| 80 000 | 3.18 cm | 5.97 | 0.909 |
| 99 000 | 3.14 cm | 6.06 | 0.870 |

第 5k 步的 1.89 cm **不是**"那时更准"：那时策略还很差（几乎不抬脚、在平地上磨），
样本容易、地形分布也不同。**落脚误差只能在"同等地形等级 + 同等策略水平"下比较**，
否则改用逐地形评估里的真实落脚指标。

---

## 5. 实操：三条命令 + 一个取数脚本

### 5.1 启动 TensorBoard

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/tensorboard \
  --logdir logs/instinct_rl/g1_parkour_supermimic/2026-11-03_23-18-35_ssr_foothold_v2 \
  --port 6006
```

- **Smoothing 调到 0 或 0.1**：默认 0.6 会把 3 cm 的差别抹平，让你误以为曲线很平。
- 关掉 "Ignore outliers in chart scaling"，否则 spike 被裁掉。
- 想和旧 run 叠加：`--logdir_spec v2:logs/.../2026-11-03_23-18-35_ssr_foothold_v2,old:logs/.../2026-11-02_21-35-22_ssr_foothold_resume`。
- 顺带看一眼 `params/agent.yaml`（本 run 的超参快照）和 `git/*.diff`，否则你不知道这条曲线是哪版代码跑出来的。

### 5.2 不开 TensorBoard 也能取数（写报告用这个）

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/python - <<'PY'
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

RUN = "logs/instinct_rl/g1_parkour_supermimic/2026-11-03_23-18-35_ssr_foothold_v2"
acc = EventAccumulator(RUN, size_guidance={"scalars": 0}).Reload()
PICKS = (5000, 25000, 50000, 100000, 150000, 200000, 300000)
KEYS = ["wm/err_8step", "foothold/heldout_error_m", "foothold/train_error_m", "foothold/sigma_m",
        "foothold/heldout_2sigma_coverage", "foothold/guidance_scale", "foothold/valid_fraction",
        "sim/terrain_level", "sim/reward", "sim/episode_length", "sim/terminated_fraction",
        "sim/landing_support", "sim/safe_landing", "sim/target_step_rad",
        "sim/target_accel_rad_s2", "imagination/survival", "imagination/reward"]  # fmt: skip

def series(tag):
    s = {e.step: e.value for e in acc.Scalars(tag)}
    st = np.array(sorted(s))
    return st, np.array([s[i] for i in st])

def pick(st, v, q, tol=2 * 50):  # tol = 2 * log_interval
    i = int(np.argmin(abs(st - q)))
    return f"{v[i]:9.4f}" if abs(st[i] - q) <= tol else "        —"

print(f"{'tag':34s}" + "".join(f"{q:>9d}" for q in PICKS))
for k in KEYS:
    st, v = series(k)
    print(f"{k:34s}" + "".join(pick(st, v, q) for q in PICKS))

print("\n--- 最近 100 个采样（= 5000 次迭代）---")
for k in KEYS:
    _, v = series(k)
    print(f"{k:34s} mean {v[-100:].mean():9.4f}  std {v[-100:].std():8.4f}  "
          f"vs prev100 {v[-100:].mean() - v[-200:-100].mean():+8.4f}")

print("\n--- 想象奖励构成（最新一条，per step / per second）---")
for tag in sorted(acc.Tags()["scalars"]):
    if tag.startswith("imagination/reward_term/"):
        val = acc.Scalars(tag)[-1].value
        print(f"{tag.split('/')[-1]:28s} {val:+10.5f} {val * 50:+9.3f}")
PY
```

> `×50` 是因为控制频率 50 Hz（`dt=0.02 s`）：`imagination/reward_term/*` 是**每控制步**的加权值，
> `sim/reward` 是**每秒**值，两者只有在乘除 `dt` 后才可比。

### 5.3 看台阶只能用逐地形评估

```bash
# 单点评估（10 地形 × 3 等级 × 4 格 = 120 环境，每环境 1 个 20 s 回合，固定种子）
.venv/bin/instinct-supermimic-eval-terrain \
  --checkpoint logs/instinct_rl/g1_parkour_supermimic/2026-11-03_23-18-35_ssr_foothold_v2/model_50000.pt

# 跟着训练自动评（每 5 个检查点 = 每 25k 迭代），结果追加到 <run>/eval_parkour/results.csv
.venv/bin/instinct-supermimic-eval-terrain \
  --run-dir logs/instinct_rl/g1_parkour_supermimic/2026-11-03_23-18-35_ssr_foothold_v2 \
  --every 5 --watch
```

输出每行是一个 (地形, 等级) 格：`complete`（到达目标且未失败）、`failed`、
`stalled_when_commanded`（被命令 >0.3 m/s 但根速 <0.15 m/s 的步占比）、`net_target_progress`、
`mean_steps`、各终止项计数。**看台阶就盯 `pyramid_stairs_inv*` 的 `complete` 与 `stalled`。**

只看落脚质量（不关心目标点）时用 play 可视化：

```bash
.venv/bin/instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file <run>/model_50000.pt --num-envs 1 \
  --gamepad True --viewer native --foothold-viz True --no-obs-noise True \
  --terrain-type pyramid_stairs_inv --terrain-level 3
```

`--terrain-type/--terrain-level` 直接把机器人放到指定地形格子（见 §4.1 的列名），这样不必在随机地形里
碰运气找楼梯；play 默认只有 4 个难度行（`--terrain-level 0..3`），要复现训练里的高等级下台阶就加
`--terrain-rows 10`。启动时会打印列号和实际出生点，例：
`[INFO] env 0 spawns on pyramid_stairs_inv (column 5), level 3, origin [12.0, 4.0, -1.36]`。

（新 run 的 `exported/` 目录还不存在，所以这里直接从 `model_*.pt` 载入 PyTorch 策略；
若想用 ONNX 播放，先跑一次 `--export-onnx True` 生成导出文件，再加 `--use-onnx True`。）

摆动相的橙色/青色箭头是预测落点，矩形颜色是想象支撑（绿好红差），半透明圆盘是 2σ。
下台阶时若箭头落在踏面边缘或下一级踏面上，就是 §4.2② 的直接证据；
若箭头本身来回跳，就是 §4.2⑥。

---

## 6. 示范：用本 run 的真实数字做一次判读

数据取自本 run 的 `events.out.tfevents.*`（`log_interval=50`，每格为就近采样点）：

| 迭代 | 5 000 | 20 000 | 40 000 | 60 000 | 80 000 | 99 000 |
|---|---:|---:|---:|---:|---:|---:|
| `wm/err_8step` | 0.372 | 0.288 | 0.333 | 0.290 | 0.287 | 0.312 |
| `foothold/heldout_error_m` | 0.0189 | 0.0298 | 0.0358 | 0.0293 | 0.0318 | 0.0314 |
| `foothold/sigma_m` | 0.0329 | 0.0245 | 0.0332 | 0.0276 | 0.0274 | 0.0304 |
| `foothold/heldout_2sigma_coverage` | 0.961 | 0.909 | 0.898 | 0.912 | 0.897 | 0.894 |
| `foothold/guidance_scale` | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| `sim/terrain_level` | 6.45 | 5.94 | 5.96 | 6.06 | 5.97 | 6.06 |
| `sim/reward` /s | 5.27 | 5.98 | 6.27 | 6.56 | 6.65 | 6.62 |
| `sim/episode_length` | 792 | 931 | 934 | 970 | 987 | 941 |
| `sim/terminated_fraction` | 0.343 | 0.150 | 0.141 | 0.064 | 0.049 | 0.121 |
| `sim/landing_support` | 0.932 | 0.906 | 0.914 | 0.933 | 0.937 | 0.912 |
| `sim/safe_landing` | 0.895 | 0.857 | 0.878 | 0.905 | 0.909 | 0.870 |
| `sim/landing_count`（窗口内求和） | 17475 | 7662 | 6707 | 5859 | 5854 | 5987 |
| `sim/target_step_rad` | 0.171 | 0.110 | 0.107 | 0.103 | 0.106 | 0.111 |
| `sim/target_accel_rad_s2` | 574 | 385 | 385 | 381 | 396 | 411 |
| `imagination/survival` | 0.981 | 0.990 | 0.991 | 0.993 | 0.993 | 0.993 |
| `imagination/reward` /s | 10.59 | 11.51 | 11.87 | 12.19 | 12.27 | 12.31 |

> 表里是**逐点采样**，单点会带 ±0.02（safe_landing）/ ±0.3 cm（误差）级别的窗口噪声，
> 趋势要看 §3 的噪声带，不要拿单点下结论；这也是为什么下表还要给"最近 100 点 vs 前 100 点"。

最近 100 个采样（≈95k–100k）相对前 100 个采样：

```
heldout_error  3.26 cm (+0.16 cm)   sigma 2.81 cm   coverage 0.900 (-0.005)
safe_landing   0.891 (+0.001)       support 0.926 (+0.001)
target_accel   409.6 rad/s² (+1.8)  reward 6.66 (+0.04)
survival       0.9931               terminated_fraction 0.099 (-0.008)
```

**三句话结论**

1. 世界模型与深度预测健康（`wm/err_8step` 0.29–0.33 平台，与旧 run 的 0.31 同级），
   说明第一层没有坏，`sim/*` 可信。
2. 任务层已饱和：`sim/reward` 从 5.3 涨到 6.6 后走平，`terminated_fraction` 已到 0.05–0.12，
   `episode_length` 到 ~950 控制步，`terrain_level` 稳定在 6.0 附近——**和旧 run 完全同型**，
   只是提前到 ~10 万步就饱和。
3. 落脚层没有结构性改善：`heldout_error_m` 3.1–3.3 cm（旧 run 2.8 cm）、`sigma` 2.8 cm、
   `coverage` 0.89–0.90（偏自信）、`safe_landing` 0.87–0.91 抖动、
   `target_accel_rad_s2` 仍 400 rad/s² 量级；而 `imagination/survival` 0.993 与真实失败率 0.10 的
   巨大差距仍在 ⇒ §4.2④ 的"想象太乐观"没有被这次输入改动修掉。

**下一步该做（按性价比）**

1. 立刻跑逐地形评估（§5.3）确认 `pyramid_stairs_inv*` 是否还是 0.00 / stalled 20%+；
   训练曲线不能回答这个问题。
2. 用 §5.2 的脚本导出 `imagination/reward_term/*`：本 run 现在 `foothold` 只有 **+0.196/s**，
   而 `style`+`is_alive` 合计 **+8.06/s**（§4.2⑦），这解释了"预测器在改，但行为不变"。
3. 等到 ~150k–200k 再和旧 run **同迭代、同地形等级**比较；现在（100k）只说明"没变差"。

---

## 7. 常见误读

1. **把 step 当仿真步**：step 是迭代；`perf/sim_steps` 才是环境步（本 run ≈2.56×10^8 @ 99.95k）。
2. **用默认 Smoothing(0.6) 看趋势**：会把 3 cm 的平台抹成"还在下降"。
3. **曲线有缺口的 tag**：`sim/landing_support` / `sim/safe_landing` 只在窗口内**出现过首次触地**时才写点；
   `foothold/heldout_error_m` 只在留出样本 ≥32 时写点。缺口不是 bug。
4. **跨阶段横比 foothold 误差**：见 §4.3。误差随策略水平、地形等级、`valid_fraction` 变化。
5. **`landing_support` 当成台阶指标**：它是所有地形的平均，被平地/rough 稀释；而且首触时刻用
   **硬阈值**（`gap < 0.025 m`）判支撑，"半只脚在踏面上"也会记一个中间值。
6. **`landing_count` 当速率**：它是窗口内求和，与 `log_interval`、回合长度、地形都有关
   （本 run 从 17475 掉到 ~6000 是因为早期回合短、抬脚频繁）。
7. **把 `imagination/*` 当真实结果**：`imagination/survival=0.99` 不代表真机/仿真里不摔；
   真实只有 `sim/terminated_fraction`。
8. **每控制步 vs 每秒**：`imagination/reward_term/*` 是每步加权值，`sim/reward` 是每秒值；
   换算是 ×/÷ `dt=0.02`。
9. **续训后 step 不连续**：`--agent.load-run/--load-checkpoint` 会开新的 event 文件，
   step 从续训点开始；把旧文件一起塞进同一 `--logdir` 才能看到完整历史。
10. **`nan` 不是坏了**：`policy/*`、`critic/*`、`style/*` 在 `wm_only_iters`（本 run = **500** 次迭代，
    见 `params/agent.yaml`）之前不更新策略，日志里会是 `nan`；`foothold/*` 在缓冲不足 40 步时也没有
    有效样本，`foothold_guidance` 还要等 1000 次预测器更新 + 留出误差 ≤8 cm 才从 0 升到 1。

---

## 8. 看板检查清单（照着勾）

```
[ ] 1. 打开 params/agent.yaml：确认 foothold_enabled / heightmap_resolution / save_interval
       与你想验证的实验一致；看 git/*.diff 的日期。
[ ] 2. Smoothing = 0.1。
[ ] 3. 第一层：wm/err_8step 是否 ≤0.4 且平；latent_gap/32_pred < 32_copy；gap 是否 ≤0.2/s。
[ ] 4. 第二层：sim/reward 是否还在涨（最近 100 点 vs 前 100 点 > +0.05/s 才算在涨）。
[ ] 5. 第二层：sim/terminated_fraction 与 episode_length 是否仍在改善。
[ ] 6. 第三层：foothold/heldout_error_m 最近 100 点是否仍高于 2.8 cm 平台；
       train 与 heldout 差是否 <0.5 cm（是 → 信息上限，不是训练不够）。
[ ] 7. 第三层：sigma 与误差是否同量级；2σ coverage 是否 <0.93（偏自信）。
[ ] 8. 第三层：sim/safe_landing 是否 >0.92（历史最高 0.932），support 是否 >0.95。
[ ] 9. 抖动：sim/target_accel_rad_s2 是否降到 <300 rad/s²。
[ ] 10. 想象乐观度：imagination/survival - (1 - sim/terminated_fraction) 是否 <0.85。
[ ] 11. 以上任一"卡住"，跑逐地形评估看 pyramid_stairs_inv*。
```

---

## 9. 什么时候该改代码，而不是继续训

满足下面任意两条，就不要再单纯加迭代：

1. `foothold/train_error_m ≈ foothold/heldout_error_m` 且都 ≥2.5 cm —— 输入信息不够（v2 已经在这条上做过
   一次改动：per-foot 2.5 cm 高度图 + 脚部速度；如果仍不降，说明下界来自"未来动作不可知"，
   需要换标签/目标定义，而不是继续训）。
2. `sim/safe_landing` 与 `imagination/reward_term/foothold` 走势背离 —— 想象支撑判据与真实首触不一致
   （§4.2③，属于奖励语义问题）。
3. `imagination/survival` 长期 >0.99 而 `sim/terminated_fraction` >0.05 —— 世界模型覆盖不到失败
   （§4.2④，属于世界模型容量/训练数据问题）。
4. 逐地形 `pyramid_stairs_inv*` 的 `stalled_when_commanded` >0.2 且 `failed` 低 —— 这是"保守/犹豫"
   而不是"摔倒"，通常要动奖励权重（§4.2⑤）或课程，而不是加步数。
5. `sim/target_accel_rad_s2` 在 300k 后仍 >350 rad/s² —— 平滑项/控制时序问题，需要单独做滤波或
   提高 `action_smoothness_coef` 的对照实验（注意这与部署端时序有关，改之前先看
   `docs/g1_sim2sim_idle_fix_20261031.md`）。

需要提醒的边界：本文所有"原因"都是**基于曲线和代码的假设**，除了逐地形评估里的那几个数字以外，
没有做对照实验。任何改动都应该用"同地形等级 + 同迭代"的逐地形评估来证伪，而不是看训练奖励。
