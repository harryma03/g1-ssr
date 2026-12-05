# 方案二 / 方案三 / 方案四：设计与服务器训练流程

日期：2026-11-09。本机基线：`b8c2237`（方案一已落地）。
本文件**只做设计说明与训练流程规定，不修改本机代码**。方案二/三/四涉及结构改造，需在服务器先按 §2–§4 的实现清单完成代码，再按 §5 统一训练。
详细证据与分析见同目录《g1_supermimic_foothold_stair_alignment_20261109.md》§3–§6，本文件不再重复推导。

**统一训练规格（四组一致）**

| 项 | 值 |
|---|---:|
| `num_envs` | **2048** |
| `max_iterations` | **300000** |
| `save_interval` | **5000** |
| CUDA | 四组各占一张：**cuda:0 / cuda:1 / cuda:2 / cuda:3** |
| 存盘 | **只保存 `model_*.pt`**；`supermimic_state_*.pt` 由守护进程清理（§5.3） |
| 地形宽度 | `INSTINCT_STAIR_WIDTH=0.45`（第一阶段；§6 转 0.30） |
| 起点 | 全部**从零训练**（不加载 checkpoint） |

---

## 1. 训练矩阵：基线 + 三个方案，各占一张卡

| 组 | 名称 | 代码差异 | GPU | run-name |
|---|---|---|---|---|
| **S0** | 基线（方案一落地后的 HEAD） | 无 | cuda:0 | `v12_S0` |
| **S2** | 方案二：落点预测可信辅助评价 | §2 实现清单 | cuda:1 | `v12_S2` |
| **S3** | 方案三：台阶奖励阶段化 | §3 实现清单 | cuda:2 | `v12_S3` |
| **S4** | 方案四：任务驱动课程与模型可信范围 | §4 实现清单 | cuda:3 | `v12_S4` |

**归因规则**：S2/S3/S4 各自只引入本方案的机制改动；**系数全部用当前默认值**
（clearance 2.0、rise 2.0、air_time 2.5、var_sw 0.03、is_alive 3.0、vp −4.0、dont_wait −1.5）。
任何"顺手调系数"都会破坏对照，属于 §8 禁止事项。

---

## 2. 方案二：落点预测器做"可信的辅助评价"

### 2.1 设计目标

保留可导的落点引导（预测器输入回传 actor 的梯度），但把"冻结参数"升级为"**有质量门槛的小周期更新**"，
使预测器与 WM 使用同一版本的经验，限制 actor 利用两者不一致的机会。

### 2.2 五阶段循环（对齐报告 §4 方案二）

| 阶段 | 动作 | 进入下一阶段的依据 |
|---|---|---|
| A 采集 | 用当前 actor 收集真实轨迹，记录策略/模型/奖励版本与地形、方向、接触阶段 | 上阶与下阶的有效样本数各自 ≥ 2×10⁴，失败样本 ≥ 2×10³；训练集与留出集分离 |
| B 拟合 | 更新 WM、落点预测、AMP、failure head（只用真实经验） | 分场景误差、覆盖率、接触校准达标（§2.3） |
| C 冻结 | 固定本轮辅助模型与归一化统计，核对 WM 与预测器的一致性 | 动作扰动检查通过（§2.4）；真实—想象短轨迹比较通过 |
| D 有限策略更新 | SuperMimic BPTT 更新 actor，辅助奖励受可信度门控 | 固定真实评估集任务表现未显著退化 |
| E 重新采集 | 新策略补充真实样本并再次拟合 | 回到 A |

- **B 阶段新增**：落点预测器改为**每 2000 迭代从零重训**（25 epochs、Huber δ=0.01、Adam 5e-3，照 Watch-Your-Step 论文），替代纯在线 EMA，避免预测器锁定在旧步态。
- **D 阶段门控**：辅助奖励（foothold 摆动支）乘可信度系数

  \[
  g_{\text{gate}} = \mathrm{clip}\!\left(1 - \frac{e_{\text{heldout}} - 0.025}{0.02},\, 0,\, 1\right)
  \]

  即全局留出误差 ≤ 2.5 cm 时全额、≥ 4.5 cm 时归零。仅当门控 ∈ (0,1] 时该项才计入 `r` 与日志。

### 2.3 三层可信度检验（B 阶段门槛）

| 层 | 指标 | 门槛 |
|---|---|---|
| **位置层** | 上阶 / 下阶分别统计 XY 误差、P90/P95、边缘余量、σ 覆盖率 | 上阶 heldout ≤ 4 cm；σ 覆盖率 ∈ [0.85, 0.95] |
| **结果层** | 把"接触位置正确"与"接触后持续承重 ≥ 0.3 s"分开统计；没有落地的窗口按删失处理 | 承重预测成功率 ≥ 0.6（若有该头）；无则只记录 |
| **响应层** | 同一可恢复真实状态做小首动作扰动，比较真实落点变化与预测变化 | 方向一致率 ≥ 0.8（导数方向），不要求尺度一致 |

### 2.4 梯度余弦监控（D 阶段）

每个 log 周期计算并记录：

\[
\cos(g_{\text{task}}, g_{\text{aux}}) = \frac{\langle g_{\text{task}}, g_{\text{aux}}\rangle}{\|g_{\text{task}}\|\,\|g_{\text{aux}}\|}
\]

- `g_task` = 共同物理奖励 + AMP + 动作平滑对 actor 的梯度
- `g_aux` = foothold + clearance 对 actor 的梯度
- 按阶段统计：**持续反向且真实任务退化** → 降低该阶段辅助权重或修正语义；偶尔反向是正常权衡，不做机械投影。

### 2.5 涉及文件（实现时改）

| 文件 | 改动 |
|---|---|
| `src/instinct_mj/rl/supermimic/parkour/foothold.py` | 分场景误差统计、从零重训开关、σ 覆盖率、门控系数 |
| `src/instinct_mj/rl/supermimic/parkour/runner.py` | 五阶段调度、版本号写入 buffer、梯度余弦日志、真实—想象短轨迹比较 |
| `src/instinct_mj/rl/supermimic/parkour/config.py` | 各阶段长度、门控阈值、重训周期参数 |

**验收**：actor 更新后真实落点、触地时序、通过表现随想象改善**同向**变化；
`cos(task,aux)` 各阶段均值 ≥ 0（允许偶发负值）；高 σ 样本不再贡献最大辅助梯度。

---

## 3. 方案三：台阶奖励组织为"前进—越障—落稳—承重—换脚"

### 3.1 阶段表（对齐报告 §4 方案三）

| 阶段 | 主目标 | 辅助项职责 | **不得**据此判定成功 |
|---|---|---|---|
| 静止/停车 | 稳定支撑、消除多余运动 | 动作平滑、支撑、姿态；为收步保留有限恢复 | 脚抬得高、摆得久 |
| 接近阶边 | 沿可行路径前进、形成承重准备 | 速度跟踪与姿态约束 | 仅存活或低速跟踪分高 |
| 上阶摆脚 | 鞋扫掠包络越过立面、趋向可承重踏面 | 净空塑形 + 可信落点引导 | 原地保持高抬脚 |
| 下阶摆脚 | 对准下一支撑面、控制下降与触地前速度 | 方向相关落点引导、支撑腿控制 | 单纯降低足端 z |
| 接触与承重 | 确认足底接触、限制滑移与冲击、完成负载转移 | 支撑、冲击、脚姿态，**结合真实后续结果结算** | 单帧接触或几何 q 高 |
| 下一步 | 在适用台阶上交换有效领步脚 | 跨阶进展与领步事件；AMP 提供协调风格 | 左右接触交替但同一脚领步 |

### 3.2 事件定义（实现清单）

| 事件 | 定义 | 结算的奖励 |
|---|---|---|
| `first_contact` | 已有（`foothold.py:24`，离地后接触上升沿） | 启动确认，**不**等价于完成一步 |
| `sustained_load`（新增） | `first_contact` 后接触计时器 ≥ 0.15 s 且足端 z 变化 < 2 cm | **承重成功**：冲击/支撑/脚姿态在此结算 |
| `tread_cross`（新增） | 落地后 `ground_height(足xy)` 相对上一支撑踏面**沿任务方向** +1 级 | 上阶进展 +1；下阶 −1；记录领步脚 |
| `lead_alternate`（新增） | 连续两次 `tread_cross` 的领步脚不同 | 交替奖励（仅台阶高度 ≤ 0.15 m 时启用；高台阶/平台过渡允许并步） |

### 3.3 奖励改造要点

1. **结算式发奖，禁止无限期领赏**：
   - `rise` 不再摆动期持续支付，改为 `tread_cross` 事件一次性结算 `+rise_coef × min(Δh, 0.35)`；
   - `airtime` 加时长上限：`min(t_swing, 0.6 s)`，防止刷"保持摆动"；
   - `clearance` 加命令门控（与 SSR/airtime 一致）：`move = ‖vc_xy‖>0.15 或 |vc_z|>0.15`，并加时长上限 0.5 s。
2. **上下阶分别定义过程目标**：上阶 = 越障 + 重心抬升；下阶 = 可行下一踏面 + 触地前 `|v_z| ≤ 0.5` + 承重交接。**不**使用 `abs(rise)`（否则快速跌落也获益）。
3. **潜在函数塑形**（可选，替换"保持高脚"式持续支付）：

   \[
   r_t^{\text{pot}} = \gamma\,\Phi(x_{t+1}) - \Phi(x_t),\qquad
   \Phi(x) = \alpha_1\,N_{\text{tread}}(x) + \alpha_2\,N_{\text{lead}}(x)
   \]

   每个物理转移结算一次，明确真实终止与时间截断的处理；不承诺策略不变性。
4. **领步交替**：`+0.05 × lead_alternate`，只在连续楼梯启用；并步在台阶高度 > 0.15 m 时**不罚**。

### 3.4 涉及文件

| 文件 | 改动 |
|---|---|
| `src/instinct_mj/rl/supermimic/parkour/foothold.py` | `sustained_load`/`tread_cross`/`lead_alternate` 事件；rise 改为事件结算 |
| `src/instinct_mj/rl/supermimic/parkour/mdp.py` | airtime/clearance 时长上限与命令门控；下阶过程项 |
| `src/instinct_mj/rl/supermimic/parkour/runner.py` | 事件状态随 buffer 传递（每 env 的领步脚、上一踏面） |

**验收**：完整通过率、有效跨阶数、触地后承重成功率、领步交替率改善，**同时**冲击/擦碰/失败不上升。
只看 clearance、airtime、AMP 分数上涨不算成立。

---

## 4. 方案四：任务驱动课程、采样与模型可信范围

### 4.1 三类量分离

| 量 | 用途 | 现状 | 改造 |
|---|---|---|---|
| **任务能力**（通过/跨阶/承重） | 决定**课程升级** | 由速度跟踪分数决定（§3.8 反例：停滞也能升级） | 升级增加"本回合净前进 ≥ 2 m 或到达目标"条件 |
| **困难与覆盖** | 决定**采样分布** | return-based 采样器（0.5/0.4/0.1） | 保留均匀下限；补充按方向/类型/等级的通过率、停滞率、有效跨阶数、失败位置统计 |
| **奖励** | 优化 | 现有 29 项 + 辅助 | 与 S3 的事件结算一致 |

### 4.2 课程顺序（逐步增加单一难度）

```
1 平地稳定启停 → 2 宽踏面低阶（分上/下）→ 3 连续低阶 + 领步交替
→ 4 缩窄踏面（0.45→0.30）→ 5 提高阶高 → 6 转向/侧移/遮挡/摩擦/混合路段
```

- 第 2 步使用 `INSTINCT_STAIR_WIDTH=0.45`（当前值）；
- 第 4 步切 `INSTINCT_STAIR_WIDTH=0.30`，且**宽踏面通过不能直接视为窄踏面通过**；
- 换地形类型时检查该类型的能力等级，不允许同一 level 无条件迁移（`reset_terrain_type` 与课程等级联动）。

### 4.3 WM 使用范围由真实留出误差决定

分别评估 **1/8/16/32 步**的足端位置、根部速度、接触时序、支撑脚滑移误差；
区分"真实动作重放"与"actor 闭环想象"两种 rollout。
**根据误差曲线选 horizon，而不是把 32 直接改成 64**；更短 horizon 对跨阶的损失要与末端价值一起评估。

### 4.4 视觉侧验证

固定同一观测，检查 encoder 更新前后的动作漂移；分台阶区域检查重建与局部遮挡敏感性。
若重建特征不足，研究训练侧几何辅助监督或慢更新编码器；**不**未经验证就开放端到端联合更新。

### 4.5 涉及文件

| 文件 | 改动 |
|---|---|
| `src/instinct_mj/tasks/parkour/mdp/curriculums.py` | `move_up` 增加净前进条件；按 (类型,等级) 的通过/停滞/失败位置统计 |
| `src/instinct_mj/rl/supermimic/parkour/runner.py` | 多步误差评估（1/8/16/32）、真实重放 vs 闭环想象、encoder 漂移日志 |
| `src/instinct_mj/rl/supermimic/parkour/config.py` | 课程阶段与 horizon 候选 |

**验收**：课程升级与真实跨阶能力同步；固定基准集（`instinct-supermimic-eval-terrain` 固定 seed）保持与自适应训练分布独立；采样变化后平均分上涨不掩盖某类台阶退化。

---

## 5. 统一训练流程（四组四卡并行）

### 5.1 启动（实现对应方案的代码之后）

```bash
cd <server>/staris-mj
git fetch --all --prune && git reset --hard origin/main && uv sync

export INSTINCT_STAIR_WIDTH=0.45 MUJOCO_GL=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 四组各占一张卡；每组一个进程，run-name 用 S0/S2/S3/S4
for i in 0 1 2 3; do
  G=S$i   # 0→S0, 1→S2, 2→S3, 3→S4（run_name 由启动包装设置，见 §5.2）
  CUDA_VISIBLE_DEVICES=$i nohup .venv/bin/python scripts/parkour_variants/launch_variant.py \
      --group G0 --num-envs 2048 --iters 300000 --save-interval 5000 \
      > ~/parkour_variants/logs/$G.out 2>&1 &
done
```

### 5.2 run-name 包装（三行，服务器侧改）

```python
# ~/parkour_variants/launch_scheme.py —— 服务器侧的小包装，不改本机
import sys
from scripts.parkour_variants.launch_variant import build
import dataclasses
from instinct_mj.scripts.instinct_rl.train import launch_training
TASK = "Instinct-Parkour-Target-Amp-SuperMimic-G1-v0"
group, scheme = sys.argv[1], sys.argv[2]          # 例如 G0 v12_S2
cfg = build(group, 2048, 300_000, 5_000, "cuda:0")
cfg.agent.run_name = scheme
launch_training(TASK, cfg)
```

```bash
CUDA_VISIBLE_DEVICES=1 .venv/bin/python ~/parkour_variants/launch_scheme.py G0 v12_S2
```

### 5.3 只保存 model 的策略

```bash
# 守护进程：sidecar 出现即删（S2 需要做 §2.3 检查时，见下）
nohup bash -c 'while true; do find logs/instinct_rl/g1_parkour_supermimic \
  -name "supermimic_state_*.pt" -delete 2>/dev/null; sleep 60; done' \
  > ~/parkour_variants/logs/rm_state.log 2>&1 &
```

- `model_*.pt`（22 MB × 60 个/组 ≈ 1.3 GB）全部保留，供 play / eval。
- **S2 例外**：§2.3 的可信度检查需要对应迭代的预测器权重。约定：在 **60k / 120k / 180k / 240k / 300k** 五个里程碑，训练进程保存后**立即**把该次 `supermimic_state_*.pt` 复制到 `~/parkour_variants/state_snapshots/<run>/`，随后仍被守护删除。每里程碑 139 MB × 4 组 ≈ 2.8 GB，可接受。
- 中断后**无法续训**（没有 sidecar 无法恢复 WM/预测器），从零重来；这是"只存 model"的既定代价。

### 5.4 中途评估（每 60k 一次，每组）

```bash
INSTINCT_STAIR_WIDTH=0.45 .venv/bin/instinct-supermimic-eval-terrain \
  --checkpoint <run>/model_60000.pt \
  --levels 0 1 2 3 5 --envs-per-cell 8 --episode-length-s 20 --device cuda:0 \
  --out-dir eval_<scheme>_60k
```

评估占用一张卡；四组错峰评估（S0 用 cuda:3 的空档等），或临时停一组训练。

---

## 6. 第二阶段（180k 之后，视评估决定）

若 S3/S4 任一组的 `pyramid_stairs_inv` lv2 ≥ 0.4：

```bash
INSTINCT_STAIR_WIDTH=0.30   # 切窄踏面，其余参数不变
```

从对应组最新 `model_*.pt` **从头**（不加载 WM）继续 300k。
若全部 < 0.4：先按 §7 判定矩阵回退，再讨论第二阶段。

---

## 7. 验收矩阵（对齐报告 §5.1）

| 问题 | 记录的证据 | 不可替代的指标 |
|---|---|---|
| 是否走完整段楼梯 | 上/下阶完整通过、失败、超时停滞；跨阶数、完成时间 | 总 reward、存活时长、terrain level |
| 是否稳定落稳 | 接触后持续承重、滑移、触地前下降速度、擦碰 | 单帧 safe_landing |
| 是否合理交替 | 有效跨阶领步序列、同踏面重复落脚、左右承重时长 | 接触交替或平均 cycle |
| 预测能否指导动作 | 分场景 XY 尾部误差、覆盖率、动作扰动响应、与 WM 接触一致性 | 全局平均 < 5 cm |
| 想象是否可信 | 1/8/16/32 步真实—想象误差，同起点真实与想象回报排序 | loss 或 latent_gap 下降 |

---

## 8. 禁止事项（对齐报告 §6）

- ❌ 一起调大 clearance / rise / airtime（放大持续摆脚收益，仍无完成事件）
- ❌ 靠缩小 swing variance 宣称提高厘米级落点精度（它改的是几何核，不是误差上界）
- ❌ 因步态不交替就增 AMP 权重
- ❌ 删掉所有正则来鼓励迈步
- ❌ 把 predictor 全部 detach 消除冲突（会切掉辅助梯度）
- ❌ actor loss 反向更新 predictor（predictor 可改答案迎合 actor）
- ❌ 只提高 horizon 或只缩短摆动时长
- ❌ 把原始 `r_sim` 直接混入含 AMP/SSR/clearance 的 critic
- ❌ 用 curriculum level、safe_landing、平均 reward 作唯一成功标准

---

## 9. 归因与回滚

| 顺序 | 验证 | 继续条件 |
|---|---|---|
| 0 | 固定代码/参数/数据快照；核对共同奖励与几何 | 无未解释的确定性差异 |
| 1 | 分阶段接触、落点响应、WM 长窗口、零命令检查 | 找到失败集中位置 |
| 2 | 方案一逐项验证 → 方案二单个门控 | 真实评估不退化、辅助梯度可信 |
| 3 | 上阶完成、下阶承重、领步事件（方案三） | 对应方向真实目标改善 |
| 4 | 任务驱动课程与复杂路段（方案四） | 固定评估集仍提升再扩大难度 |

回滚：`git reset --hard b8c2237` 即回到方案一落地基线；各方案代码用分支隔离
（`scheme2 / scheme3 / scheme4`），禁止混在一个分支里改。
