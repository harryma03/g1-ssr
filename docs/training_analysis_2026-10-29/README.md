# G1 Parkour SuperMimic：2026-10-29 训练诊断与上下台阶改进方案

分析对象：`logs/instinct_rl/g1_parkour_supermimic/2026-10-29_20-09-39_supermimic`。
采样截止：**2026-10-30 11:21:57（上海时间），完整日志迭代 215100**。训练可能继续写入，本报告是固定快照。

## 1. 先看结论

这次训练不是从零开始：保存的 `agent.yaml` 明确记录从 `2026-10-27_02-05-58_supermimic/model_100000.pt` 恢复，目标总迭代数为 300000。前期出现严重退化，之后恢复；约 140k 后进入平台，200k 后有再次退化迹象。**不能把“再多训练几万轮”当成主要改进手段。**

建议顺序：

1. 先比较 `model_190000.pt`、`192000.pt`、`194000.pt`、`214000.pt` 的固定台阶测试；前三者只是日志支持的候选，尚不能认定某个是最佳模型。
2. 校准训练/播放的深度图模式，以及站立命令优先级。
3. 先单独试 AMP 系数 `0.25 → 0.10`，再单独试速度奖励 `2 → 3`。不同时改变十个参数。
4. 给台阶添加可微的前进进度、摆脚净空、落脚稳定性目标；同步实现 MuJoCo 环境奖励和 SuperMimic 解析奖励。
5. 改善课程和 AMP 动作覆盖之后，再考虑地形监督的视觉编码器、teacher–student 或世界模型集成。

**默认 5% 站立已经配置好了。** 本次发现并修复了“随机速度覆盖站立”的顺序问题，环境命令和想象命令同步修改，CPU 回归测试通过。奖励、网络和正在运行的训练没有被自动改成实验方案。

## 2. 真实训练历史说明了什么

![训练曲线](/home/aimech/Project/unitree/InstinctMJ/docs/training_analysis_2026-10-29/training_curves.png)

以下是区间 `[起点, 终点)` 内日志点的算术均值，每 50 次迭代记录一次。**不是把所有回合合并后的精确总体比例**。100k–105k 首个点为 100050。

| 迭代区间 | MuJoCo 任务奖励/秒 | 平均回合秒数 | 结束回合中的失败比例 | 平均地形等级 | WM 8 步状态误差 |
|---|---:|---:|---:|---:|---:|
| 100k–105k | 1.342 | 1.07 | 100.0% | 0.001 | 30.647 |
| 110k–115k | 0.967 | 6.38 | 94.2% | 0.095 | 8.205 |
| 120k–125k | 4.238 | 16.55 | 30.8% | 4.272 | 1.660 |
| 140k–145k | 4.990 | 19.24 | 8.1% | 6.102 | 0.584 |
| 160k–165k | 5.050 | 19.57 | 4.8% | 6.142 | 0.437 |
| 190k–195k | 5.131 | 19.63 | 4.2% | 6.067 | 0.399 |
| 200k–205k | 5.123 | 19.11 | 9.7% | 6.126 | 0.614 |
| 210k–215k | 5.043 | 18.69 | 14.3% | 6.139 | 0.884 |

观察与解释：

- **100k–115k：恢复训练后明显失稳。** 训练环境 YAML 相比原 run 可见的差异是相机增加 `rejected_hit_behavior: continue`；启动时保存的代码 diff 还包含地形列映射、holdout 分层和高度图缓存修复。旧策略/旧世界模型遭遇新的观测与数据分布，是合理解释，但这里没有单因素实验，不能把退化全部归因于某一项。
- **140k–195k：恢复并趋于平台。** 最大回合长度 20 秒，平均回合接近上限，但地形等级约 6，不代表所有台阶都能通过。
- **200k 后：平均任务奖励几乎不变，失败却增加。** WM 8 步状态误差、接触 BCE 也上升，提示接触动力学/策略分布值得优先排查；这只是相关证据，尚未证明是模型误差导致失败。
- `policy/loss` 更负不等于 MuJoCo 成功率更高；它来自想象回报及 critic 自举。`policy/grad_norm` 是裁剪前范数，代码随后做 norm=1 和 value=0.1 裁剪，不能把几十的范数直接说成执行了几十倍更新。

指标口径必须分清：

- `sim/reward` 是 MuJoCo 环境任务奖励除以 `dt`，**不包含外加 AMP**。
- `imagination/reward` 包含 AMP、存活加权等，不宜与 `sim/reward` 直接相减来宣称模型“虚高”。
- `sim/episode_length` 统计结束回合的控制步数，乘 `0.02` 才是秒；每次采集先求结束回合均值，再在日志区间平均，有分组权重差异。
- `sim/terminated_fraction` 是 `reset_terminated / done`；超时类终止不在失败分子里，不是每个控制步的摔倒概率。
- `imagination/survival` 是 32 步、约 **0.64 秒**的软存活，不是 20 秒台阶任务成功率。
- `wm/err_8step` 来自训练 minibatch 的标准化状态误差；不是米/弧度单位，也不是独立测试集成绩。`latent_gap/*` 才使用 holdout 环境窗口，而且只衡量视觉 latent。
- 当前日志没有按上下台阶/高度细分的通过率，也没有站立抽样次数、停滞率、足尖撞阶次数。不能仅凭这些全局曲线确定某个具体摔倒动作的原因。

原始选定曲线数据：[curves.csv](/home/aimech/Project/unitree/InstinctMJ/docs/training_analysis_2026-10-29/curves.csv)；全部 scalar 的 5k 区间均值：[summary.json](/home/aimech/Project/unitree/InstinctMJ/docs/training_analysis_2026-10-29/summary.json)。用 TensorBoard EventAccumulator 读取全部 scalar、保留所有 tag 都已写完的共同末尾迭代后统计；未平滑的数据用于表格，图中深色线是向后 2000 次迭代移动均值。

## 3. 这次实际训练配置与瓶颈

| 项目 | 本次配置 | 对任务的意义 |
|---|---|---|
| 并行环境 | 1024 | 全局均值容易掩盖某类地形失败 |
| 控制周期 | 0.02 s；物理 0.005 s × decimation 4 | 所有按秒奖励需要理解 `dt` 缩放 |
| 普通上/下台阶 | 高 0.05–0.23 m，踏面宽 0.30 m | 需要净空、边缘落脚和连续支撑转换 |
| 高台阶上/下 | 高 0.05–0.45 m，踏面宽 1.50 m | 与窄踏面楼梯不同，不应混合成一个成功率 |
| 台阶目标前进速度 | 0.45–0.80 m/s | 困难台阶上可能偏快，尤其下降阶段 |
| 地形课程 | 速度跟踪得分 >0.6 升级，<0.3 降级 | 跟踪好不一定越过障碍；站立也可能有高得分 |
| 初始地形等级 | 最高 5 | 恢复后的分布变化可能放大初期困难 |
| actor | 4 专家 MoE，[256,128,64] | 没有证据说明专家数是当前首要瓶颈 |
| 深度编码器 | 单卷积阶段，channels=[4]；128 latent | 容量较小，且重建图像不等同于学会台阶边缘 |
| 本体/深度历史 | 本体 8 步；深度 8 帧，18×32 | 台阶几何分辨率与视野需要单独核对 |
| WM 训练窗口 / 想象长度 | 8 / 32 步 | 监督窗口约 0.16 s，想象约 0.64 s，有滚动外推压力 |
| replay | 800 步/环境 | 约 16 s，恢复时不是从 checkpoint 恢复完整 replay |
| AMP | 已开启，系数 0.25 | 不需要再次“加上 AMP”，需要调尺度和数据覆盖 |

### 3.1 AMP 的实际权重比数字看起来更大

任务奖励在 `ParkourMDP.reward()` 中是 `weight × term × dt`。`StyleReward.reward()` 返回 `style_reward_coef × f(D)`，runner 直接相加，没有再乘 `dt`。

以稳定区间 180k–190k 的每步想象日志为例：

| 项 | 每步贡献约值 |
|---|---:|
| AMP style | +0.1702 |
| 存活 `is_alive` | +0.0600 |
| 平面速度跟踪 | +0.0226 |
| 转向速度跟踪 | +0.0375 |

因此 style 的**数值量级**约为平面跟踪的 7.5 倍；它不代表梯度贡献也一定大 7.5 倍。这个实现可以采用“每步 AMP”的约定，本身不等于 bug，但不要按 `0.25 < 2.0` 判断强弱。建议首先对比 `0.25 / 0.10 / 0.05`，选台阶通过率和动作稳定性都好的值。若统一改成按秒计权，需要重新换算，不能同时直接乘 `dt` 并沿用旧系数解释。

另一处已确认的配置问题：`style.py` 中 `style_logit_weight_decay_coef=0.04` 仅决定是否启用，启用后实际系数硬编码为 **1.0**，注释称为兼容原 WASABI。调成 `0.02` 或 `0.01` 仍不是对应强度。修复时应将损失改成 `self.logit_weight_decay_coef * logit_weight_decay`，单独开实验并重新校准判别器。本次没有改变其语义。

本次后期 `D_policy≈-0.15`、`D_reference≈+0.15`。仅有均值不能判断判别器失效，需要补判别器输出分布、区分能力、梯度范数、每个动作类别的得分；接近 0 不足以证明两类动作已经完全匹配。

### 3.2 AMP 数据不是自动读取所有 Datas 文件

保存配置选中的清单是 `/home/aimech/Datasets/parkour_motion_without_run.yaml`，当前清单只有 `parkour_motion_without_run_retargetted.npz`。当前文件为 50 Hz、18982 帧、29 关节，约 379.64 秒。它可能包含多种动作，**不能仅凭单文件或文件名断言没有爬台阶**；也不能把文件当前内容当作训练启动时的不可变快照，run 未保存其哈希。

新转换的 `Datas` 动作或 `/home/aimech/Datasets/datas_walk_stairs.yaml`，不会因为存在就自动参与本次训练。应修改 motion reference 的清单路径，并保存清单与文件哈希。补数据的优先级：慢走/启停、站立扰动恢复、普通台阶上行、普通台阶下行、箱体与不规则落脚；上和下要分开检查。采样比例只是待实验的起点，例如站立/启停 10%、平地/粗糙地行走 30%、上阶 25%、下阶 25%、其他障碍 10%，不保证最优。

每段检查关节顺序、角度单位、根姿态、速度差分、地面/脚底偏移；多个动作片段不要靠拼接制造跨片段的瞬时大速度。保证 AMP 历史窗口不跨片段。当前判别器不以速度命令/地形条件化，增加“站立片段比例”不等于“站立命令时只匹配站立片段”；较大改造可采用条件判别器或分状态采样，并重新训练相应判别器。

AMP 学习动作先验、任务目标仍需奖励或命令指定；论文并不意味着加入台阶动作就会自动找到安全落脚点。[AMP 原论文与项目](https://xbpeng.github.io/projects/AMP/)

### 3.3 调 terrain proportion 前，先修配置传递

本地 mjlab curriculum 模式一类地形一列，`proportion` 用于机器人分配。但当前 Instinct `TerrainImporter.configure_env_origins()` 只把 `origins` 传给基类，**没有传 proportions**，基类退回按列均匀分配。因此这条代码路径下 10 类地形各约 10%，不是配置声明的 5%、15% 等权重。

这与此前修好的“列编号对应哪种地形”是两个不同问题。若要通过权重增加普通台阶曝光，需要在 curriculum 分支将归一化后的每列权重传入基类，并验证 `bincount(terrain_types)`；随机地形生成模式不能直接照搬这个映射。本报告没有改动地形分配，避免把奖励实验同时变成数据分布实验。

### 3.4 恢复训练的 warmup 不是你可能理解的“冻结 500 次”

runner 判断的是 `self.it >= wm_only_iters`。从 100000 恢复时，默认 `wm_only_iters=500` 已经满足，只有 64 个向量环境采集步的 warmup，随后马上更新策略。若改变传感器/命令/数据分布，可在新实验从 192000 恢复时设置 `--agent.wm-only-iters 192500`，让前 500 次迭代只走 WM/判别器等训练，再放开 policy 更新。

注意 WM optimizer 也更新共享深度编码器，所以这不是完整冻结 actor 输入表征；真正的“旧策略完全冻结”还需要冻结编码器或使用固定采集策略。应按日志决定预热长度，不保证 500 次足够。

## 4. 哪些现有参数最值得调

下面是**待验证的单因素试验值**，不是已经证实更好的配置，也没有自动写入你的训练默认值。

| 修改项 | 当前 | 第一组候选 | 目的及约束 |
|---|---:|---:|---|
| `style_reward_coef` | 0.25 | **0.10**，再试 0.05 | 降低动作风格对地形适应的约束，观察是否出现不自然姿态 |
| `track_lin_vel_xy_exp.weight` | 2 | **3**，必要时 4 | 加强按命令前进；保持 std=0.5 先比较 |
| 普通台阶 x 速度范围 | 0.45–0.80 | **0.30–0.60** | 增加可控慢速台阶；同步降低停滞项的命令门限，否则≤0.3 时该项无效 |
| 下台阶 x 速度范围 | 0.45–0.80 | **0.25–0.50** | 为支撑转换留时间；手柄 min_lin_x 要与新训练分布一致 |
| `feet_slide.weight` | -0.4 | **-0.6** | 实际有接触滑移时再试；需核对世界模型接触预测 |
| `flat_orientation_l2` / `pelvis_orientation_l2` | -3 / -3 | **-2 / -2** | 仅在回放证实过分直立限制上阶时试，保留倾倒终止与关节/力矩限制 |
| `stand_still.weight` | -0.3 | **-0.5** | 仅在零命令仍频繁摆动时试，不要一开始强迫回到默认姿态 |
| `wm_window` | 8 | **16** | 检验长一点的接触预测监督；计算量与损失尺度改变，须重新比较归一化指标 |
| `horizon` | 32 | **16 或 24** | 后期模型误差偏大时缩短外推，先不增加到 64 |
| `wm_failure_frac` | 0.25 | **0.35–0.40** | 增加失败附近样本，需观察其他状态是否退化；不是 failure label 的阈值 |

`fail/bce_train` 极小也不代表失败预测可靠：失败标签是稀疏的单步 `terminated`，不是“未来16步内失败”。`wm_failure_horizon=16` 用于抽样失败附近窗口。建议补 heldout 正例召回、PR 曲线、概率校准，再决定是否调 `fail_pos_weight`，不要先把权重加到很大。

**不建议第一轮同时减少存活奖励和扩大探索噪声。** 当前存活 3.0 能鼓励安全，但降低它可能提高跌倒率；动作噪声 0.1 也不是目前最有证据的瓶颈。尤其不要削弱关节限位、力矩限制和接触终止来换表面通过率。

### 4.1 修改位置与可用命令

环境参数和 RewardTermCfg 在：
[g1_parkour_target_amp_cfg.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py)。
地形高度/宽度在：
[parkour_env_cfg.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/parkour_env_cfg.py)。

若在 `instinct_g1_parkour_amp_final_cfg()` 返回前加实验分支，配置访问形式如下。**这是可选实验示例，不要把所有行一次套用到 baseline**：

```python
if not play:
    cmd = cfg.commands["base_velocity"]
    cmd.rel_standing_envs = 0.05
    cmd.velocity_ranges["pyramid_stairs"]["lin_vel_x"] = (0.30, 0.60)
    cmd.velocity_ranges["pyramid_stairs_inv"]["lin_vel_x"] = (0.25, 0.50)
    cfg.rewards["rewards"]["track_lin_vel_xy_exp"].weight = 3.0
```

`train_parkour` 当前只支持它声明的运行参数和 `--agent.*`，不支持凭空添加 `--env.rewards...` 或 `--rel-standing-envs`。改保存日志里的 `params/env.yaml` 不会改变正在运行的训练；下一次启动仍由工厂配置构建。对环境实验最好注册独立 task/config，保留 baseline。

只改 AMP 系数的短实验可以使用已有 CLI（示例不在本次自动执行）：

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --task Instinct-Parkour-Target-Amp-SuperMimic-G1-v0 \
  --num-envs 1024 --device cuda:0 \
  --agent.load-run /home/aimech/Project/unitree/InstinctMJ/logs/instinct_rl/g1_parkour_supermimic/2026-10-29_20-09-39_supermimic \
  --agent.load-checkpoint model_192000.pt \
  --agent.max-iterations 202000 \
  --agent.style-reward-coef 0.10 \
  --agent.run-name amp010_probe
```

`202000` 是目标总迭代数，即从 192000 再训练 10000 次。须保留同编号 `supermimic_state_192000.pt`，它包含 WM、critic、判别器等恢复状态。对照组使用同样的站立修复与配置、同起点、相同种子和预算，仅将 AMP 系数保留 0.25；先用一对短试验排查方向，再用至少3个种子确认。

## 5. 新增哪些奖励更有针对性

### 5.1 先理解 SuperMimic 的双实现

这里 actor 通过可微世界模型反传，不是直接用 MuJoCo rollout 的 reward 做 PPO。环境端位于 [tasks/parkour/mdp/rewards.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mdp/rewards.py)，想象端位于 [rl/supermimic/parkour/mdp.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py)。

现有权重从环境 manager 读入，调整支持的已有权重能传入解析奖励；**新增 term 必须在两边实现、保持名称一致**。解析端按 active term 读取 `t[k]`，漏实现可能直接 KeyError。部分现有参数被解析实现直接索引，禁用/删掉旧项也需检查，不能假设设为0后所有代码仍可用。

新增项先验证数值、单位、状态时序 S0/S1、`dt`、坐标系和对动作的梯度。现有检查入口：[check_parkour_heads.py](/home/aimech/Project/unitree/InstinctMJ/tests/supermimic/check_parkour_heads.py)。它需要可用 GPU 环境；本次未重新执行完整物理奖励检查。

现有 `volume_points_penetration` 权重为 -4，已经在 runner 中单独加入想象回报；没有出现在逐项 TensorBoard tag 中，不等于没参与训练。它针对虚拟阶沿体积穿入，不是完整的足底支撑面积奖励，建议补上它的独立日志再决定是否加大。

### 5.2 前进进度 / 平滑停滞惩罚：优先级最高

现有 `dont_wait` 只用 `<0.15`、`<0`、`<-0.15` 的比较，速度方向没有直接梯度。**把 -0.5 放大到 -5，仍不能获得平滑的“再往前一点就更好”梯度。**

候选一：平滑不足速惩罚，负权重 -0.5 起试：

\[
p_{slow}=m_{move}\left[\epsilon\log(1+e^{(v_{min}-v_{forward})/\epsilon})\right]^2.
\]

其中 `epsilon≈0.05 m/s`，`v_min=min(0.15, 0.5*command_speed)`；`m_move` 只在有明确行走命令时激活，排除站立、到点停车和原地转向。权重单位随公式改变，因此不能与旧二值惩罚直接等同。

候选二：朝固定目标的距离变化率：

\[
r_{progress}=m_{move}\frac{\|g-p_t\|_{xy}-\|g-p_{t+1}\|_{xy}}{dt}.
\]

在原有 `weight*dt` 体系里用 +0.5～+1.0 起试，使单步贡献与实际前进距离一致。环境端需要保存本步之前的位置和目标；目标重采样/重置时屏蔽，不得用新旧两个目标相减。可用平滑限幅避免瞬移或异常速度支配奖励。先加入一种，与原速度跟踪互补；不要一开始叠加很多等价前进项。

### 5.3 上台阶：摆脚净空，避免足尖撞立面

只奖励“脚抬高”会诱导原地高抬腿。建议针对摆动脚、前方真实障碍，用路径上的地形高度与脚底高度构造短缺惩罚：

\[
p_{clear}=\sum_{feet}(1-c_f)\,m_{move}\,m_{obstacle}\,
\operatorname{softplus}_{\epsilon}(h_{path}+\delta-z_{sole})^2.
\]

`c_f` 为接触程度，`delta` 先试 0.03～0.05 m；`h_path` 取脚前方到候选落点的局部路径高度，脚底坐标需计入鞋底偏移。权重先用 -1 作为量级探针，记录实际加权贡献，再调到不会压倒速度项。不要在整个摆动末期保持过高净空；需要步态阶段/接近落地的衰减，避免不肯落脚。现有 `feet_air_time` 奖励的是单脚支撑时间，并没有显式表达台阶高度。

现有 0.05 m 高度图会模糊边缘，局部可试 0.025 m；全图内存近似增加4倍。先做脚前局部扫描，验证 mesh/hfield 上下表面和边缘语义，不能直接把足底正下方最大高度当路径障碍。

### 5.4 下台阶：稳定落地，比更长腾空更重要

建议先有数据再增加：

- **落地冲击**：接触发生时惩罚脚向下的速度或触地冲量。世界模型当前有接触 logit，没有完整接触力预测；若用足速代理，应明确与真冲击不同，不能声称已经有可微力预测。
- **支撑足滑移**：现有 `feet_slide` 已实现，优先调已有项；记录接触期滑移距离，确认不是碰到阶沿造成的假接触。
- **脚底支持面积/距边缘距离**：使用多个脚底采样点，惩罚部分悬空和靠边落点；接触 gate 也应有几何约束，避免策略通过让模型“预测无接触”逃避惩罚。

不要简单增大 `feet_at_plane` 惩罚：该项是接触脚与扫描平面的高度差，不是全局安全落脚规划，也不保证足尖能越过台阶。

### 5.5 站立：奖励稳定，不是机械锁死关节

当前 `stand_still = (sum(abs(q-q_default))-4.0) * zero_command_mask`，权重 -0.3。离默认姿态不远时该项可以是正奖励，不是符号 bug；但它主要约束姿态，没有直接要求所有关节速度接近0。

可增加 `zero_command_mask * mean(qd**2)`，负权重 -0.02～-0.05 起试；配合零速跟踪和接触期脚滑惩罚。采用 mean 后的权重不能直接挪给 sum。上下脚处在不同高度时，需要弯腿保持平衡，不宜把所有关节拉回平地默认角度。若要站立位置保持，还应在进入站立时保存根位置/朝向，并在两套命令/解析状态中携带锚点，不能依赖已经不存在的旧目标。

## 6. 如何设置默认 5% 概率站立

位置：[g1_parkour_target_amp_cfg.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py)，当前已有：

```python
PoseVelocityCommandCfg(
    # 其他参数保留
    resampling_time_range=(8.0, 12.0),
    rel_standing_envs=0.05,
)
```

准确语义：**每个环境每次重采样命令时，独立以5%概率选中站立**。正常命令持续8～12秒；若提前 reset，会重新采样。不代表每个物理步有5%概率停止，也不保证任意时刻恰有5%的环境站立，更不保证策略接到零命令就不会摔倒。

若只计算1024次相互独立的采样，站立标记期望51.2个，标准差约6.97个；小批量、短时间看到比例偏离5%是正常的。应记录 `standing_sample_count / command_resample_count`，与 `zero_command_steps / all_steps` 分开。现有 `standing_env_ratio` 在自定义 runner 中没有写入这份 TensorBoard，且按最大回合长度归一化，不能直接把它当抽样概率估计。

本次修复：

1. `PoseVelocityCommand._update_command()`：先写随机速度，**最后用站立标记清零 vx、vy、yaw**。
2. `ParkourMDP.velocity_command()`：使用完全相同的优先级，避免训练想象与环境不一致。
3. Bernoulli 比较改为 `< probability`，使 probability=0 时严格不选中。
4. 默认数值继续保持0.05；Teleop仍为0，由手柄负责零命令，不会被训练的随机站立机制抢控制。

“零命令时间比例”仍可能超过5%：

- 到达目标0.4m范围内会清零，直到重采样。
- `perlin_rough_stand` 属于随机速度地形。当前随机范围来自全局 `ranges`：vx=vy=0、yaw∈[-1,1]，又将 `|yaw|≤0.5` 置零。虽然它的 per-terrain `velocity_ranges` 写了yaw=0，随机分支用的并非这个字段，所以它实际上混合站立和原地旋转。
- 当前按列均匀分配，该类大约占10%的环境；在理想等长命令、忽略提前结束与目标停车时，修复后的“全零命令”近似为 `0.9*0.05 + 0.1*(0.05 + 0.95*0.5) = 9.75%`。这是机制示意，**不是本次日志测得的占比**。

因此，“5%随机站立”已经满足；如果要求**全局恰好5%的时间静止**，还需重设计专门站立地形、目标到达重采样及持续时间，不能只改一个概率。本报告保留原任务设计，没有将原地转向训练删掉。

验证命令：

```bash
MPLCONFIGDIR=/tmp/instinctmj-audit-mpl .venv/bin/python -m unittest discover \
  -s tests/supermimic -p test_standing_command.py -v
```

结果：3项测试通过。覆盖 N=1/4/17 的站立与随机命令重叠、环境/解析一致性、局部重采样不污染其他环境、约5%抽样、0/1边界、训练默认和手柄配置。测试不等于实机或台阶成功率验证。修改不会热更新已运行的 Python 训练进程，需要后续新启动/恢复才生效。

## 7. 架构如何改，按收益与成本排序

### A. 优先补地形监督，不先堆 MoE 专家

当前深度编码器与 WM/重建一起训练，想象 actor 使用 `z.detach()`；策略没有直接通过 latent 通路给真实图像编码器传回同样的任务梯度。图像重建误差小，不意味着编码器已精确理解踏面边界。

较小改造：为128维latent增加辅助预测头，预测局部高度、前方阶沿距离、左右脚候选落点支撑面；用仿真几何作监督，部署仍只输入深度和本体。训练时记录按地形的辅助误差与通过率，避免只会复原大片平地。可以再试多层卷积如 `[16,32,32]`，但每层 kernel/stride/padding/maxpool 需完整配置并检查18×32输入的最终尺寸，不是只改一个列表就直接恢复旧模型。

### B. Teacher–student：区分“控制不会”还是“感知不会”

训练有特权高度图的 teacher，在固定台阶上先验证可达性能；再训练只用D435i可获得深度和本体的student，蒸馏动作/地形表征，并覆盖student自身偏离teacher后的状态。若teacher也上不去，先解决奖励、动作、接触和课程；若teacher可靠而student失效，重点解决视觉、延迟、视野和噪声。

这是有文献依据的路线，但四足研究的结果不能直接等同于当前G1性能保证。[Learning robust perceptive locomotion，作者项目](https://leggedrobotics.github.io/rl-perceptiveloco/)

### C. 世界模型接触与不确定性

优先增加按地形/接触转换分组的 heldout 状态与接触误差，再试16步训练窗口、较短策略想象、接触附近分层采样。若仍出现“想象中会走、MuJoCo里撞阶”，再用2～3个世界模型的分歧约束策略回报，或混合模型想象与真实仿真策略优化。集成增加算力和实现复杂度；降低不确定性惩罚过强又会导致停滞，必须联合进度指标评估。

SuperMimic论文支持“用可微世界模型训练策略”的方向，不能证明当前自定义视觉、AMP、奖励组合已经正确校准。[SuperMimic作者项目](https://supermimic.github.io/)

### D. 更长视觉记忆与条件专家最后做

若观察到刚看见台阶、进入脚下盲区就失误，可考虑GRU/时序attention或短时局部地形记忆。引入记忆要同时修改 replay序列、想象rollout、reset时隐藏状态、ONNX输入输出与sim2sim控制器。先保持当前接口做辅助监督，成本更低。4专家并不自动对应站立/上阶/下阶/平地；若要这种含义，需要条件输入或监督，并监测专家使用率，避免只增加专家数量。

## 8. 评估流程：不要用总奖励代替上台阶能力

推荐分别评估普通上阶、普通下阶、高台、箱体、缺口、坡面、零命令站立。普通台阶高度如0.08/0.12/0.16/0.20/0.23m；每个格至少20回合，比较同种子、相同扰动、相同目标路线，并报告置信区间。首次排查可先小样本，选中的方案再扩大。

真正通过应要求从障碍前到达另一侧/指定平台、没有失败、仍能停住；增加有命令停滞时间、通行耗时、足尖撞阶、支撑滑移、最大姿态偏差、落地冲击，以及进入零命令后1秒/3秒的根速度、漂移和存活。站立评估应包含平地和阶面双脚不同高度情况。

已有脚本 [evaluate_parkour_terrain.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/scripts/supermimic/evaluate_parkour_terrain.py) 可以作为起点，但当前还不能把输出直接当严格台阶通过率：

- 使用当前代码的训练配置，未自动恢复 run 保存的完整配置。
- 任意到达一个随机目标不等于穿越整个障碍，目标可能就在近处；重采样目标使净进度不可直接比较。
- 环境默认自动reset，脚本在step后读位置/命令，终止步可能读到新回合状态；应设置 `auto_reset=False`，先读取终止前状态，按首回合mask统计，再显式处理reset。
- 仅把 `time_out` 排除于失败；还应正确处理配置中其他 `time_out=True` 项，使用真实terminated/truncated区分。
- 默认每格4个环境、一个seed且混入5%站立，不适合估计稳定的运动通过率。运动与站立基准应分开，固定路线基准去掉随机停车，站立另测。

因此本次没有使用这个脚本的 `--save-best` 自动替你选模型，也没有运行新的GPU评估。建议修正上述评估口径后，先比较190k/192k/194k/214k，再启动新奖励实验。

### 手柄播放的深度模式需要与新训练一致

本run的相机保存为 `continue`，但 `instinct_g1_parkour_teleop_play_cfg()` 的 `legacy_depth=True` 默认将相机设为 `miss`，是为10月27日旧模型兼容。新模型若仍用旧命令播放，会有明确配置不一致；实际影响需同模型A/B确认。

当前PlayConfig没有 `--legacy-depth` 参数，不能直接给命令附加这个不存在的选项。应为新模型的配置调用 `instinct_g1_parkour_teleop_play_cfg(legacy_depth=False)`，或添加显式play参数；保留旧模型的兼容入口。`--no-obs-noise True` 不会替你切换这项深度射线行为。

另一处命令配置细节：当前目标追踪的yaw最终使用全局 `ranges.ang_vel_z` 限幅，没有使用采样出的每环境 `max_command_b[:,2]`。若只修改某一种地形的 `velocity_ranges[...]["ang_vel_z"]`，不应期待转向限幅随之变化；需要同步修改环境与解析命令，或先做所有地形统一限幅的实验。

## 9. 下一轮实验建议

| 顺序 | 实验 | 只改变什么 | 看什么决定保留 |
|---|---|---|---|
| 0 | 固定路线基准 | 修正评估口径、统一深度模式 | 190k附近与214k谁在每类任务更好 |
| 1 | AMP尺度 | 0.25 / 0.10 / 0.05 | 上下阶通过、失稳、动作质量 |
| 2 | 前进驱动 | 速度权重2→3；再单独试平滑不足速项 | 有命令停滞下降且摔倒不增 |
| 3 | 简单到复杂课程 | 先普通0.05–0.18m，再逐步到0.23m，高台另统计 | 各高度的实测成功与回退逻辑 |
| 4 | 落脚目标 | 分别加入净空或落地/支持面奖励 | 撞阶/冲击/悬空脚减少 |
| 5 | 感知与模型 | 地形辅助头或WM窗口；逐项比较 | 按地形heldout误差与MuJoCo通过率一起改善 |

课程升级建议由“移动命令下的实际进度 + 不摔倒”决定，排除站立时间；失败降级，高台和普通楼梯分开。当前代码只按跟踪得分升级，不具备这些约束，需要额外实现。小改动先降低 `max_init_terrain_level`、缩小最高阶高；只调proportion在当前导入路径无效，需先修传递。

顺便解释训练速度：稳定阶段约2.14 iteration/s；`utd=0.4` 表示平均每次iteration采集2.5个向量环境步，即约 `1024×2.5×2.14≈5478` 条MuJoCo环境转换/秒。每次迭代还包含10次WM更新、32步想象策略优化、critic和判别器更新，并不是PPO的一个iteration。`amp: bf16` 是混合精度，与对抗动作先验AMP同名但不同概念；GPU向量化、compile和模型内滚动解释了吞吐，不能据此说物理仿真“少算了”。`perf/wall_h` 和 `sim_steps` 从sidecar继承，不能直接当本run独立耗时；本快照首末事件相隔约15.19小时。

## 10. 本次变更与边界

实际完成：训练日志量化、图表/数据快照、代码与保存配置核对、上述改进方案；修复随机速度覆盖站立，保持训练默认5%，同步想象命令，3项CPU测试通过。

未声称完成：新奖励已提升效果、某checkpoint最优、台阶实测通过率、实机验证。没有启动新训练、改变当前运行进程、重写历史checkpoint，也没有自动修改AMP系数、网络或地形采样。代码修改需要下一次进程加载才生效。

关键来源：本run的 `params/env.yaml`、`params/agent.yaml`、`git/InstinctMJ_ac6cacd.diff`、TensorBoard事件，以及当前源码。可编辑依赖mjlab没有在本run中完整归档，涉及依赖实现的判断以本次检查到的本地版本为准；不要把分析推断当作已做过的消融实验。
