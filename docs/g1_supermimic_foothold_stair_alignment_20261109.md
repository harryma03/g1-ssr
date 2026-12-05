# G1：SuperMimic、落点预测与上下台阶训练的结构对齐方案

日期：2026-11-09。源码审计基线：`f40a85e`。本文结合当前实现解释结构冲突，并提出四项改进方向。

**核心建议：保留 SuperMimic 作为唯一的策略优化主干，让落点预测器提供经过验证的辅助信号，让真实环境中的跨阶、落稳、承重和换脚决定任务是否成功。优先统一物理量和事件定义，再调整辅助奖励的作用时机，最后调整系数。**

本次仅新增分析文档；不修改代码、配置、模型、训练进程或已有报告。文中的结构改造均为设计建议，尚未实施。本文完成源码核对、配置快照核对及 CPU 数值反例检查，没有重新运行策略或仿真，因此不把结构风险写成已经证实的行为主因，也不承诺各目标的梯度能够始终一致。

## 1. 首先区分当前源码与已经启动的训练

| 对象 | 核对结果 | 对分析的影响 |
|---|---|---|
| 当前源码 | `f40a85e`，已包含 `swing_clearance`、按回报采样地形、步态时长与接触抖动统计 | 不能继续用“没有抬脚过程奖励、没有难地形重采样”描述当前架构 |
| 本次读取到的最新日期训练目录 | `2026-11-09_16-30-36_v11_G0`；Git 快照标记 `541cf43` | 不等于已经运行了当前 HEAD 的全部修改 |
| 该训练的环境快照 | `num_envs=1024`、普通踏面宽 `0.45 m`、`feet_air_time=1.0`、`reset_terrain_type.enabled=true` | 分析该训练的奖励贡献，应使用 1.0 |
| 当前源码默认值 | `feet_air_time=2.5` | 修改磁盘源码不会自动改变已启动进程中的奖励配置 |
| 世界模型与想象长度 | `wm_window=8`、`horizon=32`，控制周期 `0.02 s` | 分别为 `0.16 s` 与 `0.64 s` |
| 落点预测 | 未来 `50` 步窗口、连续 `2` 步接触标签、摆动引导全局留出误差门槛 `0.05 m` | 预测窗口上限为 `1.0 s`；接触标签不是承重成功标签 |
| 主要辅助参数 | foothold 系数 `6`、rise 系数 `2`、swing variance `0.03`、clearance 系数 `2`、动作二阶平滑系数 `0.06`、AMP 系数 `0.15` | 系数对应不同量纲、不同调用位置，不能直接按数字大小判断支配关系 |

证据：[最新环境快照][env_snapshot]、[最新 agent 快照][agent_snapshot]、[当前奖励配置][air_cfg]、[落点与净空配置][fh_cfg]。

**地形方向也需要统一。** 当前从中心出生、向局部 `x=+3.7 m` 目标行进时，`pyramid_stairs` 和其 `_high` 版本主要是**下阶**；`pyramid_stairs_inv` 和其 `_high` 版本主要是**上阶**。普通生成器向中心逐级增高，`inverted` 将阶高反号；不能只凭名字解释上、下阶成绩。复杂路径的方向应按实际沿程高度变化标注。[阶梯生成][terrain_shape]、[中心出生原点][terrain_origin]、[目标位置][terrain_target]

## 2. 当前架构究竟如何协作

### 2.1 当前的数据和梯度关系

| 模块 | 当前学习目标和输入 | 对 actor 的影响 |
|---|---|---|
| 策略 actor | 本体与命令历史、深度编码；输出关节动作 | 唯一部署控制器，由想象回报的 BPTT 更新 |
| 世界模型 WM | 真实转移监督下一状态、接触和视觉 latent；使用真值地形、摩擦和时延上下文 | 给 actor 提供多步动力学梯度 |
| 落点预测器 | 真实轨迹中的未来首次持续接触 XY；输入当前状态、动作、前一动作、命令、计时器和真值地形 | 通过预测落点的几何支撑奖励提供状态/动作输入梯度 |
| AMP 判别器 | 真实策略动作窗口与参考动作窗口 | 对想象中的动作窗口提供风格梯度 |
| critic / failure head | critic 拟合想象 λ-return；failure head 以真实终止标签训练 | 提供末端价值与未来生存权重 |
| 地形课程与采样 | 等级由速度跟踪分数决定；类型由环境累计回报等决定 | 改变真实数据分布，间接改变 WM、落点预测器及策略的训练分布 |

当前 actor 更新时，WM、critic、failure head、AMP 判别器、落点预测器的参数已经被冻结；落点预测器也已经只用真实轨迹做监督。**因此，主要问题不是“两个 optimizer 同时乱改同一网络”，也不需要把“冻结落点预测器”作为从零新增的方案。** 需要审查的是冻结网络传回 actor 的梯度是否可靠，以及不同模块对“接触、落稳、成功”的定义是否一致。[策略更新与冻结][actor_update]、[落点监督][fh_sample]

可以把当前 actor 的目标概括为：

```text
J = Σ γ^t × 生存权重_t × (
      与环境共用的解析奖励（含穿透） + 净空项 + AMP + 动作平滑 + foothold
    )
    + γ^H × 生存权重_H × V(想象末状态)
```

这里净空项已经在解析任务奖励函数内计算，公式按语义拆出说明，实际实现不能重复相加。真实 `r_sim` 被存入 replay，但当前 actor / critic 更新没有直接使用真实回报构造校正目标；真实数据主要通过模型、判别器和 failure head 间接约束策略。[真实采集][collect]、[策略目标][actor_update]、[critic 目标][critic_update]

### 2.2 应保留的分工

建议的架构仍然保留单一 actor，辅助模块不直接覆盖关节命令：

```mermaid
flowchart TD
    A[真实仿真轨迹与深度观测] --> B[统一状态 接触 阶段与版本记录]
    B --> C[世界模型监督训练]
    B --> D[落点与接触后结果监督]
    B --> E[AMP 与失败模型训练]
    C --> F[冻结并验证的辅助模型]
    D --> F
    E --> F
    F --> G[SuperMimic 想象与策略更新]
    H[方向与阶段一致的台阶任务目标] --> G
    G --> I[唯一部署 actor]
    I --> A
    A --> J[独立的真实任务评估]
    J --> K[课程升级与辅助引导启用条件]
    K --> A
    K --> G
```

图中“统一阶段记录、接触后结果监督、分场景启用条件、独立任务驱动课程”属于建议新增或扩展的部分，不代表当前已经实现。

## 3. 源码已经能确认的主要冲突

### 3.1 落点预测准确，不等于 BPTT 所需的动作梯度准确

预测器用当前 `S、a、a_prev、cmd、timers、terrain` 预测未来落点；标签则来自之后若干步真实策略的动作序列。网络没有显式输入完整未来动作序列或策略版本。因此它学习的是**当前数据分布下的条件落点**，不是一个独立于后续策略的落脚控制规律。[预测输入][fh_features]、[未来标签][fh_sample]

actor 更新却会沿 `a → predictor → 落点奖励` 求导，同时也沿 `a → WM → 未来状态 → 奖励` 求导。这两条路径对同一次落脚的预测可能不一致。即使平均 XY 预测误差很小，也不能推出在 actor 主动改变动作时，`∂落点/∂动作` 的方向正确。

当前已有全局验证、warmup、ramp、地形等级门控以及 sigma 的 actor 侧 stop-gradient，均有价值。剩余缺口是：按上下阶/边缘状态检查误差、核查动作扰动下的响应、核查与 WM 预测接触的相容性。[现有验证门控][fh_validation]、[不确定性处理][support]

### 3.2 对落地冲击的物理定义，真实侧和想象侧不一致

环境 `impact_velocity` 用**前一帧**足端下降速度乘当前接触；解析奖励用 **S1 下一状态**的足端下降速度。WM 拟合的恰好是 `env.step()` 后的 S1，包括接触求解后的速度；“模型自己不调用接触求解器”不能证明其预测速度就是撞前速度。[环境冲击项][impact_env]、[解析冲击项][impact_an]、[WM 状态目标][wm_state]

单脚接触时，若前帧 `vz=-1 m/s`、下一状态 `vz=0`，在 deadband `0.5`、系数 `-5`、`dt=0.02` 下：

| 计算侧 | 单步奖励 |
|---|---:|
| 环境 | `-5 × 0.02 × (1-0.5)² = -0.025` |
| 完美预测 S1 的想象模型 | `0` |

这是定义层面的反例，即使 WM 的状态预测完全正确也存在。它直接影响下阶“受控落地”的学习信号，但是否为当前不稳主因仍需真实落地片段验证。前帧速度本身也只是撞前速度的离散近似，统一实现不等于已经测得真实接触冲量。

### 3.3 软接触、接触计时器和落点标签代表了三种不同事件

WM 的接触标签来自力历史阈值；真实 timer 来自传感器当前 air/contact time；落点预测标签使用 timer 判断的连续接触。想象中则使用概率 `c` 更新：

```text
air_next     = (air + dt) × (1-c)
contact_next = (contact + dt) × c
foothold_stance_weight = clamp(contact_timer / dt, 0, 1)
```

从 contact timer `0.2 s` 开始，`dt=0.02 s`，固定概率运行 32 步，得到：

| c | 最终 contact timer | 最终 air timer | foothold 支撑权重 |
|---:|---:|---:|---:|
| 0.5 | 0.020000 s | 0.020000 s | 1 |
| 0.9 | 0.180687 s | 0.002222 s | 1 |
| 1.0 | 0.840000 s | 0 | 1 |

`c=0.5` 时既有“空中时长”又有“接触时长”，而 foothold 已走完全支撑分支。软量可以用于可导训练，但不能直接解释成真实持续承重时间，更不能让不同奖励默认它们等价。[真实接触与 timer][sim_contact]、[软 timer][soft_timer]、[落点标签][fh_sample]、[支撑分支][fh_reward]

### 3.4 奖励允许“保持准备动作”，没有完整要求“完成这一步”

当前 SSR 在摆动期间持续支付 `q_swing-0.3`；rise 对预测的高处落点持续加分；airtime 对单支撑的模式时长加分且没有时长上限；clearance 在脚越过前方高度时持续加分。它们没有共同的“完成落稳并交接承重后结算”事件。[摆动奖励][fh_reward]、[airtime 与 clearance][air_clearance]

以下是当前源码系数下的局部奖励算例，假设相关门控全部打开，**不是总体收益，也不是已经观测到的策略行为**：

| 状态 | 每控制步的局部正奖励 |
|---|---:|
| 单脚摆动，预测支撑 `q=1` | SSR 基础 `6 × 0.02 × (1-0.3) = +0.084` |
| 预测落点再高 `0.15 m` | rise 追加 `6 × 0.02 × 2 × 0.15 = +0.036` |
| 一脚摆动、另一脚支撑，模式时长最小值为 `0.6 s` | airtime：当前源码 2.5 对应 `+0.030`；最新运行快照 1.0 对应 `+0.012` |
| 脚停在高 `0.15 m` 立面前 `0.05 m`，踝高 `0.228 m`、前看 `0.12 m`、无水平移动、单脚不接触 | clearance 可为 `+0.020` |

最后一例由当前 `swing_clearance()` 的 CPU 纯函数探针验证；其输入没有速度命令，因此零命令也不会直接关闭它。SSR 摆动分支和 airtime **已经有命令门控**，不能把它们也描述成零命令无条件奖励。

平衡、跟踪、风格等项可能抵消上述收益。可确认的问题是奖励未排除这些局部解，不能据此宣称 robot 一定在“刷分”。调大系数会同时放大期望动作和这些替代动作。

### 3.5 上、下阶以及换脚目标并未使用同一任务定义

rise 只奖励 `max(h_land-h_now,0)`；clearance 的地形门控只使用 `max(h_ahead-h_here,0)`，下降边缘该项为零。下阶仍有速度跟踪、支撑、冲击等通用奖励，但缺少同等明确的受控下降与承重交接目标。[rise][fh_reward]、[clearance][clearance]

airtime 识别单支撑，SSR 分别给左右脚评分；两者没有显式记录“上一只跨到下一踏面的领步脚”。因此下面两种步法都可能取得不错的局部奖励：

```text
交替领步：左脚跨第 1 阶 → 右脚跨第 2 阶 → 左脚跨第 3 阶
固定领步：左脚跨第 1 阶 → 右脚并到第 1 阶 → 左脚跨第 2 阶
```

第二种也可以左右接触交替。**接触交替、步态周期和类人的跨阶领步交替是不同指标。** 高台阶、狭窄落点和受扰恢复中，并步本身可能合理；目标应是适用台阶上的稳定交替，而非所有地形强制同一模板。

AMP 能提供动作风格信号，当前参考列表也已包含上下阶数据；但其输入没有地形、台阶编号或领步事件，10 帧在 20 ms 采样下首尾仅跨 `0.18 s`。局部像参考，不保证整段楼梯正确换脚。[AMP 输入][amp_frame]、[参考列表][motion_list]

### 3.6 “支撑度”和“鞋底净空”都只是代理量

SSR 的支撑度是裁去部分后跟后的脚底采样点与高度图的几何关系；未来支撑以 XY 落点附近的最高地形及 yaw 姿态计算，没有预测落地 z、pitch/roll、接触力或之后能否承重。两步接触标签也不能解释为稳定落脚。支撑分支的单侧 `gap<tol` 还会把几何穿入计为有支撑；真实接触物理能限制此状态，想象模型则需单独校验。[支撑几何][support]、[标签定义][fh_label]

clearance 当前使用 `z_ankle-0.048` 作为鞋底高度。鞋碰撞 capsule 的中轴位于 `-0.048 m`，半径还有 `0.008/0.010 m`；平脚最低几何面约为 `-0.058 m`。这会高估约 `1 cm` 净空。真实净空 2 cm 会被算成 3 cm，在当前 sigmoid 参数下分数由约 `0.303` 变成 `0.500`。脚俯仰时误差还会变化；该项只沿机身朝向查询踝前 12 cm 一个点，不能代表整个鞋的扫掠包络。[鞋几何][shoe]、[净空计算][clearance]、[shoe 环境 offset][shoe_offset]

`foothold_reward_variance_swing` 的输入是无量纲的**支撑缺失比例 rho**，不是落点位置误差。把 0.03 改成 0.02，只能称为收紧几何评分，不能称为“把落点误差限制到 5 cm”。

### 3.7 模型学习、策略想象和视觉编码的可靠范围不同

WM 以 8 步拟合，actor 用 32 步自身生成的动作想象；当前 `latent_gap` 的长窗口留出指标只检查视觉 latent，没有同时验证长时足端状态、接触事件与梯度。critic 可以提供 32 步以外的价值，所以不能直接断言“超过 0.64 s 的跨阶学不会”；真正需要验证的是长时价值和接触梯度是否可信。[WM 训练][wm_update]、[长窗口检查][latent_gap]

深度 encoder 当前通过重建损失训练；想象初始化编码在 `no_grad` 下，actor 输入使用 `z.detach()`。这保留了本体动力学的可导路径，但没有让任务回报直接塑造视觉编码。WM 和落点奖励能看见的真值边缘，不一定被部署 actor 的深度特征准确保留。特权训练本身合理，风险在于缺少困难台阶上的可观测性验证。[编码重建][wm_update]、[actor 视觉路径][imag_core]

### 3.8 课程和地形采样并未以“真实跨阶成功”闭合

当前等级升级依据速度指数分数，线速度升级阈值为 0.5、std 为 0.5，yaw 升级阈值为 0。满回合存活、命令保持不变、实际速度为零时：

| 命令速度 | 线速度分数 `exp(-(v_cmd/0.5)^2)` |
|---:|---:|
| 0.15 m/s | 0.913931 |
| 0.30 m/s | 0.697676 |
| 0.40 m/s | 0.527292 |

均可通过线速度升级门槛。提前失败会降低累计分数，实际命令变化也会改变结果；这个反例说明的是**升级条件不要求跨过台阶**。同时 `dont_wait` 在命令 `vx≤0.3` 时关闭；在实际 `0<vx<0.10 m/s` 的开放区间也是常数惩罚，不能假定它能补齐所有停滞情形。[课程指标][command_metric]、[升级判断][curriculum]、[当前阈值][curriculum_cfg]、[dont_wait][dont_wait]

新增回报采样器使用 `G=Σr_sim` 更新地形类型分布，混合均匀 0.5、低回报优先 0.4、历史 0.1。它能增加低回报地形曝光，但其输入既不是通过率，也不是 actor 使用的完整想象奖励；正的存活和跟踪收益还受回合时长影响。**稳定停在阶前可能具有不低的环境累计回报，采样器不一定把它识别为必须补练的失败。** 等级在旧类型上升级后又可切换类型，同一 level 也不代表不同地形具有相同难度。[采样器实现][return_sampler]、[采样回报来源][collect]

## 4. 四项结构改进方案

以下每项包含应保留的设计、需改变的关系和验收条件。优先级表示建议处理顺序，不代表已经证实其实际影响大小。

### 方案一：统一真实环境与想象训练的物理、接触和奖励语义

**目的：先确保 SuperMimic 在优化正确的量，避免更多训练放大定义误差。**

1. 为每个共用奖励明确 `S_t、S_{t+1}、接触事件、单位、dt、终止处理`。冲击项在两侧使用同一时刻的速度代理；若进一步使用冲量或接触前速度，必须有相应监督或传感记录，不能把 S1 重新命名为撞前状态。
2. 分开定义瞬时接触、首次接触、持续接触、承重成功。真实标签和想象代理各自保留其含义，明确转换关系。不要直接把软概率递推 timer 当作真实时长；在离地/触地附近检查软硬奖励的一致性及梯度。
3. 共用鞋的几何定义，净空和落点支撑使用一致的脚局部坐标、offset 与姿态。先解决平脚 1 cm 偏差，再验证 toe/heel 和完整摆动路径；仅调 `sole_offset` 无法解决俯仰和单点查询问题。
4. 拆分诊断量：共同奖励差额、解析独有塑形项、AMP、foothold、动作平滑分别报告。当前 `sim/analytic_reward_abs_gap` 包含环境中不存在的 clearance，不能直接拿其变化判断 WM 变差，也不能简单减去均值来消除绝对值内的差异。[gap 计算][reward_gap]
5. 明确计费尺度：物理任务项多为 `weight×dt`，当前 AMP 直接按每步系数计费。固定 dt 下并不自动构成 bug；后续改控制周期、事件奖励或训练目标时，必须重新校验单位，不能沿用未经换算的系数。[AMP 计费][style_reward]

**验收：** 固定真实转移，覆盖上阶、下阶、静止、离地、首次触地和持续承重；先比较各共同奖励，后比较总和。几何与时间索引一致的项不应再出现上述确定性反例。容差根据数值精度与传感离散性设定，不用一个总体平均误差掩盖着地瞬间的偏差。

**实施边界：** 日志与离线核对可以先做；时间索引、接触表示、完整鞋几何的统一需要后续代码改造。本次未实施。

### 方案二：落点预测器做“可信的辅助评价”，与 WM 使用同一版本的经验

**目的：保留可导落点引导，同时限制 actor 利用预测器与 WM 的不一致。**

继续保持：WM、落点预测器和 AMP 只从真实经验获得监督；actor 更新时冻结辅助网络参数；部署仍只使用 actor。

建议将更新组织成有质量门槛的小周期：

| 阶段 | 主要动作 | 允许进入下一阶段的依据 |
|---|---|---|
| A：采集 | 用当前 actor 收集真实轨迹，记录策略/模型/奖励版本与地形、方向、接触阶段 | 有足够有效跨阶与失败样本；训练集和留出集分离 |
| B：拟合 | 更新 WM、落点预测、AMP、failure head；encoder 变化也计入版本 | 分场景误差、覆盖率及接触校准达标 |
| C：冻结 | 固定本轮辅助模型与归一化统计，核对 WM 与落点预测的一致性 | 通过动作扰动检查及真实—想象短轨迹比较 |
| D：有限策略更新 | SuperMimic BPTT 更新 actor，辅助奖励受可信度门控 | 固定真实评估集的任务表现未显著退化 |
| E：重新采集 | 用新策略补充真实样本并再次拟合 | 避免长期在旧策略产生的落点标签上优化新策略 |

当前已有 warmup 和交替更新；这里新增的是**版本一致性、分场景质量门槛与策略漂移约束**，不能仅把现有 warmup 数字变大就视为完成方案。

落点可信度需要分三层检验：

- **位置层：** 上/下阶、不同阶高、踏面宽度分别报告 XY 误差、P90/P95、边缘余量和 sigma 覆盖；不能只有全局 5 cm 平均门槛。窄边余量 1 cm 与宽平台余量 10 cm 不应共用相同风险判断。
- **结果层：** 将“能预测接触位置”与“该接触之后能稳定承重”分别建模/统计。没有发生落地的窗口继续作为删失样本处理，不能把窗口末状态伪造为落点；若增设成功概率，失败和删失也要明确区分。
- **响应层：** 从同一可恢复的真实状态，用小幅首动作扰动、固定后续策略和随机条件比较真实落点变化与预测变化。先检验导数方向，再考虑它的尺度；坐标预测准不等于动作导数准。

保留通过预测器输入回传 actor 的梯度，是保持当前 BPTT 辅助引导的关键。**冻结预测器参数不等于把预测结果全部 `detach`。** 若切断所有落点输入梯度，该项可能只剩日志值；若只切断当前动作的直接路径，则仍有经未来状态的路径，但作用已改变，需要作为单独消融验证。

对“预测落点好、WM 却无法在相应时间形成接触”的样本，建议先降低或关闭该样本的摆动引导并补真实数据，不强迫两个模型相互生成伪标签。将来若增加落地时间/成功概率头，应保持真实事件监督，且只在双方覆盖的未来窗口内做一致性判断。

**验收：** actor 更新后，真实落点、触地时序和通过表现随想象改善同向变化；模型不确定性较高的样本不应贡献最大辅助梯度。可监测任务与辅助项对 actor 的梯度范数及余弦：

```text
cos(task, auxiliary) = <g_task, g_aux> / (||g_task|| × ||g_aux||)
```

必须按阶段统计。偶尔方向相反是正常权衡；持续反向且真实任务退化才是降低该阶段辅助权重或修正语义的依据。先记录、诊断，再考虑梯度裁剪/投影，避免机械投影掉必要的稳定性约束。

**实施边界：** 现有参数可用于 warmup、ramp、全局 gate 和权重消融；按样本置信度、动作响应验证、版本约束及新监督头均需后续实现。不能把已存在的门控说成已经解决这些问题。

### 方案三：把台阶奖励组织成“前进—越障—落稳—承重—换脚”

**目的：让辅助目标帮助完成同一个台阶任务，避免抬脚、落点、风格各自取得高分却没有真实进展。**

建议使用以下阶段分工。阶段与事件识别可以先在训练和评价侧实现，不要求立刻给部署 actor 新增真值地形输入，也不要求固定周期硬切换步态。

| 阶段 | 主目标 | 辅助项适合承担的职责 | 不应据此判定成功 |
|---|---|---|---|
| 静止/停车 | 稳定支撑、消除多余运动 | 动作平滑、支撑、姿态；为必要的停车收步保留有限恢复过程 | 脚抬得高、摆得久 |
| 接近阶边 | 沿可行路径前进、形成承重准备 | 速度跟踪与姿态约束；避免提前把必要重心转移压平 | 仅存活或低速跟踪分高 |
| 上阶摆脚 | 鞋的扫掠包络越过立面、趋向可承重踏面 | 净空塑形与可信落点引导 | 原地保持高抬脚 |
| 下阶摆脚 | 对准下一支撑面、控制下降与触地前速度 | 方向相关的落点引导、触地风险、支撑腿控制 | 单纯降低身体或足端 z |
| 接触与承重 | 确认足底接触、限制滑移和冲击、完成负载转移 | 支撑、冲击、脚姿态；结合真实后续结果结算 | 单帧接触或几何 q 高 |
| 下一步 | 在适用台阶上交换有效领步脚 | 跨阶进展与领步事件；AMP 提供协调风格 | 左右接触次数交替但始终同一脚领步 |

具体设计建议：

1. **把终点成功和跨阶进展放在任务层。** 有效落脚需落到沿任务路径的下一可行踏面，随后保持可承重状态并伴随身体进展。第一次触地只启动确认，不立刻等价于“完成一步”。失败终止不能计入成功。
2. **保留探索引导，限制无限停留收益。** airtime 和 clearance 可以在早期帮助学会抬脚，不宜直接全部删除。考虑有上限的时长窗口、相对进展的增量塑形，以及落稳事件结算；防止整段摆动不断领取同一落点的固定正奖励。
3. **上下阶分别定义过程目标。** 上阶关注越障和重心抬升；下阶关注可行下一踏面、受控下降和承重交接。不要把 rise 直接取绝对值，否则落向深坑或快速跌落也可能获益。
4. **交替奖励针对有效领步事件。** 记录上次完成跨阶的脚与踏面关系；只在适合交替的连续楼梯启用。高台阶、平台过渡、侧向绕障与恢复允许并步或调整，不强迫机械左右交替。
5. **让正则随阶段承担明确作用。** 机身/骨盆平直、上身姿态、脚底水平和侧向跨步惩罚不宜统一理解为越强越稳定。保留合理范围，区分摆动、支撑和绕障阶段；不能为了迈得高而全局删除冲击、滑移和关节限制。
6. **统一停车门控。** 当前 SSR/airtime 有命令门控，clearance 没有。应在任务层定义静止、停车收步、运动三类意图；关闭无限期摆动获利，同时允许安全结束正在进行的一步。仅惩罚根部漂移不足以证明关节和足端已安静。
7. **让 AMP 匹配场景，再讨论增权。** 先检查实际采样的上下阶、速度、起停和左右领步参考曝光。若需要更长窗口或条件判别器，单独验证其是否区分领步与承重，而不是直接提高 style 系数。参考数据中有楼梯，不等于判别器已经知道此刻应该上还是下。

若采用潜在函数塑形，可考虑 `F=γΦ(x_next)-Φ(x)`，其中扩展状态 x 包含必要的任务阶段和已完成事件；每个物理转移只结算一次，明确真实终止与时间截断的处理。它比长期支付“保持高脚”更容易约束重复获利，但当前使用有限想象、学习价值及软终止，不能据此保证最优策略完全不变。

**验收：** 完整通过率、有效跨阶数、触地后承重成功率和领步交替率改善，同时不增加冲击、擦碰和失败。若只见 clearance、airtime 或 AMP 分数上涨，方案尚未成立。

**实施边界：** 权重和参考分布可先做独立验证；阶段门控、承重事件、领步状态与增量塑形属于结构变更，本次只给出设计。

### 方案四：用真实任务成功统一课程、采样和模型可信范围

**目的：让数据分布变化、辅助模型更新和台阶能力升级同步，避免系统追逐不同的分数。**

首先把三类量分开：任务能力用于升级，困难与样本覆盖用于采样，奖励用于优化。不要要求三个指标数值完全相同，但必须能解释它们为何服务于同一任务。

建议的课程顺序：平地稳定启停 → 宽踏面低阶分别上/下行 → 连续低阶与领步交替 → 缩窄踏面 → 提高阶高 → 加入转向、侧移、局部遮挡、摩擦变化及混合复杂路段。每次主要增加一个难度；宽踏面通过不能直接视为窄踏面通过。

对现有回报采样器，建议保留均匀曝光下限，补充按方向、类型、等级统计的完整通过率、停滞率、有效跨阶数、失败位置及模型覆盖。难样本优先应兼顾“当前可学习”与“模型是否有足够数据”，避免把模型尚未可靠覆盖的地形突然大量送入强辅助引导。更换地形类型时应检查该类型的能力等级，不能默认同一 level 可以无条件迁移。

WM 的使用范围也应由真实留出误差决定：分别评估 1/8/16/32 步足端位置、根部速度、接触时序及支撑脚滑移；区分真实动作重放与 actor 闭环想象。根据结果比较 horizon 候选，而非直接把 32 改成 64，或把所有长摆动压到 0.64 s 内。更短 horizon 也可能削弱跨阶收益，应与末端价值一起评估。

视觉侧先验证阶边/落差信息是否保留：固定同一观测检查 encoder 更新前后的动作漂移，分台阶区域检查重建和局部遮挡敏感性。若证实重建特征不足，可研究训练侧几何辅助监督或慢更新编码器，但不要未经验证就开放所有网络端到端联合更新；这可能同时改变 WM 的 latent 目标和部署 actor 的输入分布。

critic 若增加真实轨迹校正，必须使用与想象目标一致的奖励定义：共同物理奖励加同版本、可在真实轨迹上计算的辅助项，或明确分开任务价值与塑形价值。**不能直接把原始 `r_sim` 的 TD 目标混入包含 AMP/SSR/clearance 的单一 critic，制造第二套回报语义。** 对解析终止和 learned failure 的合成也要单独校准，避免同一失败风险重复计入后，通过生存连乘过度压低跨阶尝试。

**验收：** 课程升级与真实跨阶能力同步；训练成功不能依赖个别类型或静止回合。固定基准集保持与自适应训练分布独立，防止采样变了以后平均分上涨掩盖某类台阶退化。

**实施边界：** 固定地形评估、相同环境数的参数对照、分开上/下阶观察可以先开展；任务驱动升级、分层采样、价值校正与新模型门控需要后续实现。

## 5. 怎样判断三者真正开始协同

### 5.1 建议的最小验证矩阵

每项使用固定 checkpoint、固定地形与起始条件，明确正常速度、低速、停车三种模式。所有门槛先用基线确定噪声和波动范围，再预先写入实验计划，避免看完结果后改标准。

| 需要回答的问题 | 应记录的证据 | 不能替代它的指标 |
|---|---|---|
| 是否实际走完整段楼梯 | 上/下阶分别统计完整通过、失败、超时停滞；跨阶数与完成时间 | 总 reward、存活时长、terrain level |
| 是否稳定落稳 | 接触后的持续承重、滑移、接触前下降速度/可用的冲量指标、擦碰与失稳 | 单帧几何 safe landing |
| 是否实现合理交替 | 有效跨阶领步序列、同一踏面重复落脚、左右承重时长 | 单纯接触交替或平均 cycle duration |
| 落点预测能否指导动作 | 分场景 XY 尾部误差、覆盖率、动作扰动响应、与 WM 的接触一致性 | 全局平均误差低于 5 cm |
| 想象是否可信 | 多步真实—想象物理状态/接触误差，同一起点下真实与想象回报排序 | 训练 loss 下降或 latent_gap 下降 |
| 零命令是否安静 | 根部漂移、关节/动作变化、足端非必要运动、触地抖动；包含台阶停车 | 只有平均根部速度接近零 |

当前已新增 `gait/swing_duration_mean`、`stance_duration_mean`、`chatter_frac` 等日志，能帮助诊断，但它们没有包含踏面编号与有效领步事件。新步态统计过滤了短于阈值的相位，现有 `safe_landing` 统计仍使用自己的首次接触筛选；比较两者时需说明分母，不能把事件数量不同直接解释成质量改善。[当前步态与落地统计][gait]

### 5.2 实验顺序与归因

| 顺序 | 验证内容 | 继续条件 |
|---|---|---|
| 0 | 固定代码、启动参数、模型与数据快照；核对共同奖励和几何 | 明确当前训练真实使用的版本，无未解释的确定性差异 |
| 1 | 分阶段接触、落点响应、WM 长窗口和零命令检查 | 找到失败集中位置，避免凭总体曲线猜测 |
| 2 | 逐项验证方案一；再验证方案二的单个引导门控/更新机制 | 同源真实评估不退化，辅助梯度更可信 |
| 3 | 分别验证上阶完成、下阶承重、领步事件设计 | 至少对应方向的真实目标改善，不以风格分代替 |
| 4 | 加入任务驱动课程与复杂路段泛化 | 固定评估集仍提升，再扩大训练难度 |

对照应保持环境数、样本预算、起点模型、关键训练参数一致，先做单机制筛选，再复验不同 seed。当前变体脚本中的 G2/G3/G4 都包含多项调整；当前 G3 的配置也已与旧方案文档不同，不能凭组名或旧文档归因。环境数 1024 与 2048 在固定更新 batch 下也会改变每条真实样本对应的训练强度，不能只对齐 iteration 数。[当前变体入口][variants]

仅部署 actor 文件适合 play；结构诊断还需要同一版本的 WM、落点预测器、critic、AMP 及归一化状态。建议保留用于对照的完整训练快照，不能用缺失的辅助状态推断当时的想象机制。本次不执行文件删除或训练启动。

## 6. 当前最应避免的几种调整

| 调整方式 | 为什么不足以解决结构冲突 |
|---|---|
| 一起调大 clearance、rise、airtime | 同时放大持续摆脚收益，仍没有完成和承重事件 |
| 认为缩小 swing variance 就提高了厘米级落点精度 | 它改变的是几何支撑评分核，不是预测误差上界 |
| 因为步态不交替就增加 AMP 权重 | 无地形条件的短窗口风格不直接表示跨阶领步任务 |
| 把所有正则删除以鼓励迈步 | 会同时移除支撑、冲击和物理约束；可能只改善“敢迈” |
| 把 predictor 全部 detach 来消除冲突 | 可能直接切掉它原本提供给 BPTT 的辅助梯度 |
| actor loss 反向更新 predictor，让落点分数更高 | 预测器可以改变答案迎合 actor，而非提高真实预测能力 |
| 只提高 horizon 或只缩短摆动时长 | 没有解决接触模型、末端价值和任务完成的可靠性 |
| 将原始环境回报直接混入辅助回报 critic | 若不统一目标，会在同一价值函数中混合不同回报定义 |
| 以 curriculum level、safe landing 或平均 reward 作为唯一成功标准 | 它们分别存在停滞、几何代理和分布混合的解释边界 |

建议首先完成**真实—想象语义一致性**和**落点引导可信度**核查，再设计上下阶的完成与承重事件，最后调整课程和权重。这样可以保留 SuperMimic 的可导学习优势，并让落点预测、风格和地形采样围绕真实跨阶能力提供辅助。

## 7. 证据说明

全文“已确认”指源码、启动快照或确定性公式所支持的事实；“可能”指需要真实轨迹验证的影响机制；“建议”是尚未实施的架构方案。局部奖励反例没有计入全部正则、生存权重与价值 bootstrap，不能用作策略总体收益或摔倒成本估计。

本报告覆盖当前架构设计，不把旧版本 TensorBoard 曲线或过去的 Teleop + ONNX 抖动直接归因于当前修改。部署侧的观测顺序、时延、动作尺度和 ONNX 一致性需单独对照；训练目标中的零命令问题只构成一个可能来源。

[env_snapshot]: /home/aimech/Project/unitree/InstinctMJ/logs/instinct_rl/g1_parkour_supermimic/2026-11-09_16-30-36_v11_G0/params/env.yaml
[agent_snapshot]: /home/aimech/Project/unitree/InstinctMJ/logs/instinct_rl/g1_parkour_supermimic/2026-11-09_16-30-36_v11_G0/params/agent.yaml
[air_cfg]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:771
[fh_cfg]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/config.py:24
[actor_update]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:489
[critic_update]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:550
[collect]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:296
[fh_features]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/foothold.py:221
[fh_sample]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/foothold.py:243
[fh_label]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/foothold.py:24
[fh_validation]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/foothold.py:285
[fh_reward]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/foothold.py:307
[support]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/foothold.py:88
[impact_env]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mdp/rewards.py:398
[impact_an]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py:369
[wm_state]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/networks.py:112
[sim_contact]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/sim.py:59
[soft_timer]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py:275
[air_clearance]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py:344
[clearance]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py:402
[shoe]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml:94
[shoe_offset]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:1129
[amp_frame]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py:255
[style_reward]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/style.py:43
[motion_list]: /home/aimech/Project/unitree/InstinctMJ/assets/motion_reference/parkour_motion_without_run.yaml
[wm_update]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:374
[latent_gap]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:582
[imag_core]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:246
[reward_gap]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:363
[command_metric]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mdp/commands/pose_velocity_command.py:190
[curriculum]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mdp/curriculums.py:45
[curriculum_cfg]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:961
[dont_wait]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py:325
[return_sampler]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mdp/curriculums.py:60
[terrain_shape]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/terrains/height_field/hf_terrains.py:156
[terrain_origin]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/terrains/height_field/hf_terrains_cfg.py:262
[terrain_target]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/parkour_env_cfg.py:124
[gait]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/runner.py:310
[variants]: /home/aimech/Project/unitree/InstinctMJ/scripts/parkour_variants/launch_variant.py:44

---

## 8. 实施记录（2026-11-09，方案一的落地部分）

依据 §4 方案一，已实施以下代码修改（不改变训练行为数值，仅统一语义与单位）：

| 方案一条目 | 修改 | 文件 | 验证 |
|---|---|---|---|
| 1 冲击时间索引 | 解析侧 `impact_velocity` 改用 **S0（上一步）足端速度** × 本步接触，与环境 `prev_vz` 一致 | `rl/supermimic/parkour/mdp.py`；注释同步 `tasks/parkour/mdp/rewards.py` | §3.2 反例：环境与解析两侧均得 −0.025/脚（新解析此前为 0） |
| 3 鞋几何（平脚部分） | `swing_clearance_sole_offset` 0.048 → **0.058**（含 capsule 半径 0.8–1.0 cm），消除 ~1 cm 净空高估 | `rl/supermimic/parkour/config.py`、`mdp.py` 回退默认值 | 真实净空 2 cm 时 sigmoid 0.500 → 0.303 |
| 4 差额拆分 | 新增 `sim/analytic_gap_common_per_s`（共同物理项差额）与 `sim/analytic_extras_per_s`（clearance + 穿透） | `rl/supermimic/parkour/runner.py` | 不再用混合了解析独有项的总 gap 判断 WM 质量 |
| 5 AMP 计费尺度 | `style_reward_coef` 0.15 → **7.5**，style 奖励统一乘 `dt`；每步数值不变（7.5×0.02=0.15） | `style 调用处 runner.py`、`config.py` | 所有 `reward_term` 现在同为 `weight×term×dt` 单位 |
| 2 接触事件语义 | 在 `advance_feet_timers` 文档中明确三种接触事件（瞬时/首次/持续承重）及软概率递推的代理含义 | `rl/supermimic/parkour/mdp.py` | 文档级，未改行为 |

**尚未实施**（保持边界）：完整鞋扫掠包络与俯仰、接触冲量传感、方案二的版本门控与动作扰动检查、方案三的阶段结算与领步事件、方案四的任务驱动课程。
