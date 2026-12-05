# Instinct-stairs-Teleop-PPO-G1-V0：TR-Net 论文对照与训练任务审计

审计日期：2026-11-14。项目：`/home/aimech/Project/unitree/staris-mj`。

审计基于当前工作区源码（HEAD `f3698bc`，包含尚未提交的 PPO/TR-Net 实现）、实际安装的 `instinct_rl` / `mjlab`、指定论文、部分训练日志及 CPU 反例。**本次只新增审计文档，没有修改训练代码、配置、checkpoint，没有启动或停止训练。**

版本口径：初次源码快照在 16:01，日志读取在 16:03；审计期间发现奖励配置及实现另有更新，已于 **16:16（UTC+8）** 重新解析最新配置并补测。最新默认 `climb_progress=8`、`foot_center_lateral=-5`、`is_alive=20`，并启用 `dont_wait_climb_aware`。历史 run 的配置与这些最新默认值不能混为一谈；下文单独标明旧权重反例和最新结果。

论文依据：

- **[START: Traversing Sparse Footholds with Terrain Reconstruction](/home/aimech/下载/2512.13153v1.pdf)**，arXiv:2512.13153v1。重点核对第 3～5 页，§II-B/II-C、公式 (4)～(6)、图 2/3/5。
- **[SSR: Scaling Surefooted and Symmetric Humanoid Traversal to the Open World](/home/aimech/下载/2605.30770v1.pdf)**，arXiv:2605.30770v1。重点核对 §3.1～3.4、公式 (1)～(3)、附录 A.4/A.5。

文中的“已复现”指实际执行当前 Python 方法、网络或 CPU MuJoCo 检查后得到的结果；“结构风险”表示路径已确认，但对最终通阶能力的影响仍需对照实验；“论文差异”不自动等同于 bug。

## 1. 核心判断

**当前实现是“CNN + MLP 高度图辅助监督 + 共享 AMP 的 PPO”，不能视为完整 START TR-Net，也没有实现 SSR 的完整落点预测、等变对称增强和分地形多判别器机制。**

最需要优先处理的是：

1. **监督标签不够干净。** 高度图射线会命中机器人自身；漏射线被填成世界坐标 `z=0`，会制造与地形无关的标签。
2. **课程分布存在确定 bug。** 阶段配额统计没有扣除旧列人数；先迁移地形再计算旧 episode 行程，还会造成虚假的通行距离和升级。
3. **TR-Net 与 PPO 的更新耦合没有明确约束。** 两个优化器更新同一组参数，辅助更新发生在 rollout 采集中，会改变正在采样的 Actor，且不受 PPO clip 直接约束。
4. **续训与任务语义不完整。** 辅助优化器没有存档；课程计数从新环境的零开始；左右镜像的符号不正确；脚底支撑判断实际只用了两个点。

这些问题足以使“TR-Net MSE 降低”与“机器人能更稳定地上下台阶”脱节。**应先修复标签和训练状态管理，再判断网络容量、奖励系数是否需要调整。**

## 2. 当前训练链路到底是什么

任务注册到 `StairsTrNetPPORunner`，算法为 `WasabiPPO`。没有 SuperMimic 世界模型展开或 BPTT；SSR 的“想象落点”也不等于 SuperMimic 的“想象动力学”，两者不能混用概念。

```mermaid
flowchart TD
    A[8 帧 18×32 深度] --> B[CNN + MLP，128 维特征]
    B --> C[线性高度图头，561 维，tanh×1.5]
    B --> D[拼接本体历史、128 维特征及 561 维预测图]
    C --> D
    D --> E[4 专家 MoE Actor]
    E --> F[MuJoCo 执行动作]
    F --> G[PPO 轨迹、任务奖励、共享 AMP 奖励]
    G --> H[PPO 更新整个 Actor-Critic，包含 TR-Net]
    F --> I[下次 act 前，当前 torso 周围俯视射线]
    I --> J[当前相对根高度标签]
    J --> K[每次 act 后单独执行 MSE Adam 更新]
    C --> K
    K --> B
```

默认网络输入端包含 128 维视觉 latent 和 561 个高度值；`INSTINCT_STAIR_PPO_TRNET_AUX_ONLY=1` 才仅保留 latent。高度图只是直接拼接到 Actor，并未经过 START 的地图 CNN、Transformer 融合和 I-E Estimator。当前 Critic 使用本体历史、额外根速度及独立深度编码器，也不是 SSR 的三价值头和完整特权几何输入。

依据：[任务注册](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/__init__.py:68)、[网络配置](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/rl_cfg_ppo.py:71)、[TR-Net](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/trnet.py:46)、[训练 hook](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/stairs_trnet_runner.py:49)。

## 3. 两篇论文与当前实现的关键差别

| 机制 | START / SSR 的设计 | 当前实现 | 对台阶训练的意义 |
|---|---|---|---|
| TR-Net 输入 | START 融合深度和本体特征；SSR 也采用跨模态编码 | TR-Net 仅接收深度，本体信息在后面的 Actor 才拼接 | Actor 知道身体运动，不代表重建模块知道如何补偿相机运动 |
| 时间记忆 | START、SSR 均有 GRU | 将 8 帧作为 CNN 通道，没有循环记忆 | 有限帧栈有时间信息，但不等价于维护遮挡区域的空间记忆 |
| 重建细节 | START 的粗图 MSE + U-Net 细图 L1 | 单个线性输出头，仅 MSE | 阶沿可能被平均成坡面，不能只评估整图均方误差 |
| 初期地图使用 | START 用 AdaSmpl 按训练表现混入真实高度图，部署只用预测图 | 从第一步开始使用预测值，没有该过渡机制 | 早期随机高度图直接扰动 Actor；属于待验证设计选择 |
| 地图范围 | START 前 1.1 m、后 0.5 m、宽 0.8 m | 当前前后各 0.8 m、宽 0.8 m | 少了前方 0.3 m 的预见范围，并增加后方重建负担 |
| 落点指导 | SSR 预测摆动脚首次有效未来接触分布，使用 Gaussian NLL；支撑与摆动都有评估 | PPO 任务没有未来落点预测器，只在接触时给几何奖励 | 当前没有 SSR 的落地前修正机制 |
| 支撑度 | SSR 在鞋底区域按高度兼容性统计支撑比例 | 每脚两个点的高度极差 | 无法代表鞋底面积、横向悬空或支撑比例 |
| 对称性 | SSR 用等变编码及 latent/状态/动作一致的镜像增强 | 只有 reset 时交换左右关节 | 不等价于对称策略训练；交换实现还存在符号错误 |
| 动作风格 | SSR 每类地形一个判别器 | 一个无地形条件的 AMP 判别器 | flat/up/down 参考分配不等于风格目标隔离 |

### 3.1 必须纠正对 START 消融的解释

当前 `trnet.py` 和 `docs/STAIRS_PPO.md` 用“去掉 proprioception 精度只略降”解释删去本体输入。START 第 5 页 §III-B.1 实际说明：无 GRU 的误差最高；无本体输入仅比无 GRU 略好，原因是缺少运动状态会削弱当前观察与历史地形的关联。论文并没有说它与完整 TR-Net 几乎相同。

当前同时删除本体输入、GRU、细化解码器，又改变地图利用方式，属于多个设计一起变化。不能用论文的某一个单因素消融替这个组合提供性能保证。

### 3.2 简化可以做，但应有正确的验证目标

为了保持 ONNX 无状态推理而选择帧栈，是合理工程权衡。需要验证的是：遮挡台阶、机身俯仰、转向、下阶和随机相机延迟时，预测图是否还准确；不能只以“8 帧比 2 帧多”证明它替代了 GRU。

当前深度输入还有随机延迟、停帧和安装扰动，而监督目标来自当前状态。**用延迟视觉估计当前地图并非天然错误，也不是已经确认的一帧错位 bug；但没有本体运动输入和时间补偿，会提高这个预测问题的难度。**

依据：[相机噪声与延迟](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:365)、[深度历史采样](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/envs/mdp/observations/exteroception.py:113)。

## 4. TR-Net 监督与训练过程的问题

### B01 · P1 · 高度图 GT 会把机器人自身当成地面【已复现】

`heightmap_scanner` 使用默认 `include_geom_groups=(0,1,2)`，只排除附着的 `torso_link`。机器人其余身体及鞋底几何也在可命中的组中，因此向下射线会击中腿、手臂、骨盆等。

本次用任务的带鞋 G1 MJCF、任务初始关节姿态、同一 561 点网格、相同 geom group 和 body 排除条件，在 CPU MuJoCo 平面场景中实测：

```text
561 条射线：530 条命中地面，31 条命中机器人自身。
被当作“地形”的身体表面高度：0.1304～0.8973 m。
命中对象包括骨盆、髋关节、踝部、肘部和腕部。
```

这是可复现的标签污染机制。**31/561 是该受控场景的结果，不是整段训练的污染比例**；GPU 环境中的逐帧比例还应记录实际命中 geom ID。

影响：平面上也可能出现随关节运动变化的“地形凸起”；网络被要求预测身体几何，而 Actor 把它当作地面使用。MSE 降低可能意味着学会了这种错误标签。

建议：给地形几何建立明确过滤条件，GT 和支撑查询仅命中地形；不要假设“排除 torso”就排除了整个机器人。修复后验证改变机器人姿态不会改变同一世界地面点的高度。

依据：[GT 传感器配置](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/g1_stairs_ppo_env_cfg.py:102)、[默认几何组](/home/aimech/Project/unitree/mjlab/src/mjlab/sensor/raycast_sensor.py:418)、[只排除当前 body](/home/aimech/Project/unitree/mjlab/src/mjlab/sensor/raycast_sensor.py:548)、[G1 几何组](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml:98)。

### B02 · P1 · 漏射线填世界高度零，破坏相对地图语义【已复现】

`_privileged_heightmap()` 把 `distances<0` 的命中高度改为零，然后算 `ground_z−root_z`；脚底查询 `_foot_height_samples()` 同样填零。

对实际 GT 转换方法做竖直平移反例：

| 场景 | 有效地面射线标签 | 漏射线标签 |
|---|---:|---:|
| 根高 0.9 m、地面高 0 m | −0.9 m | −0.9 m |
| 整个场景一起抬高 2 m | −0.9 m | −2.9 m |

相对几何完全相同，但漏射线标签改变了 2 m；第二个目标还超出网络 `tanh×1.5` 的输出范围。楼梯不同绝对高度因此可能引入与可行走几何无关的监督偏差。反例证明的是处理规则错误，尚未统计实际训练漏射率和越界率。

建议：保留有效性 mask；明确“缺测”“无支撑”和“已知远处地面”的区别。重建 loss 对不可监督点做 mask，支撑度则对已确认悬空的区域计入无支撑，不能一律当作可踩的零高度，也不能一律删掉后宣称完全支撑。标签裁剪、预测范围和置信度应使用一致约定。

依据：[GT 转换](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/stairs_trnet_runner.py:61)、[脚底缺测处理](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/rewards_ppo.py:44)。

### B03 · P1 · 辅助更新直接改变采样策略，绕过 PPO clip【参数重叠已复现；影响待对照】

PPO 的优化器使用整个 `actor_critic.parameters()`；runner 又为 TR-Net 全部参数创建 Adam。TR-Net 输出送入 Actor 时没有 detach，因此两者拥有相同的 TR-Net 参数。

本次构建实际 `EncoderMoEActorCritic`、实际 TR-Net block 和 PPO，使用符合当前 768 维本体历史、8×18×32 深度结构的合成输入：

```text
辅助优化器参数张量：12 个。
与 PPO 优化器重合：12 个。
仅做一次 MSE 更新、完全不做 PPO 更新：
  Actor 动作均值平均绝对变化 = 0.000329
  最大绝对变化 = 0.001526
```

这些数值只证明辅助更新会改变策略，不代表训练中漂移大小。当前一轮 24 个 rollout 步，每步都执行一次辅助更新；之后 PPO 再执行 5×4=20 个 minibatch 更新。辅助 Adam 默认学习率 `3e−4`，PPO 则自适应调节。

问题并不是“有两个优化器就一定错误”。SSR 也使用多个优化器。问题是这里**共享参数、独立动量、交替目标和更新时机没有明确隔离**：

- rollout 内策略持续改变；保存的逐步旧 log-prob 仍有意义，但不再对应整轮固定的行为策略。
- 辅助更新造成的策略变化不受 PPO surrogate clip 约束；进入 PPO 更新时，ratio/KL 可能已经发生变化。
- PPO 可以改变高度图头以增加动作回报，辅助 Adam 随后又将它拉回几何目标，产生目标竞争。
- 启用 `AUX_ONLY` 仍不能消除共享 trunk 的更新耦合，只是去掉直接高度图输入。

建议选择清晰的参数所有权和更新边界：至少在 rollout 中固定参数，在收集完整批次后更新；随后根据设计采用联合损失统一优化，或隔离感知优化并通过冻结/快照约束策略变化。仅给高度图输出加 detach，并不能消除感知网络更新后数值输入改变造成的策略漂移。

验收应增加：辅助更新前后动作 KL、PPO 首个 minibatch 更新前 ratio/clip fraction、辅助梯度与 PPO 梯度的夹角或范数，以及 PPO 更新后的留出重建误差。

依据：[辅助 Adam 与更新时机](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/stairs_trnet_runner.py:41)、[监督步](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/trnet.py:124)、[PPO 参数所有权](/home/aimech/Project/unitree/InstinctMJ/.venv/lib/python3.13/site-packages/instinct_rl/algorithms/ppo.py:89)、[PPO ratio 与 KL](/home/aimech/Project/unitree/InstinctMJ/.venv/lib/python3.13/site-packages/instinct_rl/algorithms/ppo.py:223)。

### B04 · P1 · 续训没有恢复 TR-Net 辅助优化器，也没有恢复课程时钟【已确认】

`StairsTrNetPPORunner` 没有覆盖 save/load。父 runner 保存算法状态，但辅助 `trnet_opt` 属于 runner，自身不在算法 state dict 内。

本次读取 `2026-11-14_13-58-25_stairs_ppo_trnet_v10/model_2000.pt`，顶层键为：

```text
model_state_dict, optimizer_state_dict,
discriminator, discriminator_optimizer, iter, infos
```

**TR-Net 权重已经随 Actor 保存，缺的是辅助 Adam 的一阶/二阶动量及步数，不是整个 TR-Net 丢失。** 续训时辅助优化器重新创建，无法保持中断前相同的学习动态。

另外，阶段地形课程使用 `env.common_step_counter`，新环境从零开始；checkpoint 恢复了 runner 的 iteration，却没有恢复该环境计数。因此，加载高迭代 checkpoint 后，默认课程仍从 48,000/96,000 步之前的阶段重新执行。对 PPO 的 24 步/轮，它们约对应 2,000/4,000 轮，不是源码沿用的 1,500/3,000 轮注释。

建议：保存并恢复辅助优化器状态和课程阶段时钟，或显式声明“重新热身”的续训模式。用中断前后同一固定 batch 的更新结果检查一致性。

依据：[runner 初始化](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/rl/stairs_trnet_runner.py:29)、[父类保存/读取](/home/aimech/Project/unitree/InstinctMJ/.venv/lib/python3.13/site-packages/instinct_rl/runners/on_policy_runner.py:407)、[环境时钟初始化](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/envs/manager_based_rl_env.py:74)、[课程时钟读取](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/curriculums.py:139)。

## 5. 课程与任务构建中的确定问题

### B05 · P1 · 阶段配额计数不守恒，平地热身可能重新引入楼梯【已复现】

`staged_terrain_quota()` 先统计所有环境当前列人数，然后对每个待 reset 环境选择最大缺额列，只做 `counts[new_column] += 1`，没有减去这个环境原来占用的人数。同列不迁移时也额外加一，累计统计不再代表真实人数。

直接调用当前函数的反例：

| 初始分布（flat/up/down） | 目标 | 重置全部 100 个环境后的真实分布 |
|---|---|---|
| `[100,0,0]` | `[100,0,0]` | **`[34,33,33]`** |
| `[30,35,35]` | `[30,35,35]` | **`[34,33,33]`** |

这不是四舍五入误差。即便某一阶段已经达到目标，批量 reset 也会破坏它；目标占比为零的列也可能被选中。它同时改变 TR-Net 训练图像分布、AMP 组比例和策略面临的难度。

建议：为待重置环境先释放旧占用，再按剩余配额分配，或采用明确的目标计数算法；验证每次更新后的计数总和等于 `num_envs`，零配额列不被分配，稳态配额不会被重复 reset 破坏。

依据：[配额循环](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/curriculums.py:152)。

### B06 · P1 · 先换地形再评价上一回合距离，产生虚假升级【已复现】

运行时课程顺序为 `stair_quota_stage → terrain_levels`。第一个函数先改变类型和 `env_origins`；第二个函数仍用机器人尚未 reset 的旧位置减去已经改写的新 origin，并使用上一回合累计的 tracking 指标。

受控反例中，机器人在旧单元只移动了 0.5 m；第二个环境被迁移到相邻、相距 8 m 的新列。随后 travel 被算成 `sqrt(8²+0.5²)=8.0156 m`。给定 tracking=0.8，当前代码会判定升级，而同一旧轨迹按正确原点不应升级。

这会污染课程等级，使 TR-Net 更早暴露在并未掌握的台阶上，并让日志中的等级失去通行能力解释。

建议先用旧类型、旧 origin 完成旧 episode 评价，再执行列迁移和新回合初始化；迁移后等级应遵从目标类型的课程状态。不要仅通过调大 `min_travel_up` 掩盖顺序问题。

依据：[课程配置顺序](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/g1_stairs_env_cfg.py:235)、[行程计算](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/curriculums.py:74)、[顺序执行课程](/home/aimech/Project/unitree/mjlab/src/mjlab/managers/curriculum_manager.py:112)、[课程先于物理 reset](/home/aimech/Project/unitree/mjlab/src/mjlab/envs/manager_based_rl_env.py:580)。

此外，当前 travel 是水平距离模长，尚未直接验证向目标推进、上/下阶高度变化或是否稳定通过。修正顺序后，仍应把“达到等级”与“通过整段台阶”分开评价。

### B07 · P1 · 左右镜像对位置与速度使用不一致的符号【已复现】

`mirror_leg_start()` 对所有左右命名关节交换位置，却把所有交换后的速度都取负。真实镜像应按关节轴选择符号，并对位置和速度使用同一个线性变换。仓库已经有 G1 的映射/符号表：hip pitch 保持符号，hip roll/yaw 反号等。

用 `[左髋 pitch, 左髋 roll, 右髋 pitch, 右髋 roll]` 举例：

```text
输入 q  = [0.2,  0.1, 0.3, -0.1]
输入 qd = [1.0,  2.0, 3.0,  4.0]

当前输出 q  = [0.3, -0.1, 0.2,  0.1]
正确镜像 q  = [0.3,  0.1, 0.2, -0.1]
当前输出 qd = [-3.0,-4.0,-1.0,-2.0]
正确镜像 qd = [ 3.0,-4.0, 1.0,-2.0]
```

该函数还遍历所有 `left_`/`right_` 配对，不只腿部。初始速度为零时会掩盖速度问题，但不能证明变换正确；roll/yaw 初始姿态或随机扰动仍受影响。

建议复用并校验资产的按关节名映射，检查关节限位、正向运动学的空间镜像和速度一致性。若要实现 SSR 式对称学习，还需要观察、动作、latent 和训练样本的一致增强；正确 reset 镜像本身也不能保证连续左右交替迈阶。

依据：[镜像实现](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/events.py:290)、[已有 G1 镜像符号](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/assets/unitree_g1.py:501)、[参考动作使用的相同位置/速度变换](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/motion_reference/motion_reference_manager.py:1018)。

## 6. 脚底奖励与论文定义并不一致

### B08 · P1 · “鞋底支撑区域”实际只有两个纵向点【配置已复现】

当前左右脚扫描配置均为：

```text
GridPatternCfg(resolution=0.12, size=(0.12, 0.0))
实际射线：(-0.06, 0, 0)、(+0.06, 0, 0)，每脚只有 2 条。
```

这无法衡量整只鞋底的支持面积，也没有横向采样。横向悬空、脚掌一侧越界、脚尖/脚跟局部缺支撑，都可能被两个点遗漏。

START 的公式 (6) 使用**距边缘的水平距离区间**；当前 `max(height)−min(height)` 测的是**高度差**。相同阶高、不同悬空比例可以得到完全相同的 spread。代码注释“2 cm 高度差对应离边缘约 2 cm”没有几何依据。

SSR 则按鞋底区域的有效支持点比例定义 deficiency，还在摆动阶段对未来落点分布求期望。当前 `exp(−(spread/0.015)²)` 与该比例不是同一个量。

建议针对 G1 实际鞋底几何构造二维支撑采样；验证左右边缘、前后边缘、部分悬空和不同阶高的反例。若实现 START 边缘奖励，应计算边缘距离；若实现 SSR 支撑奖励，应计算支撑比例，并另行训练未来接触预测器。不要给同一极差代理同时冠以两个论文公式的含义。

依据：[脚部传感器](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py:349)、[极差与奖励](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/rewards_ppo.py:57)。

### B09 · P2 · 奖励仍可奖励停留；`climb_progress` 不是势函数差分【已复现】

`foothold_support` 对每只平稳接触脚给约 1 的原始分数，双脚站立为 2。权重 0.5、`dt=0.02` 时，每步约 +0.02。它可以作为稳定性奖励，但注释说“不能被站立获取”不成立；注释提到的 SuperMimic `stand_still_coef` 也不会自动出现在这个 PPO 路径中。

`climb_progress` 返回 `clamp(root_z−start_z,0,1.2)`，并非 `γΦ(s_next)−Φ(s)`。机器人抬高 0.2 m 后原地保持，当前函数仍逐步返回 0.2；按审计初期的权重 3、`dt=0.02`，保持 10 秒获得约 **+6.0**；最新权重提高到 8 后，同样行为获得 **+16.0**。它没有上阶地形门控，机身伸展或跳起也可能改变根高度。

这不证明策略一定会利用它；但当前公式奖励“保持较高根位置”，而不是只奖励“新增通阶进展”，不应称为策略不变的 potential-based shaping。

建议把姿态/支撑稳定性与通阶进展分开定义；进展应结合目标方向、地面高度变化、有效落脚及阶段完成，避免只抬身体或原地保持。PPO 可从非可导奖励学习，不应把 SuperMimic 的解析梯度问题原样套到 PPO。

依据：[接触支撑奖励](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/rewards_ppo.py:93)、[高度奖励](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/rewards_ppo.py:138)、[权重](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/g1_stairs_ppo_env_cfg.py:67)。

### B10 · P2 · play 奖励缺少出生高度记录，训练/评估口径不一致【配置已确认】

训练工厂添加了 `record_stair_start_z`，play 工厂只添加奖励和传感器，没有添加这个 reset event。运行时检查结果：

```text
训练：有 record_stair_start_z。
play：没有 record_stair_start_z，但有 climb_progress 奖励。
```

该奖励在 `_stairs_start_z` 不存在时返回零。最新新增的 `dont_wait_climb_aware` 在 play 中也因缺少出生高度而退回原始停滞惩罚，训练中则按累计高度减弱惩罚。它们不会改变已加载策略的前向动作，但 play 中这些奖励和总回报不能直接与训练比较。`STOCK_REWARD` 消融分支在 play 中也没有同样的条件处理。

另外，当前源码默认 tread 为 0.30 m，v10 保存的 env.yaml 为 0.35 m；play 入口从当前任务工厂取配置，没有自动重建该 run 的完整 env.yaml。除非用户显式传入相同环境变量，否则检查同一 checkpoint 也可能是在另一套几何上。应在评估文件中保存实际 rise/tread、命令、噪声开关和 checkpoint 路径。

依据：[训练与 play 工厂](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/g1_stairs_ppo_env_cfg.py:173)、[play 加载当前配置](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/scripts/instinct_rl/play.py:713)、[v10 保存环境](/home/aimech/Project/unitree/staris-mj/logs/instinct_rl/g1_stairs_ppo/2026-11-14_13-58-25_stairs_ppo_trnet_v10/params/env.yaml)。

### B11 · P1 · 最新防停滞逻辑会在累计爬升后长期关闭惩罚【补充复现】

16:16 核对的最新版本把 `dont_wait` 替换成：

```text
原始停滞惩罚 × [1 − clamp((root_z−start_z)/0.30, 0, 1)]
```

这判断的是相对出生位置的高度增量，并不判断“当前是否正在爬升”。实际调用该函数，设置前进命令为 0.5 m/s、当前速度为零：

| 相对出生根高度 | 原始停滞量 | 新停滞量 | 按最新权重 8 静止保持 10 秒的 climb_progress 回报 |
|---|---:|---:|---:|
| 0 m | 1 | 1 | 0 |
| 0.15 m | 1 | 0.5 | +12 |
| 0.30 m | 1 | 0 | +24 |
| 0.45 m | 1 | 0 | +36 |

因此，只要保持在比出生点高 0.30 m 的位置，即使已经停止前进，这一项停滞惩罚也一直为零，同时 B09 的累计高度奖励持续发放。最新 `is_alive` 又提高到 20，可能进一步强化“爬一两级后停住”的局部解。**这是已复现的奖励条件漏洞，不是已经证明策略一定会采用该行为。**

建议把短暂放宽停滞惩罚限定到实际迈阶过程，例如有限时间窗口内的有效落脚、沿路径进展和有界的上阶阶段；不要用累计根高度永久豁免。应同时测试上阶中途暂停、上完后平台停留、下阶、身体伸展和零速命令，并保持与 B09 的进展奖励定义一致。

依据：[最新奖励替换](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/g1_stairs_ppo_env_cfg.py:161)、[累计高度豁免实现](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/mdp/rewards_ppo.py:160)、[原始停滞条件](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/mdp/rewards.py:56)。

## 7. 尚未实现的 SSR 机制与 TR-Net 能力边界

### 7.1 地形分组 AMP 仍不是多判别器 AMP

当前 `StairsAmpAlgoCfg` 继承 `WasabiPPO`，只创建一个判别器，输入没有地形类型。参考动作在环境端来自对应组，并不能使一个无条件分布判别器自动变成 `D_flat`、`D_up`、`D_down`。

SSR §3.4 明确使用分地形判别器，并在消融中比较共享判别器。当前共享版本可以作为基线，但不能声称已经复现这项机制。若台阶行为仍偏平地碎步，应在修复采样后再对照单判别器与条件/多判别器，保留样本 group 元数据。

依据：[当前算法配置](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/rl_cfg_ppo.py:109)、[实际 AMP 处理](/home/aimech/Project/unitree/InstinctMJ/.venv/lib/python3.13/site-packages/instinct_rl/algorithms/wasabi.py:91)。

### 7.2 当前没有落地前引导，不能把接触奖励当作 SSR 的预测机制

SSR 从状态和动作预测首次有效未来接触分布，用不确定性加权的支撑缺失评估摆动脚。当前 PPO 的两项脚底奖励均乘 contact mask，摆动时为零；没有相应未来标签、NLL 训练、预测方差或可靠性门控。

接触后奖励仍可通过 PPO 的回报传播影响此前动作，但它没有 SSR 所强调的显式落地前密集信号。这属于设计缺失，不是只调高 `foothold_support` 权重就能补齐的功能。

### 7.3 当前 TR-Net 容易得到整图较低 MSE，却丢失阶沿

纯 MSE、有限视觉上下文、没有本体输入、没有细化头，都会使不确定区域倾向平均预测。相机未看见的脚下/身后区域又缺少长期记忆；跨台阶时，相同深度外观可能对应不同身体高度或运动阶段。

当前还允许 128 维隐特征直接进入 Actor，策略可能绕过显式高度图。加入一张预测地图，不等于策略必然使用它。应分别测试：保留 latent 时置零/扰动地图、保留地图时屏蔽 latent，并检查行为变化；这类诊断应避免把分布外扰动结果直接当作性能结论。

推荐增加近阶沿误差、阶高误差、边缘位置误差、脚底支撑分类、可见/遮挡区域误差，并在独立地图与轨迹上评估。没有这些检查，不能仅用一个全局 MSE 判断模型足以支撑落脚。

## 8. 实际日志提供了什么证据

下面读取了 TensorBoard 原始事件，而不是只引用既有分析文档。数值为 16:03 读取快照的最后一条对应标量；不同指标的最后记录步可能相差一轮。v10 当时仍有日志增长。该快照不能评估 16:09～16:10 新修改的奖励效果，后续启动的 run 需另行评估。

| run | 最后训练 iteration | 高度图 MSE（m²） | √MSE 约值 | 平均 episode 长度（步） | 平均课程等级 |
|---|---:|---:|---:|---:|---:|
| TR-Net v1 | 114 | 0.010222（iter 112） | 10.11 cm | 2.45 | 0.000 |
| TR-Net v3 | 313 | 0.009536（iter 312） | 9.77 cm | 9.22 | 0.000 |
| TR-Net v8 | 19999 | 0.006687 | 8.18 cm | 322.98 | 0.267 |
| TR-Net v9，续训 | 20205 | 0.008060（iter 20204） | 8.98 cm | 32.82 | 0.000 |
| TR-Net v10 | 2117 | 0.007532（iter 2116） | 8.68 cm | 229.72 | 0.080 |

这表支持的结论有限：

- 重建 loss 在一些运行中降低，但并没有伴随明确的高课程等级；更不能由此推出上、下阶通过率。
- 指标是在线训练样本上的 **MSE 指数滑动平均**，不是独立留出地图误差；√MSE 只是将该标量换成便于理解的长度尺度。
- 对 10～20 cm 级高，约 8～10 cm 的整体误差尺度值得警惕，但不能据此断言每个阶沿都错了同样距离。需要查看误差分布和预测图。
- v8 的 PPO 学习率末期为 `1e−5`，辅助 Adam 仍固定 `3e−4`。这支持检查更新耦合，但**不能仅凭学习率下降断定 TR-Net 导致 KL 过大**。
- v9 续训表现变化不能只归因于辅助优化器或课程重启，还可能包含奖励、配置和采样变化；需要保持其余条件相同的续训对照。
- v1/v3/v8/v10 的奖励和动作噪声设置并不完全相同，不能将其当成单变量的 TR-Net 学习曲线。

事件文件所在目录：[v1](/home/aimech/Project/unitree/staris-mj/logs/instinct_rl/g1_stairs_ppo/2026-11-13_12-50-28_stairs_ppo_trnet_v1)、[v3](/home/aimech/Project/unitree/staris-mj/logs/instinct_rl/g1_stairs_ppo/2026-11-13_14-25-28_stairs_ppo_trnet_v3)、[v8](/home/aimech/Project/unitree/staris-mj/logs/instinct_rl/g1_stairs_ppo/2026-11-13_20-09-53_stairs_ppo_trnet_v8)、[v9](/home/aimech/Project/unitree/staris-mj/logs/instinct_rl/g1_stairs_ppo/2026-11-14_13-46-10_stairs_ppo_trnet_v9)、[v10](/home/aimech/Project/unitree/staris-mj/logs/instinct_rl/g1_stairs_ppo/2026-11-14_13-58-25_stairs_ppo_trnet_v10)。

### 8.1 既有“TR-Net 无罪”结论不能成立

既有文档用去掉 TR-Net 后依然失败来排除 TR-Net。这个实验只能说明“移除 TR-Net 不足以解决全部问题”，不能排除它也有 bug。

而且当前 `_NOTRNET` 会切换到 `MoEPolicyCfg`，其默认动作噪声为 1.0；TR-Net 默认配置为 0.6，CNN 结构也不同。若直接用当前开关做实验，必须显式对齐这些设置，才能解释差异。

同样，“平均单步奖励为负，所以最优策略必然尽快摔倒”是过强结论。终止惩罚、折扣、状态依赖奖励和后续可达正回报都影响最优策略；奖励正负本身不构成证明。提高存活奖励可能避免短 episode，也可能加强停滞，应使用行为指标确认。

依据：[当前消融开关及噪声](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/stairs/config/g1/rl_cfg_ppo.py:61)、[基线噪声](/home/aimech/Project/unitree/staris-mj/src/instinct_mj/tasks/parkour/config/g1/rl_cfg.py:43)、[既有分析表述](/home/aimech/Project/unitree/staris-mj/docs/STAIRS_PPO.md:172)。

## 9. 本次排除或修正的旧疑点

| 疑点 | 当前判断 |
|---|---|
| `(17,33)` 一定与射线排列错位 | **未发现实际转置 bug。** 当前 mjlab 使用 `meshgrid(x,y,indexing="xy")`，得到 17 行 y、33 列 x，x 是展平快轴，与 `(17,33)` 相容；错的是部分注释的轴描述 |
| 地图负高度浪费一半输出容量 | 相对根的 `ground_z−root_z` 在平地本来应约为负站立高度，不应约为零；真正需检查的是有效标签范围与缺测处理 |
| AMP 一直从长文件片头开始 | 当前 grouped cfg 已继承 parkour 的随机起始和插值默认值，11 月 10 日审计中的这项问题已修正 |
| 换类型后速度范围永远不刷新 | 已新增 `refresh_command_ranges`；当前重点是配额计数与课程调用顺序 |
| 静止即可按速度指数升级 | 当前已增加行程门槛并排除站立命令，旧反例不能直接沿用；但新的 origin 顺序 bug 仍可造成假升级 |
| foot_edge_penalty 符号仍反了 | 当前返回正惩罚量，配置权重 −1，符号已修正；其几何代理仍有问题 |
| TR-Net 没有获得监督梯度 | 已执行真实网络监督步，参数发生变化；问题在标签和更新设计，不是完全没训练 |
| PPO 的失败由 32 步世界模型误差造成 | 当前 PPO 任务没有该路径，不能套用 SuperMimic 诊断 |

旧问题修复的事实应保留，避免反复按过时实现调整参数。

## 10. 建议的修复与验证顺序

### 第一阶段：修复确定的训练基础问题

优先处理 B01/B02 的 GT 过滤和缺测语义，B05/B06 的配额计数和课程顺序，B07 的镜像符号，B04 的辅助优化器/课程续训状态。同步处理 B09/B11 的累计高度奖励与长期防停滞豁免，并补齐 B10 的评估口径。

这些修复无需先决定是否使用 GRU、U-Net 或更大的网络。验收应使用固定输入和受控几何，不应依赖长训练后凭视频判断。

### 第二阶段：明确感知和 PPO 的参数所有权

选择一种更新设计并记录：哪些参数受 PPO、哪些受重建损失、何时更新、是否冻结采样快照。默认辅助学习率和更新频率也应进入保存的训练配置，避免 runner 内部常数不受实验配置管理。

先测辅助步造成的策略 KL 和 PPO 后重建误差，再决定联合训练或隔离训练。不要把“将所有模块 detach”作为通用修复，它可能使策略无法学习有效利用感知。

### 第三阶段：选择清楚的论文融合路线

| 路线 | 重点 | 必须验证 |
|---|---|---|
| 更接近 START 的显式地图路线 | 本体+视觉+时序重建；粗图 MSE、细化 L1；地图空间编码；逐步过渡到预测图 | 遮挡区域、阶沿误差、GT 地图上限与预测图之间的性能差距 |
| 更接近 SSR 的几何 latent 路线 | 跨模态时序编码；身体/脚部几何监督；显式状态估计；地形风格与对称增强 | latent 的几何有效性、镜像一致性、分地形通过率 |

可以继续保留简化网络作为基线，但要按实验证据判断，不应宣称多项删减与原论文等价。SSR 的未来落点模块是独立工作，应在真实未来接触标签可靠后接入，并按 G1 鞋底尺寸调整支持区域。

### 第四阶段：用受控对照回答“TR-Net 是否真正帮助通阶”

建议按顺序增加功能，保持地图、奖励、动作噪声、训练预算和评估种子一致：

1. 修复后的 PPO + 普通深度编码基线。
2. 同样的视觉 trunk，只加几何辅助监督，Actor 输入不变。
3. 使用预测高度图；另设相同结构的 GT 地图诊断上限。
4. 分别增加本体输入、时序记忆、细化损失和地图过渡机制。
5. 再独立比较未来落点指导、条件/多判别器、对称增强。

GT 地图上限与预测图都走不好，优先检查控制、奖励、课程或地图使用方式；GT 好而预测差，才更支持感知瓶颈。最终必须在推理仅有部署可用输入的条件下评估。

## 11. 最低验收标准

| 检查 | 应达到的结果 |
|---|---|
| 平面 GT | 有效地形点在相同根高度下均为同一相对高度；身体姿态不制造地形凸起 |
| 竖直平移 | 场景与机器人一起平移后，有效相对标签和缺测语义不变 |
| 网格坐标 | 非对称测试台阶的前后、左右位置与 `(y,x)` 地图一致 |
| 标签范围 | 记录有效标签越界率、缺测率、自体命中率；不能靠平均 MSE 掩盖 |
| 参数更新 | 明确记录两个损失的参数集合和辅助更新造成的策略变化 |
| 配额 | 总人数守恒、零目标列不分配、稳定目标不会被重复 reset 破坏 |
| 课程 | 旧 episode 用旧 origin 评价；迁移后不凭旧成绩给新地形升级 |
| 镜像 | 关节位置/速度、运动学和限位通过镜像一致性检查 |
| 续训 | 辅助优化器与课程阶段按预期延续；固定 batch 中断对照可复现 |
| 支撑度 | 横向/前后悬空、部分支撑、不同阶高能被正确区分 |
| 中途停滞 | 爬升后停在阶上不能永久免除有前进命令时的停滞惩罚，也不能持续领取新增进展奖励 |
| 感知效果 | 分地形、分等级、分可见性报告误差及阶沿定位，不只报告训练 MSE |
| 运动效果 | 分别报告上/下阶成功率、有效交替落脚、支撑率、撞沿/滑移/冲击和零速站立 |

## 12. 检查范围与限制

本次完成了两篇 PDF 的关键方法页及公式图示检查、实际任务配置解析、两份第三方依赖源码核对、CPU 网络监督更新、实际 checkpoint 键检查、CPU MuJoCo 射线检查、配额/课程顺序/镜像/奖励反例，以及五个 run 的 TensorBoard 指标读取。

对初始快照的 258 个源码/文档/配置文件做哈希复核时，检测到 `g1_stairs_ppo_env_cfg.py`、`mdp/rewards_ppo.py`、`mdp/__init__.py` 三份源码及既有 `docs/STAIRS_PPO.md` 同期更新；本次未写入这些文件。报告已按最新奖励实现补充 B09～B11，并复核既有文档，其余关键 TR-Net 与课程源码在该次复核中保持一致。源码链接指向实时工作区，后续再修改时应以对应版本重新验证。

代码检查使用 `/home/aimech/Project/unitree/InstinctMJ/.venv/bin/python`，通过 `PYTHONPATH=/home/aimech/Project/unitree/staris-mj/src` 指向被审计项目；实际 `instinct_rl` 位于该解释器的 site-packages，mjlab 位于 `/home/aimech/Project/unitree/mjlab/src`。当前目标目录没有独立 `.venv`。若正式训练使用其他依赖版本，应对优化器、raycast、save/load 和 reset 顺序重新核对。

没有重新运行 GPU 端到端训练、没有做实体机器人试验，也没有把两篇论文在不同机器人和数据分布上的数值直接作为 G1 性能标准。本文给出了可确认的问题和可检验的改进顺序，**尚未测得各项修复能提高多少通阶成功率**。
