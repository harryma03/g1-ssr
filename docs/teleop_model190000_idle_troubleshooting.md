# model_190000：手柄不动时机器人乱动的排查与修改指南

适用模型：`logs/instinct_rl/g1_parkour_supermimic/2026-10-29_20-09-39_supermimic/model_190000.pt`。
适用任务：`Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0`。
代码核对日期：2026-10-30。本次只编写指南，没有自动修改播放程序或训练配置，没有实测你的手柄、GUI或机器人轨迹。

## 1. 应该先改哪里

**先把这个模型的播放深度模式与训练对齐，再确认输入是否真的为零，最后才判断是否需要重新训练站立。**

已经确认：

| 项目 | 190000模型所属训练 | 当前这条Teleop Play命令 | 判断 |
|---|---|---|---|
| 相机 `rejected_hit_behavior` | `continue` | `miss` | 明确不一致，首先做对照 |
| 零手柄输入 | 训练含零速度命令 | Teleop应发布 `(0,0,0)` | 需记录现场输入，不能仅凭“不碰手柄”确认 |
| 默认站立概率 | 保存配置是0.05 | Teleop是0，由手柄决定速度 | Play设为0不等于“禁止站立” |
| 重置根速度 | 六个分量各±0.2 | Play仍保留 | 开始时不是严格静止状态 |
| `--no-obs-noise True` | — | 只关闭观察组的corruption | 不是关闭一切随机性/延迟/相机处理 |

相机差异是确定的配置问题；它是否解释全部乱动，需要同模型、同起始条件对照，不能仅凭代码认定唯一根因。

**零速度命令不等于零关节动作。** 策略要产生关节动作才能保持平衡；原地小幅调整可以正常。持续踏步、明显漂移、身体摆幅扩大或最终摔倒，才是需要量化的失败。

## 2. 第一项修改：为新模型使用 continue 深度模式

文件：[g1_parkour_teleop_play_cfg.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_teleop_play_cfg.py)。

当前工厂的参数默认是 `legacy_depth=True`，内部执行：

```python
camera_cfg.rejected_hit_behavior = "miss" if legacy_depth else "continue"
```

这是为10月27日旧训练模型兼容而保留的：近距离/自身遮挡等被拒绝的命中，在旧模式下直接报告miss；`continue` 会继续找后续命中。即使网络输入仍是相同大小，图像分布也会不同。10月29日本run保存的配置明确使用 `continue`。

### 方案A：只改一行，先验证这一个模型

文件：[config/g1/__init__.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/__init__.py)。在 `_parkour_teleop_play_env_cfg()` 中把：

```python
return instinct_g1_parkour_teleop_play_cfg()
```

改为：

```python
return instinct_g1_parkour_teleop_play_cfg(legacy_depth=False)
```

重启Play后，原命令可以继续使用。**这是同一Teleop任务入口的全局修改**；随后用10月27日旧模型时，应切回旧模式或使用独立任务入口。不要去修改相机库的全局默认值。

### 方案B：长期使用更方便，增加明确的CLI参数

文件：[scripts/instinct_rl/play.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/scripts/instinct_rl/play.py)。此文件已导入 `Literal`。

第一处：在 `PlayConfig` 类中增加字段：

```python
depth_hit_mode: Literal["continue", "miss"] | None = None
```

第二处：在 `env_cfg = load_env_cfg(task_id, play=True)` **之后、构建env之前**增加：

```python
if cfg.depth_hit_mode is not None:
    camera_cfg = next(
        (s for s in env_cfg.scene.sensors if s.name == "camera"), None
    )
    if camera_cfg is None or not hasattr(camera_cfg, "rejected_hit_behavior"):
        raise ValueError("This task has no configurable grouped depth camera")
    camera_cfg.rejected_hit_behavior = cfg.depth_hit_mode
    print(f"[INFO] depth rejected-hit mode: {cfg.depth_hit_mode}")
```

这样不传参数时保留原行为，新模型显式传 `continue`，旧模型可传 `miss`。这两个方案二选一即可。

**下面的 `--depth-hit-mode` 是按方案B修改后才有的参数，目前原程序没有这个选项。** 同时为190000模型独立指定ONNX目录，避免不同checkpoint共用 `exported`：

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file logs/instinct_rl/g1_parkour_supermimic/2026-10-29_20-09-39_supermimic/model_190000.pt \
  --num-envs 1 --export-onnx True --use-onnx True \
  --onnx-output-dir logs/instinct_rl/g1_parkour_supermimic/2026-10-29_20-09-39_supermimic/exported_190000 \
  --onnx-model-dir logs/instinct_rl/g1_parkour_supermimic/2026-10-29_20-09-39_supermimic/exported_190000 \
  --gamepad True --viewer native --gamepad-max-lin-x 0.8 \
  --no-obs-noise True --depth-hit-mode continue
```

两个ONNX目录参数都要设置：当前程序的输出目录和加载目录分别解析，只指定 `--onnx-output-dir` 不会自动让加载器使用它。

你原命令同时指定export和use，会先导出再加载默认目录；单进程正常执行时，不能直接认定它用了旧模型。但同run多个checkpoint会覆盖同一个 `exported`，并行Play或后续只use时容易混淆。独立目录要完整保留encoder、actor及可能存在的 `actor.onnx.data` 文件。

改变深度模式主要改变网络接收到的图像，**不要求重新训练或重新导出才能生效**；这里重新导出是为了明确190000模型的ONNX身份。

## 3. 第二项检查：手柄静止时，命令是否真的为零

调用链是：

```text
Linux joystick事件 → XboxController.command_vector()
→ TeleopVelocityCommand.set_teleop_command()
→ _update_command()限加速度 → vel_command_b
→ velocity_commands观察历史 → actor → 关节目标
```

相关文件：[xbox_controller.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/utils/xbox_controller.py)、[teleop_velocity_command.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mdp/commands/teleop_velocity_command.py)。

当前已经有两层死区：手柄归一化死区0.08；Teleop速度/角速度死区0.05。死区之外的非零前进命令又会被提升到 `min_lin_x=0.45 m/s`。因此真正越过死区的漂移可能变成明显行走；低于死区的小抖动不会触发这种行为，不能笼统说所有摇杆噪声都会让机器人走。

先运行已有探测工具，松开摇杆观察 `vx/vy/yaw` 和原始轴值：

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/python -m instinct_mj.utils.xbox_controller
```

当前这个探测入口直接使用默认配置，不接受任意CLI配置参数。它显示的是手柄层输出，还没有经过Teleop限幅和第二层死区。

若确实存在越界漂移，再修改 `XboxControllerCfg.deadzone`，例如0.08→0.12，依据实测选择。也可在 `play.py` 的 `XboxControllerCfg(...)` 构造处显式传 `deadzone=0.12`。不要先把 `min_lin_x` 改成0来掩盖漂移：190000模型主要训练的是0.45起步的前进命令，换成极低速度会增加另一种分布变化。当前新训练源码的0.30起步只对后续训练出的模型有意义。

### 确认策略实际看到的命令

可临时将 `play.py` 中 `_ViewerEnvAdapter.step()` 替换成下面的诊断实现，每25个控制步打印一次。其他方法不动，验证后恢复原 `return self._vec_env.step(actions)`。输出中的 `published` 才是当前命令，不要只看摇杆原始值：

```python
def step(self, actions):
    self._idle_diag_steps = getattr(self, "_idle_diag_steps", 0) + 1
    if self._idle_diag_steps % 25 == 0:
        env = self._vec_env.unwrapped
        term = env.command_manager.get_term("base_velocity")
        robot = env.scene["robot"]
        print(
            "[idle] requested=", term.teleop_command_b[0].detach().cpu().tolist(),
            "published=", term.command[0].detach().cpu().tolist(),
            "base_v=", robot.data.root_link_lin_vel_b[0].detach().cpu().tolist(),
            "action_rms=", actions[0].square().mean().sqrt().item(),
        )
    return self._vec_env.step(actions)
```

这是步进前的诊断；命令更新与观察历史可能有一个控制步的先后差异。不要每帧打印，CPU/GPU同步和终端输出会干扰运行速度。

| 观察结果 | 下一步 |
|---|---|
| `requested` 持续非零 | 查摇杆中位值、轴映射、设备节点和死区 |
| `requested=0`，刚松杆时 `published` 短暂非零 | 先检查减速过程，不立即认定命令bug |
| 启动后 `requested=published=0`，仍持续走/摔 | 优先检查深度模式、初态、模型站立能力 |
| 两者零，只有小幅关节动作且无漂移 | 可能是正常平衡动作，用速度和漂移判断 |

当前线速度变化限制3m/s²，0.8m/s降到0理论约0.27秒；本体观察还有8步历史。刚松杆后短暂继续调整不同于“从启动就零输入仍乱动”。A键也是请求零速度，经过同一条链路，不是立即锁住机器人姿态。

本次对命令类做了CPU级检查：N=1、N=2，零输入连续更新50步，输出均保持严格为零。这只排除了该命令路径在理想输入下自行产生速度，**未验证真实手柄、深度渲染或策略平衡能力**。

## 4. 第三项对照：不接手柄、PyTorch与ONNX

完成深度模式修改后，先让Teleop所有环境保持无操作者状态。沿用同一checkpoint，分别运行：

| 测试 | 参数设置 | 能区分什么 |
|---|---|---|
| A | `--gamepad False --use-onnx False --export-onnx False` | 零命令下的PyTorch基线 |
| B | `--gamepad False --use-onnx True`，明确190000导出目录 | 去掉手柄后的ONNX基线 |
| C | `--gamepad True --use-onnx True`，不动摇杆 | 与B比较手柄输入影响 |

三个测试都使用同一深度模式、初始条件、地形和噪声设置。若A、B都乱动，不能把问题只归因于ONNX。若只有B失败，再用**完全相同的一份观察张量**比较PyTorch/ONNX的encoder输出和动作输出；仅看两次随机重置后的GUI表现不足以判断导出错误。

不要用 `--agent zero` 代替零速度策略测试：它输出零动作，相当于追踪默认关节目标，与训练策略在零速度命令下的平衡动作不同。也不要因为输入零就把策略输出全部清零、冻结上一帧动作，这不能验证或修复站立策略。

若比较 `num-envs=1/2`，还要保证比较的是同地形、同姿态、同历史和同输入。并行环境数变化会改变采样与执行路径；“2个环境看起来稳”不能单独证明单环境bug。

## 5. 播放初态并不静止，no-obs-noise也不是完全确定性

当前 `play=True` 只取消了关节角度重置扰动和摩擦随机化等部分设置；`reset_base` 仍给根的线速度和角速度各分量采样±0.2，位置x/y和yaw也有随机偏移。机器人不动手柄但刚开始有速度，可能是reset引入的。

为做一次控制变量测试，可在 `instinct_g1_parkour_teleop_play_cfg()` 取得 `cfg` 后、返回前临时添加：

```python
reset = cfg.events["reset_base"]
reset.params["pose_range"] = {
    "x": (0.0, 0.0), "y": (0.0, 0.0), "yaw": (0.0, 0.0),
}
reset.params["velocity_range"] = {
    key: (0.0, 0.0)
    for key in ("x", "y", "z", "roll", "pitch", "yaw")
}
cfg.seed = 42
cfg.scene.terrain.max_init_terrain_level = 0
```

这会去掉上述reset扰动，但不等于无接触沉降、平整地面或任意环境编号都处在相同位置。先测低难度稳定落脚位置；在台阶上脚高度不同，不应该要求完全复现平地站姿。

若要进一步单独检查视觉延迟，可临时将：

```python
cfg.observations["policy"].terms["depth_image"].params["delayed_frame_ranges"] = (0, 0)
```

这只是对照实验。训练使用(0,1)延迟，默认执行器也有延迟；应分别测试，不能把所有随机项同时关闭后就声称找到根因。`--no-obs-noise`只改变观察组 `enable_corruption`，没有关闭这些延迟，也没有删除传感器层的裁剪、模糊、归一化。**保留训练使用的图像预处理和历史格式，不要把整个 `noise_pipeline` 清空。**

## 6. 为什么改了训练系数，播放旧模型仍然乱动

这次检查发现你的当前源码已经改成：

| 参数 | 190000所属run保存配置 | 当前源码 |
|---|---:|---:|
| `rel_standing_envs` | 0.05 | 0.07 |
| `stand_still.weight` | -0.3 | -0.5 |
| `track_lin_vel_xy_exp.weight` | 2.0 | 3.0 |
| `style_reward_coef` | 0.25 | 0.15 |
| `wm_failure_frac` | 0.25 | 0.35 |
| 多数前进速度范围下限 | 0.45 | 0.30 |

这些是你的现有改动，本次没有覆盖它们。**它们不会自动改变 `model_190000.pt` 的权重。** Play计算奖励也不会进行梯度更新；重新export只是转换已有权重。要让新的站立训练设置生效，需要继续训练到新checkpoint，再加载新checkpoint并导出它。

训练中的 `rel_standing_envs=0.05/0.07` 是命令采样概率，表示抽到零命令的机会；并不保证学出的动作稳定。Teleop的 `rel_standing_envs=0.0` 则保留手柄所有权，松杆时仍应输出零命令，**不要把Teleop设成1来“强制站立”**。此前修正的父类“随机速度覆盖站立”对训练有意义，但Teleop覆盖了 `_update_command()`，不能直接把这次Play失稳归因于同一个顺序bug。

## 7. 若零命令、正确深度下仍不稳，再改站立训练

### 7.1 当前站立项约束姿态，不直接约束关节速度

环境端：[tasks/parkour/mdp/rewards.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/mdp/rewards.py)。现有表达式为：

```text
stand_still = (sum(abs(q - q_default)) - offset)
              * (planar_command_norm < 0.15)
              * (abs(yaw_command) < 0.15)
```

offset=4，负权重意味着离默认姿态较近时可能得到正奖励。它不是符号写反，但机器人可能在默认姿态附近来回摆动；台阶上过强的姿态约束还可能妨碍屈腿平衡。已有零速度跟踪约束根运动，并没有完全替代关节运动约束。

建议先保留你目前的0.07抽样概率、-0.5姿态权重作为实验基线，增加一个**仅零命令生效的关节速度惩罚**，而不是立刻把站立概率改到很大或将姿态惩罚放大十倍。

### 7.2 可直接参考的双端奖励实现

以下是待实现、待测试的示例，本次没有写入训练源码。

**环境端**：在 `tasks/parkour/mdp/rewards.py` 添加；该文件已导入下面需要的类型和torch：

```python
def stand_joint_vel_l2(
    env: ManagerBasedRlEnv,
    command_name: str,
    threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    robot = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    idle = (torch.linalg.vector_norm(cmd[:, :2], dim=-1) < threshold) & (
        cmd[:, 2].abs() < threshold
    )
    return robot.data.joint_vel.square().mean(dim=-1) * idle.float()
```

在 [g1_parkour_target_amp_cfg.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/tasks/parkour/config/g1/g1_parkour_target_amp_cfg.py) 的 `cfg.rewards["rewards"]` 中注册同名项：

```python
"stand_joint_vel_l2": RewardTermCfg(
    func=parkour_mdp.stand_joint_vel_l2,
    weight=-0.03,
    params={"command_name": "base_velocity", "threshold": 0.05},
),
```

这是字典条目，应插入现有奖励字典内。`-0.03` 是采用**所有关节平方速度的mean**时的试验起点，不是确定最优值；不要换成sum后仍按同样强度理解。

**SuperMimic端**：在 [rl/supermimic/parkour/mdp.py](/home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/rl/supermimic/parkour/mdp.py) 的 `ParkourMDP.reward()` 中，已有 `vc`、`qd`、`P`、`w_`，在最终乘权重和dt前加入：

```python
if "stand_joint_vel_l2" in w_:
    idle_threshold = P["stand_joint_vel_l2"]["threshold"]
    idle = (torch.linalg.vector_norm(vc[..., :2], dim=-1) < idle_threshold) & (
        vc[..., 2].abs() < idle_threshold
    )
    t["stand_joint_vel_l2"] = qd.square().mean(dim=-1) * idle.float()
```

这里的 `qd` 是S1关节速度，`vc`沿用原奖励的S0命令时序。最后已有的 `weight*dt` 处理会统一缩放，**不要再手动乘一次dt**。

只改环境端不足以训练这里的actor：SuperMimic通过想象解析奖励反传。新增项没在解析端实现还可能触发KeyError。增加此项后，应扩展 [check_parkour_heads.py](/home/aimech/Project/unitree/InstinctMJ/tests/supermimic/check_parkour_heads.py) 的逐项对照，验证零命令开启、有前进或转向命令时关闭、两端数值/梯度正常，再开始训练。

下一步如果仍然漂移，可增加站立期间脚滑/根速度惩罚；若目标是“在原位置站住”，需要保存进入站立时的位置和朝向锚点，并同步到解析状态。不要直接拉回世界坐标原点或上一个导航目标。

### 7.3 AMP与站立采样应怎么配合

190000模型的AMP系数0.25按每步加入，而任务奖励乘dt。之前日志中style每步约0.17，存活项约0.06，数值量级并不小。你目前改成0.15是可比较的候选，但不能据此认定站立会改善；如果后续实验仍显示风格约束与站立冲突，再单独对比0.10。

参考动作是否覆盖自然站立、启停和扰动恢复也很重要。当前清单选一个NPZ，不代表一定缺站立，也不代表新增Datas文件已被读取。查看motion清单、分段动作和采样频率，再补数据。条件判别器或站立专门的参考采样属于更大改造，先不与奖励修改一起做。

若希望增加站立样本：先对照0.07与0.10；如果仍要求默认5%，保留0.05并在batch抽样中提高站立状态比例，需明确那是训练采样权重变化。不能通过增加采样概率保证固定时间比例，更不能用站立比例提高掩盖走台阶性能下降。

## 8. 续训与验收

先用前面方法确认190000在正确深度下的基线，再单独加入一项站立奖励。保留当前已有修改做对照，避免把所有改善归到新项。

实现并通过奖励对照检查后，可进行一次短续训：

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/python -m instinct_mj.scripts.supermimic.train_parkour \
  --task Instinct-Parkour-Target-Amp-SuperMimic-G1-v0 \
  --num-envs 1024 --device cuda:0 \
  --agent.load-run /home/aimech/Project/unitree/InstinctMJ/logs/instinct_rl/g1_parkour_supermimic/2026-10-29_20-09-39_supermimic \
  --agent.load-checkpoint model_190000.pt \
  --agent.max-iterations 200000 \
  --agent.style-reward-coef 0.15 \
  --agent.run-name idle_probe
```

需要同目录的 `supermimic_state_190000.pt`。200000是总迭代数，即追加10000次，不是追加200000次。读取的是启动时的当前配置；本例会同时继承你已有的7%站立、3.0跟踪权重、0.35失败样本比例等改动，所以对照组也要保持这些值。未写入的新奖励不会因运行这条命令自动出现。

训练后加载**新run中的新checkpoint**，独立导出ONNX，再用相同初态和深度模式比较：

- 启动零命令至少20秒：是否摔倒、平面漂移、根速度、关节速度、双脚滑移。
- 行走后松杆：用进入零命令后1秒/3秒的状态评价，而非只看松杆瞬间。
- 粗糙地和上下脚不同高度的台阶站立；分别测试是否仍能重新起步。
- 运动命令下的上下台阶通过率，防止策略靠“总不愿走”改善静止指标。

先完成“深度对齐 → 不接手柄仍零命令 → 同输入ONNX对照 → 固定初态 → 单项站立奖励续训”这条排查链，再决定是否需要换网络架构。当前证据不足以将问题归因于MoE专家数，也不支持通过增加并行环境数来掩盖单机器人失稳。

本指南依据当前代码、run保存配置及CPU命令检查编写；没有将推测写成已经验证的物理效果。完整训练历史参考：[10月29日训练诊断](/home/aimech/Project/unitree/InstinctMJ/docs/training_analysis_2026-10-29/README.md)。
