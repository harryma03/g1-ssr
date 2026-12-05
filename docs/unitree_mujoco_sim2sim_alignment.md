# SuperMimic：unitree_mujoco 与 InstinctMJ 的 sim2sim 对齐

日期：2026-10-28。对象为 `2026-10-27_02-05-58_supermimic/model_100000.pt` 对应的 ONNX，以及 `Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0`。

## 结论与范围

已经修改 `hiking-in-the-wild-sim2sim` 的 Python 仿真端、C++ 控制器和部署配置，并重新编译 `g1_ctrl`。主要问题确实包含代码 bug，同时也包含机器人模型、执行器和传感器语义不一致。仅修改奖励系数不能修复这些部署问题。

同一 ONNX 的零输入站立、前进后松杆停止已通过真实 Python 仿真进程与 C++ 控制器的 DDS 联调。原场景的 20 cm 台阶测试进入了前两级区域，但随后退回地面，未完成整段台阶；不能把这次修复解释为“上下台阶任务已经完全解决”。

本次没有改动网络权重，也没有重新训练。控制器的 `config/policy/parkour_supermimic/exported` 已经是指向训练日志 `exported` 目录的符号链接，两端使用同一组文件：

| 文件 | SHA256 |
| --- | --- |
| `actor.onnx` | `00328cdb1ff5b2adbad6c6cc21a93f4e9f7f1be2eaee555391d022e255dcdd7f` |
| `0-depth_encoder.onnx` | `a352b0fa4e3dc8e2331f72bf82dcd19336b967181d65a779572f738f42042732` |

## 已定位的问题与修复

### 1. 深度历史读取没有考虑环形缓冲区写指针

`CircularBuffer::buffer_index()` 原来直接读取物理数组索引，没有加 `_head`。缓冲区循环写入之后，返回的图像不再按时间排序。它还先创建 N 个元素，再 `push_back` N 次，导致结果多出 N 个默认元素。

现在按 `(_head + logical_index) % length` 取值，只返回请求的元素。37 帧缓存中选择 `[-36,-31,-26,-21,-16,-11,-6,-1]`，对应从旧到新、距当前 `[35,30,25,20,15,10,5,0]` 个控制周期，历史跨度 0.7 s。重入策略时清空历史；相同时间戳的 DDS 帧不再重复入队，丢帧时用上一帧补足缺失的时间槽。

### 2. 相同“G1”名称下使用了不同物理模型

| 项目 | 修复前 sim2sim | 当前对齐方式 |
| --- | --- | --- |
| 机器人根节点 | pelvis | 使用训练的 torso-root MJCF |
| torso 质量 | 9.598 kg | 6.78 kg，与训练一致 |
| 足底碰撞 | 每脚四个小球 | 训练鞋模型的胶囊组合 |
| 关节阻尼 | 0.05 | 0.5 |
| 关节摩擦损失 | 0.2 | 0.1 |
| armature | 统一 0.01 | 逐关节采用训练配置 |
| 物理步长 | 0.002 s | 0.005 s，控制周期 0.02 s |
| 支撑弹簧 | 默认开启，会改变脚底载荷 | 默认关闭 |

`instinct_parity.py` 从 InstinctMJ 读取 `g1_29dof_torsoBase_popsicle_with_shoe.xml`，并把原 sim2sim 场景中的地面和台阶合并进来。`instinct_profile.json` 保存从实际训练实体编译模型提取的默认关节位置、kp/kd、armature、阻尼、摩擦损失和力矩限制。

因此，当前 `INSTINCT_PARITY=True` 时，修改旧的 `g1_29dof_with_camera.xml` 不会改变策略所用的机器人本体。模型本体来自 InstinctMJ，地形仍来自 `config.ROBOT_SCENE`。两者的职责需要区分。

### 3. DDS 回调中计算 PD，与训练的隐式 PD 不等价

旧实现仅在收到 DDS 命令时，用当时的 q/dq 计算一次力矩。后续物理步沿用旧力矩，且 MuJoCo 积分器无法识别其中的速度反馈项。单纯把积分器设为 `implicitfast` 不能使这个外部反馈变成隐式阻尼。

现在 DDS 回调只保存目标；物理线程每步更新 MuJoCo 原生 affine actuator：

```text
ctrl = tau_ff + kp * q_des + kd * dq_des
bias = -kp * q - kd * dq
```

并使用训练的总关节力矩限制。这与训练侧 position/velocity 两个原生执行器的合力一致，也允许积分器处理速度反馈。

DDS 仍保持原 G1 电机顺序和腰关节符号约定。torso-root MJCF 与 DDS 之间的三个腰关节符号在仿真边界转换，控制器原有的 policy-order 映射继续生效。

### 4. 深度相机不仅要对齐外参，还要对齐射线规则

旧仿真把整个机器人排除出射线查询；当前训练相机只排除相机父 body，其他可见机器人网格仍可能被命中。

进一步检查发现，CPU MuJoCo 会命中相机所在头部网格的内表面，而 Warp 射线查询启用了网格背面剔除。如果直接恢复机器人可见性，却没有补上背面剔除，近距离命中会把整幅图变成最大深度。这也是“参数看起来一样，图像却不同”的具体原因。

现在 `depth_raycast.cpp` 为 CPU 查询补上背面跳过规则；`depth_camera.py` 对齐以下设置：

- torso 相机的相同外参、64×36 像素中心射线、89.51°/58.29° 视场角。
- 只查询 geom group 0/1/2，排除相机父 body。
- 与现有 checkpoint 的 `legacy_depth=True` 一致：距离 ≤0.1 m 的命中按 miss 处理。
- 最大射线距离 2.5 m，径向距离转相机平面深度。
- 上裁 18 行、左右各裁 16 列，得到 18×32；3×3、σ=1 高斯模糊，再归一化到 0–1。

这里保留 legacy-depth 是为了兼容这个已有 checkpoint。未来使用修正后的 continued-ray 相机训练新模型时，必须同步修改部署端约定，不能混用。

### 5. 控制与传感器时序、线程共享数据

相机、lowstate 和 torso IMU 现在从物理线程采集并使用仿真时间戳；深度预览线程只显示图像。C++ 策略按 lowstate 的仿真时间推进 20 ms 周期，减少仿真跑不满实时速度时的历史时间尺度错误。

同时修复了相机/IMU 读取、策略动作与 FSM 读取之间的并发访问；策略进入时先设置默认关节目标，避免尚未算出第一个动作时短暂输出全零关节角。手柄命令的死区、前进速度下限、最大速度和加速度限制也与当前 Teleop Play 对齐，并去掉重复的摇杆低通滤波。

`HOLD_UNTIL_POLICY=True` 只在 Passive/FixStand 启动阶段固定初始姿态。收到策略 kp 后释放，后续站立和行走测试均没有弹簧或固定支撑。它不是策略控制成功的替代物。

## 验证结果

运行环境：conda `instinct` 使用 CPU MuJoCo 3.8.0；InstinctMJ `.venv` 使用 MuJoCo 3.16.0 / Warp 1.18.0。联调使用独立 DDS domain 66 和 `lo`，没有连接实体机器人。

| 检查 | 结果 |
| --- | --- |
| `g1_ctrl` 编译 | 通过 |
| 环形历史 100 次写入、回绕、reset | 通过，8 个时间索引均正确 |
| 固定初始姿态的 CPU 与实际 Warp 深度图 | 最大绝对误差 `2.2649765e-6`（归一化深度） |
| DDS 顺序/符号/力矩饱和 | 最大力矩误差 `1.42108547e-14` |
| 原生 PD 与训练双执行器，200 步随机目标 | qpos 最大误差 `2.22044605e-16`，力矩最大误差 `2.66453526e-14` |
| 同一观测，Python 与 C++ ONNX | 动作最大误差 `1.19209e-6` |
| 换成部署相机初始图后的动作，与保存的训练初始动作 | 最大误差 `1.5150756e-5` |
| 零输入站立 | 解除固定后约 27.94 s 仿真时间，无倾倒；最后 5 s 最大速度约 `6.01e-5 m/s` |
| 前进后松杆 | 约 28.48 s 策略运行，最终 x≈1.677 m；最后 5 s 最大速度约 `1.98e-4 m/s` |
| 最终线程锁修改后的前进—停止回归 | 约 16.18 s 策略运行，无阻塞或倾倒退出，最终 x≈1.375 m、速度约 `2.61e-4 m/s` |
| 原场景 20 cm 台阶 | 最远 x≈2.869 m，躯干最高 z≈1.366 m；随后回到地面并站稳，未完成整段台阶 |

PD 等价测试在同一 CPU MuJoCo 版本、相同求解器设置且隔离接触的条件下进行，用于验证执行器实现。固定姿态深度对照也只证明该场景状态下的数值匹配。这两项都不等于“任意地形上的全闭环轨迹完全一致”。联调是无界面运行，未以人工游戏手柄和 native viewer 完成整段台阶验收。

原始联调数据位于 `/tmp/sim2sim_stand.csv`、`/tmp/sim2sim_walk_stop.csv`、`/tmp/sim2sim_stairs.csv` 及同名前缀的 `_sim.log`、`_ctrl.log`。这些是本次临时运行文件；重要汇总保存在本文件及相邻 `unitree_mujoco_sim2sim_validation.json` 中。

## 继续使用原来的运行方式

仿真终端：

```bash
conda activate instinct
cd /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_mujoco/simulate_python
python unitree_mujoco.py
```

控制器终端：

```bash
cd /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/build
./g1_ctrl
```

先按 `LT + ↑` 进入 FixStand，再按 `RB + X` 进入策略。前进最大命令为 0.8 m/s；松开摇杆后按与 Teleop 相同的速率限制回到零命令。默认 domain 仍为 6，接口仍为 `lo`。

首次启动会用系统 `g++` 编译一个很小的射线辅助库，缓存到 `simulate_python/.native/`。无需安装新的 Python 包。`INSTINCTMJ_ROOT` 环境变量可覆盖训练仓库路径。

## 可重复的回归命令

```bash
# 相机、DDS 关节边界与力矩限制；使用用户的部署 Python 环境
cd /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_mujoco/simulate_python
/home/aimech/miniconda3/envs/instinct/bin/python test/test_instinct_alignment.py

# 与当前训练实体的质量、惯量、碰撞和双执行器进行比较
cd /home/aimech/Project/unitree/InstinctMJ
MPLCONFIGDIR=/tmp/instinctmj-audit-mpl .venv/bin/python \
  /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_mujoco/simulate_python/test/test_instinct_alignment.py --training

# C++ 历史索引检查
cd /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy
g++ -std=c++17 -O2 -Iinclude tests/test_depth_ring.cpp -o /tmp/test_depth_ring
/tmp/test_depth_ring
```

无界面仿真支持 `SIM_HEADLESS=1`、`SIM_MAX_SECONDS=45`（墙钟秒）、`SIM_TRACE=/tmp/trace.csv`。需要隔离其他仿真时，在仿真和控制器两端都设置相同的 `SIM_DOMAIN_ID=66`。虚拟手柄示例：

```bash
VIRTUAL_JOYSTICK='LT,up@5,2;RB,X@10,1;LY@14,0.6;LY@18,0'
```

它表示启动后第 5 s 按站立组合键、第 10 s 进入策略、第 14 s 前推摇杆、第 18 s 松杆。这个时间轴按墙钟运行；轨迹分析使用 CSV 中的仿真时间。

旧 `test/test_stability.py` 仍用于旧 XML + 外部显式 PD + 弹簧的诊断，不能用它判断新的 parity 路径。

## 仍需区分的差异和后续验收

1. 当前部署采用原 sim2sim 台阶布局，Instinct Play 使用程序生成地形；它们不是同一个闭环测试场景。台阶表现不能仅凭两个画面比较就归因于模型或代码。
2. 训练端仍可能有执行器 0–2 物理步延迟、深度历史延迟和初始姿态/速度随机化；`--no-obs-noise True` 不等于关闭所有随机项。当前部署没有逐项复现这些随机过程。
3. DDS 仍是异步通信，不是严格的逐步握手；时间戳对齐不能消除全部传输、采样相位差。CPU MuJoCo 与 Warp 的接触计算也不保证逐位一致。
4. 台阶测试显示策略在障碍处仍有侧向偏移和后退。要继续判断剩余 sim2sim 差距，需要相同台阶几何、固定初始状态、相同速度时间轴的闭环 A/B，再比较深度、观测、动作和足部接触。当前证据不足以把剩余失败全部归因于 checkpoint。
5. AMP 判别器属于训练阶段；当前部署使用深度编码器和 actor，不需要部署 AMP 判别器。若要通过 AMP 或奖励改善上下台阶，应在上述部署约定固定后重新训练和评估，而不是期待运行时加一个 AMP 模块就能修复当前模型。

本次保留两仓库原有修改，没有自动提交或推送。
