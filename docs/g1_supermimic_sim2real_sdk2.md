# G1 EDU 29DoF：基于 Unitree SDK2 的 SuperMimic Sim2Real 部署研究

**日期：2026-10-29。硬件条件：G1 EDU 29 自由度、机体自带 D435i 深度相机、外部电脑通过网线连接机器人。**

本文针对当前 `InstinctMJ → ONNX → g1_ctrl` 工程，不是通用 SDK 入门。目标是把已经对齐的 sim2sim 数据链迁移到实机，并说明哪些部分可以复用、哪些部分需要重新实现和验收。

本次进行了本地源码审查、ONNX 签名检查和官方资料核对，**没有连接实机、切换机器人模式或发送电机命令**。文中的新程序名、配置字段和接口设计均标明为建议实现；当前 `g1_ctrl` 仍是仿真用途，不能仅改一个网卡参数就视为完成实机部署。

## 1. 结论：推荐的数据链

保留外部电脑上的 C++ 策略控制器，使用 Unitree SDK2 收发关节状态与目标。D435i 若仍通过 USB 连接机载电脑，则在机载侧增加深度采集/预处理桥，经有线网络向外部电脑发送模型需要的深度图。

```mermaid
flowchart LR
    subgraph ROBOT[机器人侧]
        CAM[D435i 深度流] --> BRIDGE[机载深度桥：标定、重投影、预处理]
        BODY[G1 关节状态与 torso IMU]
        MOTOR[机器人电机控制器]
    end
    subgraph PC[外部电脑]
        CACHE[状态与时间戳缓存]
        HIST[50 Hz 观测组装与历史采样]
        ENC[深度 ONNX：128 维]
        ACT[Actor ONNX：29 维]
        TARGET[关节映射与目标检查]
        WRITER[独立命令发送与故障处理]
    end
    BRIDGE -->|自定义深度 DDS| CACHE
    BODY -->|rt/lowstate 与 rt/secondary_imu| CACHE
    CACHE --> HIST
    HIST --> ENC
    HIST --> ACT
    ENC --> ACT
    ACT --> TARGET --> WRITER
    WRITER -->|rt/lowcmd| MOTOR
```

Unitree SDK2 解决通信和机器人接口；它不会自动完成 ONNX 推理、训练观测拼接、相机标定或深度历史采样。SDK 的高层 `LocoClient` 用于调用厂商运动控制能力，当前 29 维关节策略应走低层 `rt/lowcmd` 路径。官方 G1 低层示例使用 `unitree_hg` 消息、PR/AB 模式和控制权切换，可作为接口依据。[官方 SDK2](https://github.com/unitreerobotics/unitree_sdk2)、[官方 G1 低层示例](https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/g1/low_level/g1_ankle_swing_example.cpp)

**这条链路不包含 `unitree_mujoco.py`。** 仿真端的模型加载、原生 PD、射线查询和启动固定，只用于 sim2sim；实机反馈由机器人产生，PD 目标由电机接口接收。

## 2. 本次研究对应的代码和版本

| 对象 | 本地依据 |
| --- | --- |
| Unitree C++ SDK | `/home/aimech/Project/unitree/unitree_sdk2`，HEAD `21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b` |
| Unitree Python SDK | `/home/aimech/Project/unitree/unitree_sdk2_python`，HEAD `e4cd91f051aaa77a70600e3d2bf7f50889db1980` |
| 实际安装的 C++ 包装层 | `/usr/local/include/unitree/dds_wrapper`；需要单独审查，不能只看 SDK 示例 |
| 当前控制器 | [main.cpp][main]、[State_RLBase.cpp][rlcpp]、[部署配置][deploy] |
| 已有 sim2sim 结论 | [sim2sim 对齐报告][simreport] |
| 训练与 AMP 背景 | [SuperMimic/AMP 任务解析][trainreport] |

当前策略为 `2026-10-27_02-05-58_supermimic/model_100000.pt` 对应的导出文件。控制器 `parkour_supermimic/exported` 当前是训练目录的符号链接。实机部署包应复制并固定所选版本，不能依赖另一台电脑上的绝对路径符号链接。

本次重新读取了 ONNX 的实际签名：

| 网络 | 输入 | 输出 |
| --- | --- | --- |
| `0-depth_encoder.onnx` | `input: float32[1,8,18,32]` | `output: float32[1,128]` |
| `actor.onnx` | `input: float32[1,896]` | `output: float32[1,29]` |

对应 SHA256：

```text
actor.onnx
00328cdb1ff5b2adbad6c6cc21a93f4e9f7f1be2eaee555391d022e255dcdd7f

0-depth_encoder.onnx
a352b0fa4e3dc8e2331f72bf82dcd19336b967181d65a779572f738f42042732
```

上次测试验证了仿真中的站立、前进与停止，但 20 cm 台阶仍未完整通过。因此本次研究的第一目标是实机观测和接口对齐，不能把当前 checkpoint 当成已经通过实机上下台阶验收的策略。

## 3. SDK 接口应当怎样使用

### 3.1 消息与用途

| 数据 | 接口 | 部署时的用途 |
| --- | --- | --- |
| 关节状态、主 IMU、遥控器 | `rt/lowstate` / `unitree_hg::msg::dds_::LowState_` | 读取 q、dq、状态码、温度、遥控器和型号信息 |
| torso IMU | `rt/secondary_imu` / `unitree_hg::msg::dds_::IMUState_` | 生成 torso 角速度和重力方向观测；先核实本机实际发布情况 |
| 低层目标 | `rt/lowcmd` / `unitree_hg::msg::dds_::LowCmd_` | 发布 q、dq、kp、kd、tau、模式和 CRC |
| 本项目深度输入 | `rt/camera/processed_depth_cloud` / `PointCloud2_` | 自定义桥发布；不是 SDK 自动提供的 D435i 原始深度服务 |
| 控制权管理 | `MotionSwitcherClient` | 在明确进入自定义低层控制流程时检查和释放厂商运动控制服务 |

G1 的低层消息不要替换为 Go2 的 `unitree_go` 版本。当前 HG 消息数组容量是 **35**，而此策略只控制 **29** 个关节；数组长度不代表当前机器人全部槽位都可以启用。[本地 LowCmd 定义][lowcmd-idl]、[本地 LowState 定义][lowstate-idl]

### 3.2 网络：外部电脑通过实体网卡收发

官方 G1 示例通过 `ChannelFactory::Instance()->Init(0, networkInterface)` 初始化通信。当前项目却实际调用 `Init(SIM_DOMAIN_ID 或 6, "lo")`，即使传入 `--network` 也没有用于这次初始化。[当前 main.cpp][main]

建议新增独立实机入口，明确配置：

```text
DDS domain：按实机接口确认，官方 G1 示例为 0
network_interface：外部电脑连接机器人网线的实际接口
transport：有线网络
read_only：默认开启
```

不要猜测网卡名和机器人 IP。先用下列只读命令核实网络与运行架构，再依据该台机器的网络配置检查双方互通：

```bash
ip -br link
ip -br addr
ip route
uname -m
```

能 `ping` 通不等于 DDS 话题一定可见；还需要核对 domain、接口选择、发现机制、消息类型与防火墙。机载深度桥也要选中能到达外部电脑的接口。ROS 2 的 `/camera/...` 图像消息不会自动变成当前项目的 `rt/camera/processed_depth_cloud`。

### 3.3 控制权、PR 模式和型号

官方 C++/Python G1 示例会检查当前运动模式、请求释放运动控制服务，并从 `LowState.mode_machine` 获取型号值。当前项目写死 `mode_machine=5`；29DoF 这个名称不足以证明所有硬件版本都应写 5。[官方 Python 示例](https://github.com/unitreerobotics/unitree_sdk2_python/blob/master/example/g1/low_level/g1_low_level_example.py)、[本地 C++ 示例][sdk-example]

实机入口应按以下顺序组织：

1. 只读接收并验证状态，确认 29 个策略关节实际可用，特别是腰部和腕部。
2. 记录有效反馈中的 `mode_machine`，检查它是否属于已验收硬件配置。
3. 在操作者明确选择接管后，调用 `CheckMode`，检查返回码，再按流程调用 `ReleaseMode`；设置有限等待时间。
4. 确认厂商运动控制已释放，并排除另一个自定义低层发布者。
5. 将 `mode_machine` 填为已确认的实机值；显式设置 `mode_pr=PR`，即本地示例中的 0。
6. 只启用经过核实的电机槽位；填完整目标，最后计算 CRC，再发布。

当前策略使用 pitch/roll 关节坐标。AB 模式描述并联机构的 A/B 电机坐标，不能把 PR 策略输出直接作为 AB 命令。也不能靠自动释放厂商服务来“关闭所有其他进程”：另一个自定义 `rt/lowcmd` 发布者不会因此必然退出。

当前 [go2::shutdown 包装函数][shutdown] 实际调用的是运动服务释放接口，并不是进程退出。`main.cpp` 在发现另一个 lowcmd 来源后调用它，但 `exit` 被注释；实机入口需要将“已有冲突发布者”和“申请释放厂商服务”分开处理。

## 4. 当前代码中必须先处理的实机迁移问题

以下结论来自当前源码，**本次只编写研究文档，尚未实施这些改动**。

| 项目 | 当前行为及影响 | 实机实现要求 |
| --- | --- | --- |
| 网卡和 domain | 固定 `lo`，默认 domain 6 | 独立实机配置，真正使用实体网卡 |
| 型号 | `mode_machine=5` | 从有效反馈获取并校验，禁止仅按自由度猜值 |
| 策略时钟 | `sync_sim_time=true`，`tick×0.001` | 实机用本机单调时钟调度；未确认固件单位前，tick 仅作顺序/诊断信息 |
| 深度历史 | 用帧间隔除 20 ms 后四舍五入补帧 | 改为按采集时间选择历史，支持 D435i 实际帧率 |
| 相机接入 | 等待自定义 PointCloud2 深度 | 实现机载 D435i 深度桥，不能等待不存在的默认话题 |
| 发送锁 | `post_run()` 调用 `unlockAndPublish()`，没有配对获取发布锁 | 修复发布 API 使用方式，保证 CRC 与消息来自一致快照 |
| 故障检查调度 | FSM 的 `run()` 后才检查退出条件；`run()` 与推理共享 `env_mutex` | watchdog 和命令发送独立于推理锁，推理卡死不能阻塞故障处理 |
| 状态有效性 | 通用订阅包装直接复制消息；默认超时为 1000 ms | 检查 CRC、有限值、四元数、状态码和各流新鲜度；阈值经测试确定 |
| 视觉/IMU 中断 | 已接入 lowstate 超时，缺少完整的相机、torso IMU、动作年龄检查 | 每个输入流和推理结果都有独立时间与故障状态 |
| 命令范围 | action 的 `clip:null` | 增加基于硬件与任务验证的关节范围、目标增量和力矩风险检查 |
| FSM | 仍启用了舞蹈等状态 | 实机任务配置仅保留本次验收的状态与手柄转换 |

### 4.1 发布锁问题需要单独说明

[FSMState::post_run()][fsmstate] 直接调用 `unlockAndPublish()`；实际安装的 [Publisher.h][publisher] 在这个函数里调用 `mutex_.unlock()`。搜索当前控制器没有找到与它配对的 `lowcmd->trylock()` 或 `lock()`。这属于错误的锁使用，可能形成未定义行为和消息读写竞争；一次仿真运行成功不能证明这个路径可靠。

可以保留包装层，但必须遵守其“成功取得锁 → 写入完整消息 → unlockAndPublish”的约定，并把 `enter()/run()/exit()` 中对命令的修改都纳入一致设计。更清晰的方案是：FSM 产生独立目标快照，由唯一发送线程构建本地 `LowCmd_`、计算 CRC，然后调用 SDK publisher。不要只在一个函数开头补锁，却遗漏状态切换路径。

### 4.2 不把推理线程当作故障处理线程

当前 [State_RLBase.h][rlh] 在 `env_mutex` 内执行整次推理，FSM 的动作读取也使用同一把锁；若 ONNX 卡住，FSM 后面的超时和遥控器检查可能无法及时运行。建议用带时间戳的不可变动作快照或双缓冲，发送线程只做短时间拷贝，并独立检查动作是否过期。

## 5. 实机观测必须与模型一致

### 5.1 本体观测：按特征分块，共 768 维

每个控制步生成 96 维特征，每个特征块保存 8 帧，从旧到新。控制周期保持 20 ms，历史跨度为 0.14 s。

| 拼接区间，左闭右开 | 内容 | 处理 |
| --- | --- | --- |
| `[0,24)` | 8 帧 torso 角速度 | rad/s，乘 0.25 |
| `[24,48)` | 8 帧重力方向 | 世界向下单位向量转到 torso 坐标系 |
| `[48,72)` | 8 帧速度命令 | `[vx,vy,yaw_rate]`，保持当前命令处理约定 |
| `[72,304)` | 8 帧关节位置 | policy 顺序的 `q-q_default` |
| `[304,536)` | 8 帧关节速度 | policy 顺序的 dq，当前默认 dq 为零，再乘 0.05 |
| `[536,768)` | 8 帧上一步动作 | actor 的原始动作，不是绝对关节角 |

不能改成“第 1 帧全部 96 维，再第 2 帧全部 96 维”。原始观测总维度为 `768+4608=5376`，但 actor **不直接接收 5376 维**：先把 4608 维图像送入编码器，得到 128 维，再与 768 维拼成 896。[当前观测实现][observations]、[任务解析][trainreport]

启动时用有效观测补齐历史；全零重力和全零关节历史不代表真实站姿。该导出配置不应额外套一遍自定义均值方差归一化，也不应向实机测量再叠加训练噪声。

### 5.2 torso IMU 与 pelvis IMU 不能混用

当前策略根节点是 `torso_link`，控制器读取 `rt/secondary_imu`。官方 G1 示例同时订阅这个话题，并区分 torso 和 pelvis 的 IMU。[本地官方示例][sdk-example]、[当前 CameraArticulation][articulation]

按当前策略约定，设 `R_WT` 把 torso 向量旋转到世界坐标，则：

```text
g_T = transpose(R_WT) × [0, 0, -1]
omega_obs = 0.25 × omega_T
```

本地 SDK 的姿态辅助函数按 `w,x,y,z` 构造四元数；仍需用实机静止、前倾和侧倾数据检查方向、单位与安装变换。接收后先检查有限值和四元数范数。[SDK 姿态辅助函数][terminations]

如果该固件没有可用 torso IMU，不能直接用 pelvis gyro 顶替。需要通过腰关节正运动学求 `R_WT=R_WP R_PT(q)`，角速度还要包含腰关节速度引起的相对运动，而不只是旋转 pelvis gyro。D435i 自带的 IMU 也不是自动校准好的 torso 姿态估计器，不能不经标定与融合就替换。

`IMUState_` 当前定义没有独立采样时间戳字段，应保存外部电脑的接收单调时间；这能检查接收新鲜度，但不等于获得了真实采样时刻。[IMU 消息定义][imu-idl]

### 5.3 关节映射、符号和默认姿态

当前 policy 顺序为：腰 pitch/roll/yaw，左腿 6 关节，右腿 6 关节，左臂 7 关节，右臂 7 关节。映射到 DDS 电机索引为：

```text
[14,13,12, 0,1,2,3,4,5, 6,7,8,9,10,11,
 15,16,17,18,19,20,21, 22,23,24,25,26,27,28]
```

当前配置的腰部三个符号为 `-1`，其余为 `+1`。它来自训练 torso-root 模型与部署 PR 坐标的转换；**这是当前工程的约定，不是对所有 G1 或所有模型的通用规则**。实机要按 SDK 关节定义和受控的小幅测试逐项核对，不能仅凭左右对称或仿真外观确认。

令 `m(i)` 为上述索引，`s_i` 为符号，`b_j` 为经过标定的零位偏置；当前仿真约定 `b=0`：

```text
q_policy[i]  = s[i] × (q_DDS[m(i)] - b[m(i)])
dq_policy[i] = s[i] × dq_DDS[m(i)]
q_target_policy[i] = q_default[i] + action_scale[i] × action[i]
q_target_DDS[m(i)] = b[m(i)] + s[i] × q_target_policy[i]
```

真实 robot 替代的是仿真 DDS 发布者，不再运行 `instinct_parity.py`。因此不要把仿真边界中的腰部负号转换额外复制一遍到实机状态上；控制器约定之外的额外翻转会造成重复取负。

## 6. ONNX 输出如何变成 SDK 命令

actor 输出是 29 维动作，经逐关节 scale 和默认姿态转换后，成为关节位置目标。通常沿用当前接口设置 `dq_des=0`、`tau_ff=0`，并把 kp/kd 写入对应 DDS 电机；不要同时在 PC 上再次计算一份完整 PD 力矩、又保留非零 kp/kd，否则会重复施加反馈。

本地 SDK 命令字段为 `q/dq/kp/kd/tau`。以下公式表达目标控制律，不声称真实电机与 MuJoCo 的全部执行器动力学相同：

```text
tau ≈ kp × (q_des-q) + kd × (dq_des-dq) + tau_ff
```

当前训练参数摘要如下；**它们是复现该策略的基线，不是已验收的实机安全增益或实机最大力矩**：

| 关节组 | kp | kd | 训练力矩上限，Nm |
| --- | ---: | ---: | ---: |
| hip pitch / hip yaw / waist yaw | 40.1792 | 2.5579 | 88 |
| hip roll / knee | 99.0984 | 6.3088 | 139 |
| ankle pitch/roll、waist pitch/roll | 28.5012 | 1.8144 | 50 |
| shoulder / elbow / wrist roll | 14.2506 | 0.9072 | 25 |
| wrist pitch/yaw | 16.7783 | 1.0681 | 5 |

逐关节完整配置以 [deploy.yaml][deploy] 和 [训练参数快照][profile] 为准。kp/kd 数组在此工程中是 **DDS 顺序**，action scale、offset 和 `joint_ids_map` 是 **policy 顺序**；不能把所有数组直接按同一顺序 zip 在一起。

硬件部署前还要确认：关节允许范围、零位、腰是否解锁、实际鞋底/负载、执行延迟、电机状态和固件限幅。仿真中的 `armature`、摩擦、惯量与力矩限制不会随着 ONNX 文件自动写入机器人。

若增加目标限幅或速率限制，需要记录原始动作与实际目标，并把该修改带回仿真回归。大量持续触发限幅说明策略/映射/机械条件存在问题，不应仅把输出裁小后继续推进台阶实验。

## 7. D435i 到模型深度输入：本方案的重点

### 7.1 相机在机器人上，推理在外部电脑

网线连接不会让外部电脑的 `pyrealsense2` 自动枚举机器人 USB 上的 D435i。先在机载侧确认相机连接、现有驱动和数据服务：

- 如果已有可靠的原始深度、内参及采集时间输出，优先接入该流，避免两个程序同时争用设备。
- 如果没有可用深度服务，在有相机访问权限的机载电脑运行 librealsense 采集桥。
- 不把 RGB 视频流、彩色深度预览或 LiDAR 点云当成当前模型要求的原始深度。

推荐机载侧完成内外参重投影及 18×32 预处理，只传模型输入与健康信息。单帧 `576×4=2304` 字节，按 50 帧/s 计算净图像载荷为 115200 字节/s，不含 DDS 开销；验证阶段另存原始深度和标定参数，便于回放定位问题。

librealsense 提供深度采集、内外参和投影工具，但不替代这条自定义桥。[RealSense 官方 SDK](https://github.com/realsenseai/librealsense)

### 7.2 先确定深度单位和坐标系

对 Z16 深度，读取设备的实际 depth scale 后换算到米，不能固定假设一个整数单位总是 1 mm。RealSense 光学坐标通常为右、下、前；本项目相机 world convention 为前、左、上。[官方投影说明](https://github.com/realsenseai/librealsense/wiki/Projection-in-RealSense-SDK-2.0)

若只变换坐标轴名称，光学点 `[x_o,y_o,z_o]` 对应 `[z_o,-x_o,-y_o]`。再结合真实相机到 torso 的外参，才能与训练相机匹配。相机壳体位置不等于深度光学中心位置。

训练相机相对 torso 的标称参数：

```text
位置，m： (0.0487988662, 0.01, 0.4378029938)
旋转，wxyz： (0.9135367613, 0.0043633093, 0.4067366431, 0)
原始网格：64 × 36
视场角：水平 89.51°，垂直 58.29°
```

真实 D435i 的安装姿态、光学中心与所选分辨率下的内参必须实测。不要因为相机型号相同，就假定它与上述虚拟相机相同。

当前相机类通过“完整父 body 姿态 × 相机 offset”计算世界姿态；不要仅看到配置里的 `ray_alignment="yaw"` 字样就额外对实机图像做消除 roll/pitch 的稳定化。[相机实际位姿实现][camera-pose]

### 7.3 几何重投影与图像预处理是两件事

建议按以下顺序处理：

1. 获取真实深度、该模式的内参、畸变模型、depth scale 和采集时间。
2. 使用标定模型反投影为真实相机坐标中的三维点，再变换到训练虚拟相机坐标。
3. 用训练的 64×36 射线网格投影和 z-buffer 生成平面深度，明确遮挡、缺失区域和视场覆盖。
4. 按当前模型约定处理距离范围，再裁剪上方 18 行、左右各 16 列，得到 18×32。
5. 应用 3×3、sigma=1 的高斯模糊，按 0–2.5 m 归一化到 0–1，输出 float32。

训练射线使用像素中心。以整数像素索引表示时，对应虚拟主点约为 `(31.5,17.5)`，焦距由视场角计算：`fx=32/tan(89.51°/2)`，`fy=18/tan(58.29°/2)`。匹配时保留这个半像素约定。

如果真实光心和姿态与虚拟相机确实一致，只需要内参重采样和深度处理；如果它们不一致，简单 `resize` 或对平移场景使用单张图像旋转，都不能补出正确遮挡关系。相机视场之外和被实体遮挡的区域也不能凭重投影恢复，覆盖不足时应调整训练相机并重新适配策略。

RealSense 的光轴深度已经是平面深度的一种表示，不要对它无条件再乘一次 ray cosine。只有从径向距离转换到平面距离时才需要该转换；转换到新的虚拟视角后，应使用新视角的前向分量。

### 7.4 这个 checkpoint 还存在特殊的 legacy-depth 约定

当前 Teleop Play 兼容旧 checkpoint：近距离命中被当成 miss，miss 输出 2.5 m，再归一化为 1。距离过滤基于射线距离，不能只把所有平面深度简单截到 2.5 m 就认定完全一致。[深度实现][depth]、[sim2sim 对齐报告][simreport]

上一轮还发现虚拟相机射线起点位于头部网格内部，并依赖背面剔除。这个约定可以让两个仿真匹配，却不证明它真实复现了物理 D435i 的成像。因此实机应重点比较头部/手臂遮挡、台阶边缘和无效像素的分布。

实机深度为零通常代表无效测量，不能直接作为“零距离障碍”送入模型；为兼容旧输入而填最大值时，必须另行保存无效比例和有效视场信息。整幅图失效不能伪装成一张全远距离的正常图。若真实相机与 legacy 分布差别很大，应使用真实噪声、遮挡和缺失模式重新训练/蒸馏，而不是永久依赖人工掩膜掩盖差异。

### 7.5 深度历史按时间取，不能按 D435i 原始帧数取

模型需要的历史相对时间为：

```text
[t-0.70, t-0.60, t-0.50, t-0.40,
 t-0.30, t-0.20, t-0.10, t] 秒
```

D435i 的实际可用深度模式与帧率先在设备上枚举和测量，不预设一定能以某个分辨率稳定输出 50 Hz。若相机运行 30 或 60 Hz，推荐维护带采集时间的原始帧队列，在每次 50 Hz 策略调用时，为上述目标时间选择“不晚于目标时间的最新有效帧”；必要时允许短时间保持上一帧。

当前代码用 `round(delta_time/20ms)` 补帧，不能正确代表任意 30/60 Hz 时间序列。应替换这个历史组织逻辑，而不只是把 `CAMERA_DT` 改成 1/30。

跨机时间处理还需要：

- 机载采集时间映射到可与 PC 比较的时间轴；记录并检查两台电脑的时钟偏差。
- 如果使用相机硬件时间戳，先识别其 timestamp domain，再建立到主机时间的映射。
- 同时保存采集、机载发送、PC 接收和推理时间；不能用 PC 收到帧的时间冒充曝光时刻。
- 保持旧图像不会让它变新鲜；若桥定期重发图像，原采集时间和帧序号必须保留。

官方 SDK 提供帧时间戳与 metadata 的访问入口；跨机同步和历史选择是本项目需要实现的逻辑。[RealSense API How To](https://github.com/realsenseai/librealsense/wiki/API-How-To)

### 7.6 兼容当前自定义 DDS 深度格式

当前消息虽然名为 PointCloud2，内容实际是按行展平的 **576 个归一化深度浮点数**，不是 XYZ 点云：

| 字段 | 兼容现有实现的值 |
| --- | --- |
| topic | `rt/camera/processed_depth_cloud` |
| height / width | `1 / 576` |
| fields | 单字段 `z`，offset=0，datatype=FLOAT32，count=1 |
| point_step / row_step | `4 / 2304` |
| data | 2304 字节，小端 float32；逻辑形状 18×32，按行展平 |
| header.stamp | 保留有明确定义的图像时间；不能随意重置成发送时刻 |
| data 数值 | 0–1 的归一化深度，不是毫米，也不是未归一化的米 |

健康状态、有效像素比例和原始采集序号可另发辅助消息。建议消费者同时检查 fields、步长和数值；当前消费者主要检查元素数量、字节数和大小端，尚不充分。[深度 DDS 发布代码][bridge]、[深度订阅类型][ros2sub]

## 8. 外部电脑上的调度和故障处理

建议分开四条执行路径：

| 路径 | 设计要求 |
| --- | --- |
| SDK 状态回调 | 校验后保存不可变状态快照及接收时间，不做 ONNX 或图像处理 |
| 相机接收 | 保存带时间戳的图像，不因网络抖动积压无限队列 |
| 策略线程 | 单调时钟 50 Hz；组观测、encoder、actor、检查动作、提交快照 |
| 命令发送/watchdog | 独立运行，读取最近有效目标，检查状态/IMU/视觉/动作年龄，发送完整 SDK 命令 |

官方低层示例的命令周期是 2 ms，可作为发送线程的初始实现参考，最终频率应依据本机 SDK/固件和时序测量确认。**发送频率与策略频率不同**：在两个策略步之间保持最近一次经过检查的关节目标，不要因为发送更频繁就把 actor 或历史更新也提到 500 Hz。

外部电脑应记录推理耗时的 p50/p95/p99、超时次数、状态到目标的端到端延迟和相机采集到动作的延迟。CPU ONNX Runtime 是否够用以实测 20 ms 周期预算为准，训练使用 GPU 不代表部署必须使用 GPU。

失效处理要区分：

1. 有效传感器下的操作者松杆：通过原命令限速回到零速度，策略继续维持平衡。
2. 相机变旧但本体状态有效：按已验证的降级状态处理；不能无限沿用旧图走台阶。
3. 状态/IMU 失效、非有限动作或推理停滞：停止使用过期策略目标，进入经过现场验证的故障处理路径。
4. 网络完全断开：PC 发送的保护命令本身也无法到达，必须验证机器人本地超时行为和独立的现场停止手段。

当前 `Passive` 是 `kp=0、kd` 非零的阻尼状态，不等于“保持站立”，也不等于硬件断电急停。在无支撑状态下直接转阻尼可能倒地。初始低层测试应有防跌落支撑，明确操作者停止流程；不要把仿真的 `HOLD_UNTIL_POLICY` 当成实机存在的功能。

超时阈值必须按测量和故障注入确定。例如可以先在离线/台架测试中评估本体数据 20 ms、动作 60 ms、图像 `max(3×相机周期,100 ms)` 的候选阈值；它们不是厂商规定，也不是已证明适用于该实机的安全参数。

## 9. 建议实施顺序与验收产物

| 阶段 | 做什么 | 进入下一阶段前应取得的证据 |
| --- | --- | --- |
| A：只读通信 | PC 接收 lowstate、torso IMU；机载侧读取 D435i 与标定 | 类型/型号正确，29 关节状态完整，CRC 和频率统计，图像单位与时间清楚 |
| B：观测回放 | 录制实机数据，离线生成 5376 维观测与 ONNX 输出 | 静止重力、关节零位、各 block 顺序正确；深度重投影覆盖足够 |
| C：影子推理 | 接实时数据并推理，但不创建 lowcmd publisher、不接管厂商控制 | 推理延迟、动作分布、输入丢失处理可记录和复现 |
| D：受支撑低层验证 | 明确接管后逐项验证符号、默认姿态、增益与退出行为 | 电机方向正确、无异常跟踪/持续饱和；停止与通信失效处理已验证 |
| E：受保护平地 | 零命令站立、短距离前进、停止、有限转向 | 多次重复通过，记录姿态、速度、力矩估计、温度和故障事件 |
| F：单阶再楼梯 | 从更低的单阶开始，再到连续上/下阶 | 明确成功率、失败类型、接触与图像时序；上阶和下阶分别验收 |

单次成功不能替代重复验证；仿真里已经会回退的 20 cm 台阶不应作为首次实机项目。

特别注意当前命令逻辑：非零前进命令有 **0.45 m/s 下限**，轻推手柄不一定产生 0.1 m/s 慢走。早期低速验证需要先在仿真中评估低速命令支持或训练相应策略；不要为了首次上机临时把 action scale 缩小一半，这会改变整个闭环。当前 `A` 是清零速度目标，`LT+B` 是软件转 Passive，都不是独立硬件急停。[当前手柄处理][rlcpp]、[FSM 配置][fsmcfg]

建议每次记录：模型与配置 hash、SDK/固件版本、机器人型号、鞋和负载；各数据源的采集/接收时间；q/dq/torque estimate；IMU 原始值和转换值；原始及预处理深度；命令；原始动作与实际目标；所有限幅、超时和模式转换。基于这些记录再做实机延迟、增益、摩擦和相机噪声辨识。

## 10. 具体代码工作清单

建议保留当前 sim2sim 路径，新增独立实机模式，避免修改网络后误把仿真程序当作实机程序。

| 建议新增或修改 | 主要内容 |
| --- | --- |
| 实机入口，例如 `g1_ctrl_real` | 实体网卡、domain、只读默认、型号读取、显式接管与有限超时 |
| `deploy_real.yaml` | `sync_sim_time:false`；固定模型和标定版本；实测的时序与硬件约束 |
| 状态接收适配器 | CRC、有限值、状态码、torso 坐标变换、接收时间与一致快照 |
| 机载 D435i 深度桥 | 接入现有深度驱动或 librealsense，标定重投影、预处理、带时间戳发送 |
| 深度历史模块 | 按目标时刻选帧，支持非 50 Hz 采集与丢帧；单独维护新鲜度 |
| 唯一命令发送器 | 修复发布锁，显式 PR 和型号，完整命令 CRC；与推理线程隔离 |
| 故障状态机 | 状态/IMU/相机/动作年龄、推理异常、手柄失联及退出处理 |
| 离线回放工具 | 固定实机输入，比较 Python/C++ encoder latent、actor 输出和实际目标 |

这些名称和字段属于设计建议，当前命令行并未提供完整的 `--read-only`、`--arm` 或 `--config deploy_real.yaml` 功能，不能把它们当成现成可运行参数。

编译外部电脑控制器时，检查当前 SDK 与 CycloneDDS 的实际链接版本：

```bash
ldd /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/build/g1_ctrl
readelf -d /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/build/g1_ctrl
```

这台开发机曾存在 CycloneDDS 多版本与 ROS 环境库覆盖问题，现有 CMake 已加 RPATH；换机器时需要重新核实，不应只复制当前 conda 环境变量中的绝对路径。机载深度桥与外部 PC 可能采用不同 CPU 架构，各自安装匹配的 SDK/依赖；当前 `onnxruntime-linux-x64-1.22.0` 不能直接作为 ARM 库使用。

## 11. AMP、SuperMimic 与后续训练的关系

部署包需要 actor、depth encoder、观测/动作配置与标定信息。AMP 判别器、训练 critic、专家动作库和训练世界模型不在当前 ONNX 推理链中；SDK 也不会替策略执行 AMP。

若实机图像和执行器条件与训练相差明显，优先将实测分布带回训练：相机内外参、真实缺失深度与曝光延迟；电机响应与通信延迟；鞋底摩擦、负载与关节偏置。台阶 AMP 数据需要覆盖真实任务中的重心转移、抬脚和落脚过程，但增加 AMP 奖励不能修复错误关节映射或错位图像历史。

当前 checkpoint 的 legacy-depth 行为与实机成像之间仍存在待验证差距。推荐先用它完成观测链和接口验收，再决定是否以物理可实现的 D435i 相机模型重新训练/蒸馏，而不是在未建立实机回放证据时反复调整奖励系数。

## 12. 仍需现场确认的信息

硬件方案已经确定，以下细节仍决定实现：D435i 连接到哪台机载电脑、该电脑是否开放登录和 USB 访问、是否已有深度服务；真实内外参与可用流模式；机器人固件、反馈型号值、torso IMU 的可用性与轴向；实体网卡/网络配置；实际鞋和负载；现有厂商模式退出与本地失联处理行为。

下一步最有价值的产物是：**一段不发送电机命令的同步记录——29 关节状态、torso IMU、D435i 原始深度、内外参及两端时间戳**。它能把目前的部署方案转化为可验证的观测输入和时序，而不是仅凭仿真画面判断能否上机。

官方 G1 开发文档入口为 [Unitree G1 Quick Development](https://support.unitree.com/home/en/G1_developer/quick_development)。该网页本次没有返回可解析正文，因此本文没有据此假定固定 IP、具体固件权限或急停组合键；这些以该台 G1 的现场文档与核实结果为准。

[main]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/main.cpp:14
[rlcpp]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/src/State_RLBase.cpp:49
[rlh]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/include/FSM/State_RLBase.h:43
[deploy]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/config/policy/parkour_supermimic/params/deploy.yaml
[simreport]: /home/aimech/Project/unitree/InstinctMJ/docs/unitree_mujoco_sim2sim_alignment.md
[trainreport]: /home/aimech/Project/unitree/InstinctMJ/docs/g1_parkour_supermimic_amp_deployment.md
[sdk-example]: /home/aimech/Project/unitree/unitree_sdk2/example/g1/low_level/g1_ankle_swing_example.cpp:185
[lowcmd-idl]: /home/aimech/Project/unitree/unitree_sdk2/include/unitree/idl/hg/LowCmd_.hpp:23
[lowstate-idl]: /home/aimech/Project/unitree/unitree_sdk2/include/unitree/idl/hg/LowState_.hpp:25
[imu-idl]: /home/aimech/Project/unitree/unitree_sdk2/include/unitree/idl/hg/IMUState_.hpp:21
[shutdown]: /usr/local/include/unitree/dds_wrapper/robots/go2/go2.h:20
[fsmstate]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/include/FSM/FSMState.h:56
[publisher]: /usr/local/include/unitree/dds_wrapper/common/Publisher.h:77
[articulation]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/include/unitree_articulation.h:76
[observations]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/include/isaaclab/envs/mdp/observations/observations.h
[terminations]: /home/aimech/Project/unitree/unitree_sdk2/include/unitree/robot/g1/common/terminations.hpp:19
[profile]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_mujoco/simulate_python/instinct_profile.json
[camera-pose]: /home/aimech/Project/unitree/InstinctMJ/src/instinct_mj/sensors/grouped_ray_caster/grouped_ray_caster_camera.py:604
[depth]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_mujoco/simulate_python/depth_camera.py
[bridge]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_mujoco/simulate_python/unitree_sdk2py_bridge.py:299
[ros2sub]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/include/ros2_sub.h
[fsmcfg]: /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/config/config.yaml
