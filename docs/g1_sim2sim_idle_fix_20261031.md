# G1 零手柄输入持续后退：训练历史、根因与修复

核对日期：2026-10-31。

- 训练：`logs/instinct_rl/g1_parkour_supermimic/2026-10-30_12-56-08_supermimic`。
- 控制器：`/home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/build/g1_ctrl`。
- 本次已修改实际部署目录；未重新训练、未改变网络权重、未把零命令时的动作强制清零。
- 结论：新权重配上旧的深度命中拒绝规则，是这次**持续后退和侧向漂移**的主要原因。修复后该现象消失，但仍有约 1.5 cm/s 的缓慢前漂，不能称为完全原地站定。

## 1. 实际加载的权重

`config/config.yaml` 的 Velocity 状态选择 `config/policy/parkour_supermimic1`。此前其 `exported` 符号链接指向 **10 月 27 日**目录，但其中的三个模型文件与用户指定 **10 月 30 日**目录逐字节相同：旧目录中的内容已被更新，目录日期不能代表权重来源。

进一步将 ONNX initializer 与 `model_230000.pt` 对比：actor 的 34 个学习参数张量、encoder 的 8 个学习参数张量均完全一致；其余 initializer 是图内常量。因此此次复现与修复使用的是指定 run 的 **230000 checkpoint**。

已把完整模型（包括 `actor.onnx.data`）复制到该 run 的 `exported_230000/`，写入 `deployment_provenance.json`，并将正在使用的 `parkour_supermimic1/exported` 链接切换到这个固定目录。没有修改原始导出或旧训练目录内容。

| 文件 | SHA256 |
|---|---|
| actor.onnx | d28e477809ebbcf2b303ab2666b19e35f1ca05582c9d6dd9e3aa6f2711e226c6 |
| actor.onnx.data | 6a785309e563f03e4291a27816798951d62d788e48d4e6acaa0e97042539ae32 |
| 0-depth_encoder.onnx | 5725c0f8bb67c108e7021309afb52a45bb8a31923a2221ff294f46f387c658b9 |

## 2. 训练历史

TensorBoard 日志最后记录到 iteration **234400**，累计日志训练时间 **31.10 h**；最近完整策略文件是 **230000**。下表为各阶段结束前 10000 次 iteration 内的日志均值，不是单个最佳点。

| 截止 iteration | sim/reward | 平均回合步数（上限 1000） | 终止比例 | 平均地形等级 | WM 8-step error |
|---:|---:|---:|---:|---:|---:|
| 10000 | 5.255 | 733.5 | 40.18% | 3.902 | 0.325 |
| 50000 | 7.287 | 954.9 | 9.10% | 6.024 | 0.138 |
| 100000 | 7.611 | 965.4 | 7.24% | 5.972 | 0.141 |
| 150000 | 8.024 | 971.3 | 5.54% | 5.997 | 0.135 |
| 200000 | 8.028 | 973.9 | 5.36% | 6.007 | 0.192 |
| 230000 | 8.090 | 983.3 | 3.68% | 5.995 | 0.230 |

`terminated_fraction` 是每个日志窗口中非超时终止数 / 结束回合数；表中再取这些窗口比值的均值，并非整个阶段的严格加权失败率，也不是越障通过率。

判断：

- 前 5 万轮改善最快，后续主要改善存活与稳定性；地形等级长期停留在约 6，15 万轮以后奖励提升已经较小。
- 22–23 万轮平均回合约 **19.67 s**；这不证明机器人一定在有效前进，也不证明零命令无漂移。
- 后期世界模型误差回升（约 0.135 → 0.230），值得单独检查，但不能据此认定策略崩溃：仿真奖励和存活统计没有同步崩溃。
- 训练保存配置包含 `rel_standing_envs=0.07`，以及专门的 `perlin_rough_stand` 零速度地形。不能解释为“完全没训练过站立”。
- 现有标量没有按零命令状态独立统计长期水平漂移；判断站立必须依赖闭环轨迹。

曲线与原始统计保存在该 run 的 `analysis_2026-10-31/training_history.png`、`training_summary.json`。

## 3. 确认的部署差异

训练保存的相机参数：

```yaml
min_distance: 0.1
rejected_hit_behavior: continue
mesh_filter_max_hops: 6
mesh_filter_epsilon: 0.0001
```

但原 `simulate_python/depth_camera.py` 在找到距离 ≤0.1 m 的命中后，直接把像素写成最大深度 2.5 m。这个实现相当于 `miss`，没有执行训练侧的继续射线查询。

机器人头部/自身的近距离几何会触发这一分支。训练侧会继续查找后面的有效表面；旧部署侧则给出最大距离。即使图像尺寸、归一化和模型都相同，输入内容也发生显著变化。

在训练框架生成的**同一场景、同一姿态**中进行 CPU/Warp 对照，处理后 18×32 深度 patch：

| 比较 | 最大绝对误差 | 平均绝对误差 |
|---|---:|---:|
| 原部署 miss vs Warp continue | 0.796749 | 0.0390534 |
| 修复 continue vs Warp continue | 0.000007257 | 0.000002137 |

切换规则改变了 77 / 576 个像素（阈值 1e-4）。这是固定姿态的数值验证，不能扩展成所有姿态、所有地形逐位相同的承诺。

零命令只占观测的一部分；错误深度依然能使策略产生持续行走动作。无需存在负速度命令，才可能出现身体后退。

## 4. 已应用的修改

修改位于 `hiking-in-the-wild-sim2sim`：

- `simulate_python/depth_raycast.cpp`：保留网格背面剔除，增加近距离命中后续查询；使用累计径向距离、6 次过滤上限和 1e-4 m 偏移。
- `depth_raycast.py`：同步 native 函数参数。
- `depth_camera.py`：支持 `continue` / `miss`，新模型使用 `continue`；保留最大距离、平面深度换算、裁剪和归一化。
- `config.py`：默认 `continue`；显式旧模型兼容项为 `SIM_DEPTH_HIT_MODE=miss`；非法值启动即报错。
- `unitree_mujoco.py`：启动打印正在使用的深度规则。
- `test/test_depth_continue.py`：覆盖近遮挡后有效表面、legacy 行为、跳数上限、无后续命中、最大距离以及无遮挡射线。
- 原有 `test_instinct_alignment.py` 的历史 fixture 显式按 `miss` 检验，避免误把旧数据当作新规则参考。
- 控制器配置说明与实际模型链接改为 10 月 30 日 230000 checkpoint。

本次仅改相机相关行为及模型定位，没有修改控制增益、腰部符号、关节顺序、命令死区或策略输出，也没有新增冻结身体/固定关节的停止补丁。

任务增量补丁：[g1_depth_continue_20261031.patch](patches/g1_depth_continue_20261031.patch)。补丁针对任务开始时的工作树，包含原有未提交修改作为上下文；它不是对干净 upstream 的独立完整安装包，也不含模型/符号链接操作。

## 5. 闭环验证

实际 Python MuJoCo + 实际 C++ `g1_ctrl`，隔离 DDS domain 66/67，接口 `lo`。使用虚拟手柄，只发送进入 FixStand / Velocity 的按键；零输入测试的所有速度轴始终为零。进入策略前存在启动固定，表内时长均只统计**固定解除之后**，全程无支撑弹簧。

| 测试 | 策略运行仿真时间 | 最后 5 s 水平位置范围* | 最后 5 s 平均根速度 | 最后 5 s 净水平漂移速度 |
|---|---:|---:|---:|---:|
| 修复前，零输入 | 23.24 s | 1.992 m | 0.4044 m/s | 0.3985 m/s |
| 临时副本修复后，零输入 | 23.10 s | 0.0726 m | 0.0359 m/s | 0.0145 m/s |
| 修复后，前进再松杆 | 33.58 s | 0.0323 m | 0.0321 m/s | 0.0064 m/s |
| 实际安装目录，零输入复测 | 34.50 s | 0.0742 m | 0.0361 m/s | 0.0148 m/s |

\* 水平位置范围定义为 `hypot(max(x)-min(x), max(y)-min(y))`，不是总路程。平均根速度包含平衡时的上下运动；净水平速度更适合衡量慢漂移。

修复前 x 最小达到 -3.83 m，最终 xy 为 (-3.35, -7.00) m。实际目录修复后没有持续后退，最小 x 约 -0.00082 m，34.50 s 后 xy 为 (0.509, -0.035) m。前进后松杆测试未摔倒，但仍有少量慢漂移。

其余检查：射线回归通过；旧 Warp fixture 最大误差 2.265e-6；DDS 映射/原生力矩检查误差 1.42e-14；修改过的 Python 文件语法检查通过。C++ 控制器未改，不需要重编译；射线辅助库已在运行测试时自动重编译。

原始 CSV、控制器/模拟器日志、`validation_summary.json` 和 `depth_and_idle_comparison.png` 均归档在该 run 的 `analysis_2026-10-31/`。

### 残余慢漂移的训练环境对照

使用同一 ONNX，在原生 InstinctMJ / Warp 中构造平坦站立地形（零 Perlin 高度、无围墙），去掉初始根速度扰动、观测噪声和视觉随机延迟，保持正常策略输出。连续运行 **35.00 s**，命令三轴全程严格为零，无终止/重置；最终水平位移 **(0.731, -0.187) m**，最后 5 s 净漂移速度 **0.0200 m/s**。

因此慢前漂在没有 C++ 控制器和 DDS 的原生环境中同样存在，至少包含当前 checkpoint 的零命令站立能力问题。两个引擎的接触与执行器延迟仍非完全相同，不能声称慢漂移的每一部分都已归因。修复深度规则解决的是显著后退；若目标是严格原地站定，还需另行改善站立策略/停止控制并验收，不能用当前训练的平均回合长度代替该指标。

原始记录：`native_idle.csv`、`native_idle.log`、`native_idle.py`。

## 6. 使用方式与限制

**两个进程都需要重启**；只重启 `g1_ctrl` 不会更新已经运行的 Python 相机。

仿真终端：

```bash
cd /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_mujoco/simulate_python
SIM_DEPTH_HIT_MODE=continue /home/aimech/miniconda3/envs/instinct/bin/python unitree_mujoco.py
```

应看到 `[Depth] rejected_hit_behavior=continue`。控制器终端仍然使用：

```bash
cd /home/aimech/Project/unitree/hiking-in-the-wild-sim2sim/unitree_rl_lab/deploy/robots/g1_29dof/build
./g1_ctrl
```

`LT + ↑` 进入 FixStand，`RB + X` 进入策略。本次仅做本机仿真验证，未连接真机，未验收整段上下楼梯。

当前修复消除了已复现的持续后退，并不等于零漂移定位控制。残余慢漂移必须独立于这次深度 bug 评价，不能通过把策略动作清零来声称解决。

## 7. 版本保存范围

两个仓库在本次开始前均存在大量未提交修改。为避免把之前的修改或模型混入提交，本次在 InstinctMJ 保存本报告与仅包含本次增量的补丁；实际 sim2sim 源码修复保留在用户指定目录工作树中。训练日志、导出模型、图表、原始测试轨迹不纳入 Git，原有修改保持原样。
