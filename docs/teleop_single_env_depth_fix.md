# G1 SuperMimic 手柄播放：单环境零输入乱动问题

修复日期：2026-10-28。

适用任务：`Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0`。

复现使用 `logs/instinct_rl/g1_parkour_supermimic/2026-10-27_02-05-58_supermimic/exported` 中的 ONNX。原命令无需增加参数，退出旧进程后重新运行即可：

```bash
cd /home/aimech/Project/unitree/InstinctMJ
.venv/bin/instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file logs/instinct_rl/g1_parkour_supermimic/2026-10-27_02-05-58_supermimic/model_100000.pt \
  --num-envs 1 --use-onnx True --gamepad True --viewer native \
  --gamepad-max-lin-x 0.8 --no-obs-noise True
```

## 1. 根因及证据

问题发生在 `GroupedRayCaster._raycast_active_rays()` 的二次射线输出缓冲区。相机遇到距离小于 `min_distance=0.1` 的表面时，会继续向后查询。实际活跃射线数量通常小于已分配的缓冲区容量。

旧实现的逻辑是：

```python
output_view = buffer[:, :active_count]
rays(dist=wp.from_torch(output_view.contiguous()), ...)
return output_view[active_env_ids, active_slot_ids]
```

- `N=1`：这个切片通常仍是连续张量，`contiguous()` 返回原视图，射线结果可以读回。
- `N>1` 且 `active_count < capacity`：切片不连续，`contiguous()` 创建新张量。Warp 写入临时副本，返回时却读取旧视图；距离和几何索引仍是 `-1`，这些射线被当作未命中。
- 因此相同机器人状态会得到不同深度图，旧策略在单环境下收到与其批量训练不同的视觉输入。

固定同一平坦起点、相同姿态、零根速度、关闭观测噪声后：

| 对照 | 结果 |
| --- | --- |
| 修复前 N=1 与 N=2 的初始 qpos、qvel、本体观测 | 完全一致 |
| 修复前初始总观测最大绝对差 | 约 0.51269，来自深度部分 |
| 修复前初始最大绝对动作：N=1 / N=2 | 约 4.90219 / 0.65732 |
| 修复前 N=1 零指令 | 第 174 个控制步触发重置，约 3.48 秒 |
| 单独移除 BVH 修改并正确读取 N=2 射线输出 | N=1 / N=2 初始观测与动作完全相同，但旧策略仍不稳定 |
| 单环境使用显式缺失深度兼容模式 | 初始观测与动作和旧 N=2 对照完全相同 |

这也排除了“单环境 ONNX batch 计算错误”和“手柄零输入变成非零命令”作为此次复现的原因。对照中速度指令始终为零。

工作区此前还有一段强制把单环境 `group_root[0]` 改成 `0` 的处理。该处理未解决输出副本问题；真实后端根节点在本次单环境中为 `578`。修复已移除此分支，所有环境都使用后端提供的 BVH 根节点。

## 2. 修复及旧模型兼容

### 正确读取二次射线输出

`grouped_ray_caster.py` 保留真正传给 Warp 的连续输出张量，并从它们读取距离、几何索引和法线。环境数量及缓冲区缩小不再改变输出是否生效。

### 手柄任务保留旧模型适应的深度缺失模式

单独修正输出读取会改变旧策略的视觉输入。本次对照中，正确二次射线输出使双环境的旧策略也失稳。因此额外增加显式配置：

```python
GroupedRayCasterCfg.rejected_hit_behavior = "continue"  # 传感器默认值
GroupedRayCasterCfg.rejected_hit_behavior = "miss"      # 旧策略兼容模式
```

- `continue`：继续穿过过近或被过滤的命中，返回后续有效表面。
- `miss`：将被拒绝的初次命中直接视为未命中，保留其他正常命中；当前相机随后将未命中映射为最大深度，再执行原有裁剪、模糊、归一化。

手柄任务工厂新增 `legacy_depth=True`，默认把相机设为 `miss`，所以原命令直接生效，N=1 和 N=2 使用相同规则。可以在 Python 配置中调用 `instinct_g1_parkour_teleop_play_cfg(legacy_depth=False)`，切换到 `continue`。

`miss` 不是逐帧模拟旧 bug：旧实现仅在非连续切片时丢失输出，恰好满容量时仍会读回结果。兼容模式有意去掉这种偶然性，采用稳定的缺失规则。它没有冻结动作、增加隐藏环境、修改手柄命令或替换模型。

## 3. 回归测试

CPU 单元测试覆盖 N=1/2/4、容量用满后缩小再增大、不同环境活跃射线数量，以及兼容模式保留正常初次命中：

```bash
.venv/bin/python -m unittest discover -s tests/supermimic -p test_grouped_ray_outputs.py
```

两个测试通过。把旧输出处理临时注入测试进程后，N=2 和 N=4 均失败，证实测试能捕获原问题。

GPU 集成测试使用真实相机、物理仿真和该 run 导出的 ONNX，按 native viewer 的 `get_observations → policy → step` 顺序运行：

```bash
.venv/bin/python tests/supermimic/check_teleop_batch_parity.py \
  --onnx-dir logs/instinct_rl/g1_parkour_supermimic/2026-10-27_02-05-58_supermimic/exported \
  --steps 1000 --output /tmp/teleop_batch_fixed.json

.venv/bin/python tests/supermimic/check_teleop_batch_parity.py \
  --onnx-dir logs/instinct_rl/g1_parkour_supermimic/2026-10-27_02-05-58_supermimic/exported \
  --steps 1000 --seed 42 --random-reset --output /tmp/teleop_batch_random.json
```

测试固定 env 0 的平坦起点；第二条保留任务原有的随机初始位置、朝向和速度。仅关闭不影响策略观测的虚拟障碍奖励几何以加快启动。测试不使用物理手柄或 native 窗口。

实测结果（RTX 4090，每组 1,000 个控制步 / 20 秒）：

| 初始状态 | N | 重置次数 | 最大倾角 | 最大水平位移 | 最低根高度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 固定，seed=0 | 1 | 0 | 0.880° | 0.03166 m | 0.81353 m |
| 固定，seed=0 | 2 | 0 | 0.880° | 0.03160 m | 0.81353 m |
| 随机，seed=42 | 1 | 0 | 1.246° | 0.05639 m | 0.81235 m |
| 随机，seed=42 | 2 | 0 | 1.246° | 0.05656 m | 0.81235 m |

固定初态下 N=1 / N=2 的初始观测与初始动作最大绝对差均为 **0**。后续轨迹存在小幅差异，不声称整段物理轨迹逐位相同。

## 4. 后续训练注意事项

此次解决的是旧策略在不同环境数量下的视觉输入不一致，不代表上下台阶成功率已改善。

共享传感器的输出读取修正也会作用于默认 `continue` 的训练任务。新的训练应使用正确射线结果；评估和部署必须采用同一模式。直接恢复旧检查点训练时会有视觉分布变化，不能把此次修改当成完全等价的续训。需要兼容旧训练时，应显式把训练与播放相机同时设为 `miss`，并重新评估。

使用修复后 `continue` 训练的新策略时，应关闭手柄配置的 `legacy_depth`。本次未修改检查点、ONNX 权重、奖励系数或动力学参数。
