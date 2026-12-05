# Parkour Task

## Basic Usage Guidelines

### Parkour Task

**Task IDs:**
- `Instinct-Parkour-Target-Amp-G1-v0` (train)
- `Instinct-Parkour-Target-Amp-G1-Play-v0` (play)
- `Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0` (play only: Xbox sticks instead of navigate-to-point, robot-following camera)

1. Go to `config/g1/g1_parkour_target_amp_cfg.py` and set the `path` and `filtered_motion_selection_filepath` in `AmassMotionCfg` to the reference motion you want to use.

   ```python
   path: str = os.path.expanduser("~/your/path/to/parkour_motion_reference")
   filtered_motion_selection_filepath: str | None = os.path.join(
       path,
       "parkour_motion_without_run.yaml",
   )
   ```

   Keep the selected motion `.npz` files and the selection `.yaml` aligned with the same dataset root unless you intentionally split them.

2. Train the policy:
```bash
instinct-train Instinct-Parkour-Target-Amp-G1-v0
```

3. Play trained policy (`--load-run` must be provided, absolute path is recommended, or use `--agent random` to visualize an untrained policy):

```bash
instinct-play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name>
```

4. Export trained policy (`--load-run` must be provided, absolute path is recommended):

```bash
instinct-play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name> --export-onnx True
```

5. Use the exported ONNX policy for play:

```bash
instinct-play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name> --use-onnx True
```

6. Xbox gamepad teleop (optional; no extra Python deps, reads `/dev/input/js0`):

```bash
instinct-play Instinct-Parkour-Target-Amp-G1-Play-v0 --load-run <run_name> --use-onnx True --gamepad True --viewer viser
```

| Control | Effect |
|---|---|
| left stick Y | vx (forward / backward) |
| left stick X | vy (strafe) |
| right stick X | yaw rate |
| hold A | emergency stop (zero command) |
| press X | reset env |
| press B | toggle pause |

Calibrate the mapping (live axis/button readout) with:
`python -m instinct_mj.utils.xbox_controller`. Tuning flags: `--gamepad-device`, `--gamepad-max-lin-x`, `--gamepad-max-lin-y`, `--gamepad-max-yaw`. Note all bool flags need an explicit value (`--gamepad True`, not `--gamepad`).

7. Teleop play task (sticks instead of navigate-to-point, camera follows the robot):

```bash
instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file <run>/model_<it>.pt --num-envs 1 --use-onnx True \
  --gamepad True --viewer native
```

`Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0` is a play-only task built for a human operator.

- **Why a separate task.** The stock play task publishes `base_velocity` from `PoseVelocityCommand`, which steers the
  robot towards a target point sampled on the terrain. A stick command written into that buffer is recomputed from the
  pose error on the next `command_manager.compute()`, so the robot keeps walking to the sampled point. The teleop task
  swaps in `TeleopVelocityCommand` (`mdp/commands/teleop_velocity_command.py`), which the Xbox controller drives through
  `set_teleop_command` and which re-publishes the sticks after every `compute()`; without an operator the command is 0.
- **Command ranges.** Left stick Y -> vx (`0 .. 1.0` m/s, forward only, because training used
  `only_positive_lin_vel_x`), right stick X -> yaw rate (`±1.0` rad/s). Left stick X -> vy is clamped to 0 by default
  because training always sampled `lin_vel_y = 0`; widen
  `ranges=TeleopVelocityCommandCfg.Ranges(lin_vel_y=(-0.4, 0.4), ...)` in `config/g1/g1_parkour_teleop_play_cfg.py`
  to experiment with (out-of-distribution) strafing.
- **Speed floor.** Training only sampled `0.45 .. 1.0` m/s forward, so a nearly centred stick (e.g. 0.1 m/s) is out of
  distribution and the robot stumbles. `min_lin_x=0.45` lifts any non-zero forward stick to at least 0.45 m/s; set it to
  0.0 for a linear stick mapping.
- **Smoothing.** The published command is rate limited (`max_lin_accel=3.0` m/s², `max_ang_accel=6.0` rad/s²) and
  dead-banded (`stand_deadband=0.05`) so it stays close to the smooth target-tracking commands the policy saw in
  training. Set either accel to `None` for instant stick response.
- **Camera.** `OriginType.ASSET_ROOT` tracking of the `robot` entity (distance 4 m, elevation -15°, azimuth 180° = behind
  a robot facing +x), so the robot stays centered while you drive. Pass `camera_body="torso_link"` to
  `instinct_g1_parkour_teleop_play_cfg(...)` for a body-locked (`ASSET_BODY`) view.
- **Episodes.** `episode_length_s` defaults to 1e6, i.e. no time-out; press X on the pad to reset the robot.
- **Stability: fixed root cause (walls).** Earlier diagnostics (300 steps = 6 s, 128 envs: 29 resets, 28/128 robots fell) traced the falls to the play terrain removing the 5 m border walls that the training config uses on ~76 % of cells (`wall_prob=0.3` per side). The policy's only visual observation is an 8-frame depth stack (2.5 m range), which is out-of-distribution without the walls, and `terrain_out_of_bounds` only bounds the whole map — so without walls a robot also walks out of its own difficulty cell into stairs/gaps/slope cells and falls. The play terrain now keeps the training walls (`ROUGH_TERRAINS_CFG_PLAY`), which fixes the issue: teleop with a constant `vx=0.8` for 900 steps (18 s) on seeds 7 and 0 (both `model_100000.pt` and `model_40000.pt`) now has **0 falls / 0 resets** (previously 1-8 falls per 300 steps). Tested and *not* the cause: observation noise, open-loop heading, command speed (0.45 vs 0.8), friction randomization, env count, and the terrain grid layout.
- **Single-env jitter: fixed (BVH batch-1 raycast).** `--num-envs 1` used to make the robot visibly jitter while
  `--num-envs > 1` was smooth. Root cause: the depth camera's `min_distance` rejection re-casts the rejected rays through
  `mujoco-warp`'s BVH-accelerated `rays()`; with exactly one world the BVH has a single group and
  `wp.bvh_get_group_root` returns a root that makes this secondary raycast traverse differently than for N>=2
  (multi-group BVH), so the depth image differs (N=1 gets extra near-field hits, miss count 798 vs 890) and the policy
  sees out-of-distribution input -> high-frequency action jitter. `grouped_ray_caster.py::_raycast_active_rays` now
  queries from the BVH root (0) when `num_envs == 1`, matching the N>=2 behavior: verified depth diff = 0 vs N=128, and
  a 900-step teleop at `vx=0.8` on seeds 0 and 7 has 0 falls / 0 resets with the same per-step action jitter as 128 envs.
- **Practical tips.** Keep `max_lin_x` <= 0.8, avoid large yaw with `vx = 0` (in-place spinning was never trained), and `--no-obs-noise True` to remove the per-step proprio/depth noise for a smoother view. The border walls at ~±3 m are part of the trained visual distribution — do not remove them (see the note in `parkour_env_cfg.py`).
- **Multi-env.** Only `env_idx = 0` is driven by the sticks; with `--num-envs > 1` the other robots just stand still.
- Forgetting `--gamepad True` prints a warning, because the policy would then only ever observe a zero command.

## Onboard Joint Order

If you deploy the exported ONNX policy in `instinct_onboard`, make sure `instinct_onboard/instinct_onboard/robot_cfgs.py` uses the `InstinctMJ` MuJoCo joint order instead of the older InstinctLab-style shoulder-first order.

Current `instinct_onboard` `sim_joint_names` order is shoulder-first:

```python
[
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "waist_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]
```

`InstinctMJ` G1 MJCF order is:

```python
[
    "waist_pitch_joint",
    "waist_roll_joint",
    "waist_yaw_joint",
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
```

When switching `instinct_onboard` to the `InstinctMJ` order, update the following in `instinct_onboard/instinct_onboard/robot_cfgs.py` together:

1. Replace `sim_joint_names` with the `InstinctMJ` order above.
2. Recompute `joint_map` from `real_joint_names` using the same order:

```python
joint_map = [real_joint_names.index(name) for name in sim_joint_names]
```

3. Reorder every array that is documented as "in simulation order" to match the new `sim_joint_names`, especially `joint_signs`, `joint_limits_high`, `joint_limits_low`, and `torque_limits`.

You can safely generate those arrays by name instead of editing indices by hand:

```python
old_sim_joint_names = [
    "left_shoulder_pitch_joint",
    "right_shoulder_pitch_joint",
    "waist_pitch_joint",
    "left_shoulder_roll_joint",
    "right_shoulder_roll_joint",
    "waist_roll_joint",
    "left_shoulder_yaw_joint",
    "right_shoulder_yaw_joint",
    "waist_yaw_joint",
    "left_elbow_joint",
    "right_elbow_joint",
    "left_hip_pitch_joint",
    "right_hip_pitch_joint",
    "left_wrist_roll_joint",
    "right_wrist_roll_joint",
    "left_hip_roll_joint",
    "right_hip_roll_joint",
    "left_wrist_pitch_joint",
    "right_wrist_pitch_joint",
    "left_hip_yaw_joint",
    "right_hip_yaw_joint",
    "left_wrist_yaw_joint",
    "right_wrist_yaw_joint",
    "left_knee_joint",
    "right_knee_joint",
    "left_ankle_pitch_joint",
    "right_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_ankle_roll_joint",
]

def reorder_from_old(values, sim_joint_names):
    by_name = {name: values[i] for i, name in enumerate(old_sim_joint_names)}
    return [by_name[name] for name in sim_joint_names]
```

This matters because `instinct_onboard/instinct_onboard/agents/base.py` and `instinct_onboard/instinct_onboard/agents/parkour_agent.py` both parse observation and action tensors by iterating `sim_joint_names`. If the onboard order stays on the old InstinctLab convention while the exported `InstinctMJ` config/ONNX uses MJ order, joint observations, action offsets, action scales, and zero-action masks will all be misaligned.

## Common Options

- `--num-envs`: Number of parallel environments (default varies by task)
- `--load-run`: Run name to load checkpoint from for playing
- `--video`: Record training/playback videos
- `--export-onnx`: Export the trained model to ONNX format for onboard deployment during playing
- `--use-onnx`: Use the ONNX model for inference during playing
