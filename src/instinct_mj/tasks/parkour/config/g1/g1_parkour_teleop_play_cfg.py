"""Gamepad teleop play config for the G1 parkour SuperMimic policy.

The trained policy only observes a 3-dim body-frame velocity command
(``velocity_commands``). The stock play task produces that command by steering
towards a target point sampled on the terrain (``PoseVelocityCommand``), which fights
a human operator: whatever the sticks write is recomputed from the pose error on the
next step, so the robot keeps driving to the sampled goal instead.

This module builds the same play environment with two changes:

* ``base_velocity`` becomes a :class:`TeleopVelocityCommandCfg`, i.e. the Xbox sticks
  publish ``(vx, vy, yaw_rate)`` directly (optionally rate-limited), with no target
  point involved.
* the viewer camera follows the robot (``OriginType.ASSET_ROOT``) instead of a fixed
  world view, so the robot stays centered while it walks around the terrain. Pass
  ``camera_body`` for a camera locked to one body instead (``ASSET_BODY``).

Registered as ``Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0``.
"""

from __future__ import annotations


def instinct_g1_parkour_teleop_play_cfg(
    *,
    max_lin_x: float = 1.0,
    max_lin_y: float = 0.0,
    max_yaw: float = 1.0,
    num_envs: int = 1,
    episode_length_s: float = 1.0e6,
    camera_distance: float = 4.0,
    camera_elevation: float = -15.0,
    camera_azimuth: float = 180.0,
    camera_body: str | None = None,
    legacy_depth: bool = False,
    shoe: bool = True,
):
    """Build the parkour play environment driven by an Xbox controller.

    Args:
      max_lin_x: Maximum forward velocity command (m/s). Training sampled 0.45-1.0
        m/s with ``only_positive_lin_vel_x``, so negative values are not supported.
      max_lin_y: Maximum lateral velocity command (m/s). Training always sampled
        ``lin_vel_y == 0``; keep 0 for in-distribution walking, widen (e.g. 0.4) to
        experiment with strafing.
      max_yaw: Maximum yaw-rate command (rad/s).
      num_envs: Number of parallel envs. Only ``env_idx == 0`` is driven by the
        sticks, the others stand still.
      episode_length_s: Episode length. Defaults to effectively "never time out" so
        you can keep driving; press X on the pad to reset the robot.
      camera_distance: Tracking camera distance to the robot (m).
      camera_elevation: Tracking camera elevation (deg, negative looks down).
      camera_azimuth: Tracking camera azimuth (deg, 180 = behind a robot facing +x).
      camera_body: If set, track this body instead of the robot root
        (e.g. ``"torso_link"`` for a chest-mounted view).
      legacy_depth: Report near/self-occluded depth hits as misses
        (``rejected_hit_behavior="miss"``) instead of continuing the ray from the hit
        point (``"continue"``). The pre-2026-10-28 ray caster had no such switch and
        always continued the ray (up to ``mesh_filter_max_hops``), which is what the
        existing SuperMimic checkpoints were trained and previously played with --
        so keep this ``False`` for them. Only enable it for policies explicitly
        trained with the miss convention.

    Returns:
      A ``G1ParkourAmpEnvCfg`` configured for gamepad teleop play.
    """
    from mjlab.viewer.viewer_config import ViewerConfig

    from instinct_mj.tasks.parkour.config.g1.g1_parkour_target_amp_cfg import (
        instinct_g1_parkour_amp_final_cfg,
    )
    from instinct_mj.tasks.parkour.mdp.commands import TeleopVelocityCommandCfg

    # Same play env (terrain, robot, observations, ONNX-compatible obs format) ...
    # ``shoe`` must match the geometry the checkpoint was TRAINED with. The v50 policy was trained
    # without the 2.3 cm shoe lift, so playing it on the shoe robot made it nearly unable to walk
    # (2026-11-18). The stairs teleop wrapper passes shoe=False.
    cfg = instinct_g1_parkour_amp_final_cfg(play=True, shoe=shoe)

    # Teleop should respond to the operator, not the training event that injects
    # random base velocities every 2-4 seconds, even under a zero command.
    # Observation-noise switches do not disable this physical disturbance.
    cfg.events.pop("push_robot", None)

    # The 2026-10-27 SuperMimic policy learned the old batched camera's missing
    # secondary-hit pattern. Make that convention explicit and batch-independent
    # for playback; do not alter the sensor default used for new training.
    camera_cfg = next(sensor for sensor in cfg.scene.sensors if sensor.name == "camera")
    camera_cfg.rejected_hit_behavior = "miss" if legacy_depth else "continue"

    # ... with the navigate-to-point command replaced by the gamepad sticks.
    cfg.commands = {
        "base_velocity": TeleopVelocityCommandCfg(
            entity_name="robot",
            # The operator owns the command for the whole episode; the pose-target
            # resampling of the parent term is never used here.
            resampling_time_range=(1.0e6, 1.0e6),
            debug_vis=True,
            velocity_control_stiffness=2.0,
            heading_control_stiffness=2.0,
            rel_standing_envs=0.0,
            ranges=TeleopVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, max_lin_x),
                lin_vel_y=(-abs(max_lin_y), abs(max_lin_y)),
                ang_vel_z=(-max_yaw, max_yaw),
            ),
            only_positive_lin_vel_x=True,
            lin_vel_threshold=0.0,
            ang_vel_threshold=0.0,
            target_dis_threshold=0.4,
            random_velocity_terrain=None,
            velocity_ranges=None,
            patch_vis=False,
        ),
    }

    # Teleop is a single-robot sandbox: env 0 is driven, extra envs just stand there.
    cfg.scene.num_envs = num_envs
    cfg.episode_length_s = episode_length_s

    # Camera follows the robot instead of looking at a fixed world point.
    origin_type = (
        ViewerConfig.OriginType.ASSET_BODY
        if camera_body is not None
        else ViewerConfig.OriginType.ASSET_ROOT
    )
    cfg.viewer = ViewerConfig(
        origin_type=origin_type,
        entity_name="robot",
        body_name=camera_body,
        distance=camera_distance,
        elevation=camera_elevation,
        azimuth=camera_azimuth,
        lookat=(0.0, 0.0, 0.0),
    )
    return cfg
