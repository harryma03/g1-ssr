"""Gamepad-driven velocity command used by the parkour teleop play task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from .pose_velocity_command import PoseVelocityCommand

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.viewer.debug_visualizer import DebugVisualizer

    from .commands_cfg import TeleopVelocityCommandCfg


class TeleopVelocityCommand(PoseVelocityCommand):
    """``PoseVelocityCommand`` whose velocity output is driven by a human operator.

    The trained parkour policy only observes the 3-dim body-frame velocity command.
    The stock play task derives that command by steering towards a sampled target
    point; this term replaces the steering with the Xbox sticks while keeping every
    buffer/attribute of its parent, so the observation and reward terms that
    reference ``base_velocity`` (and the SuperMimic runner, which reads the term's
    ``cfg``) keep working unchanged.

    Control flow:

    1. ``XboxController.apply_to_env`` calls :meth:`set_teleop_command` from the
       viewer's observation hook, i.e. once per tick, right before ``env.step()``.
    2. ``command_manager.compute()`` runs ``_update_command`` during the step. Envs
       that received a stick command are left untouched (so the sticks win over the
       pose steering); every other env is commanded to stand still.
    3. ``max_lin_accel`` / ``max_ang_accel`` ramp the published command towards the
       sticks instead of jumping, keeping it close to the smooth target-tracking
       commands the policy saw during training.
    """

    cfg: TeleopVelocityCommandCfg
    """Configuration for the gamepad teleop command generator."""

    def __init__(self, cfg: TeleopVelocityCommandCfg, env: ManagerBasedRlEnv):
        """Initialize the teleop command generator.

        Args:
            cfg: The configuration parameters for the command generator.
            env: The environment object.
        """
        super().__init__(cfg, env)
        # Raw sticks (already clamped to the configurable ranges by
        # ``set_teleop_command``), in body frame: (vx, vy, yaw rate).
        self.teleop_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        # Envs that have an operator attached this episode.
        self.teleop_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def __str__(self) -> str:
        msg = "TeleopVelocityCommand:\n"
        msg += f"\tCommand dimension: {tuple(self.command.shape[1:])}\n"
        msg += f"\tOperator envs: {int(self.teleop_active.sum())}/{self.num_envs}"
        return msg

    # ------------------------------------------------------------- operator API --

    def set_teleop_command(self, env_idx: int, vx: float, vy: float, yaw_rate: float) -> None:
        """Publish a body-frame ``(vx, vy, yaw_rate)`` command for ``env_idx``.

        The values are clamped to ``cfg.ranges`` (so a stick can never ask for a
        command outside what the policy was trained on) and dead-banded by
        ``cfg.stand_deadband``.
        """
        if not 0 <= env_idx < self.num_envs:
            raise IndexError(f"env_idx {env_idx} out of range for {self.num_envs} envs")

        vx = float(np.clip(vx, *self.cfg.ranges.lin_vel_x))
        vy = float(np.clip(vy, *self.cfg.ranges.lin_vel_y))
        yaw_rate = float(np.clip(yaw_rate, *self.cfg.ranges.ang_vel_z))

        band = self.cfg.stand_deadband
        vx = 0.0 if abs(vx) < band else vx
        vy = 0.0 if abs(vy) < band else vy
        yaw_rate = 0.0 if abs(yaw_rate) < band else yaw_rate

        # Training only covered 0.45-1.0 m/s forward; a nearly-centred stick would
        # otherwise command a speed the policy never saw (and tends to stumble on).
        if vx != 0.0 and (vx > 0.0 or not self.cfg.allow_backward):
            vx = float(np.clip(max(vx, self.cfg.min_lin_x), *self.cfg.ranges.lin_vel_x))

        self.teleop_command_b[env_idx, 0] = vx
        self.teleop_command_b[env_idx, 1] = vy
        self.teleop_command_b[env_idx, 2] = yaw_rate
        self.teleop_active[env_idx] = True

    def clear_teleop_command(self, env_idx: int) -> None:
        """Detach the operator from ``env_idx`` (the env then stands still)."""
        if not 0 <= env_idx < self.num_envs:
            return
        self.teleop_command_b[env_idx] = 0.0
        self.teleop_active[env_idx] = False
        self.vel_command_b[env_idx] = 0.0

    # ------------------------------------------------------------ command term ---

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        """Start every reset episode without a stale stick command."""
        super()._resample_command(env_ids)
        self.teleop_command_b[env_ids] = 0.0
        self.teleop_active[env_ids] = False
        self.vel_command_b[env_ids] = 0.0

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        """Publish the sticks for operator envs; zero every other env."""
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device)
        else:
            ids = env_ids

        active = self.teleop_active[ids]
        inactive_ids = ids[~active]
        if len(inactive_ids) > 0:
            self.vel_command_b[inactive_ids] = 0.0
        if not bool(active.any()):
            return

        active_ids = ids[active]
        target = self.teleop_command_b[active_ids]
        current = self.vel_command_b[active_ids]
        dt = float(self._env.step_dt)

        if self.cfg.max_lin_accel is None:
            current[:, :2] = target[:, :2]
        else:
            max_delta = self.cfg.max_lin_accel * dt
            current[:, :2] += torch.clamp(
                target[:, :2] - current[:, :2], -max_delta, max_delta
            )
        if self.cfg.max_ang_accel is None:
            current[:, 2] = target[:, 2]
        else:
            max_delta = self.cfg.max_ang_accel * dt
            current[:, 2] += torch.clamp(
                target[:, 2] - current[:, 2], -max_delta, max_delta
            )

        self.vel_command_b[active_ids] = current

    # ----------------------------------------------------------- debug visuals ---

    def _debug_vis_impl(self, visualizer: DebugVisualizer) -> None:
        """Draw the operator's commanded velocity (green) for every teleop env."""
        env_ids = self.teleop_active.nonzero(as_tuple=False).flatten()
        if len(env_ids) == 0:
            return

        pos_w = self.robot.data.root_link_pos_w[env_ids].cpu().numpy()
        quat_w = self.robot.data.root_link_quat_w[env_ids].cpu().numpy()
        cmd_b = self.vel_command_b[env_ids].cpu().numpy()
        arrow_z_offset = 0.5
        arrow_scale = 0.5

        for i, env_idx in enumerate(env_ids.tolist()):
            quat = quat_w[i]
            yaw = np.arctan2(
                2.0 * (quat[0] * quat[3] + quat[1] * quat[2]),
                1.0 - 2.0 * (quat[2] ** 2 + quat[3] ** 2),
            )
            cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
            vel_w = np.array(
                [
                    cos_yaw * cmd_b[i, 0] - sin_yaw * cmd_b[i, 1],
                    sin_yaw * cmd_b[i, 0] + cos_yaw * cmd_b[i, 1],
                    0.0,
                ]
            )

            start = pos_w[i].copy()
            start[2] += arrow_z_offset
            visualizer.add_arrow(
                start=start,
                end=start + vel_w * arrow_scale,
                color=(0.1, 1.0, 0.1, 0.8),  # Bright green
                width=0.02,
                label=f"teleop_cmd_{env_idx}",
            )
