from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from mjlab.managers import RewardTermCfg, SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor
from mjlab.utils.lab_api.math import quat_apply_inverse
from mjlab.utils.lab_api.string import resolve_matching_names_values

from instinct_mj.envs.mdp.rewards.regularizations import (
    applied_torque_limits_by_ratio as _applied_torque_limits_by_ratio_general,
)
from instinct_mj.envs.mdp.rewards.regularizations import motors_power_square as _motors_power_square_general

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


def track_lin_vel_xy_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of reference linear velocity (x/y in body frame)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    lin_vel_error = torch.sum(
        torch.square(command[:, :2] - asset.data.root_link_lin_vel_b[:, :2]),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_exp(
    env: ManagerBasedRlEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward tracking of reference yaw angular velocity (body frame)."""
    asset: Entity = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    ang_vel_error = torch.square(command[:, 2] - asset.data.root_link_ang_vel_b[:, 2])
    return torch.exp(-ang_vel_error / std**2)


def heading_error(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
    """Compute heading command magnitude."""
    command = env.command_manager.get_command(command_name)
    return torch.abs(command[:, 2])


def dont_wait(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    v_cmd_min: float = 0.3,
    v_stall: float = 0.15,
    v_retreat: float = -0.15,
    v_eps: float = 0.05,
) -> torch.Tensor:
    """Penalize standing still / retreating when there is a forward command (smooth ladder)."""
    asset: Entity = env.scene[asset_cfg.name]
    lin_vel_cmd_x = env.command_manager.get_command(command_name)[:, 0]
    lin_vel_x = asset.data.root_link_lin_vel_b[:, 0]

    def soft_lt(v, x):                       # 1[v<x] 的可导版：带内线性，带外与硬阶梯相等
        return torch.clamp((x - v) / v_eps, 0.0, 1.0)

    hits = soft_lt(lin_vel_x, v_stall) + soft_lt(lin_vel_x, 0.0) + soft_lt(lin_vel_x, v_retreat)
    return (lin_vel_cmd_x > v_cmd_min) * hits


def stand_vel_penalty(
    env: ManagerBasedRlEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_threshold: float = 0.15,
    ang_threshold: float = 0.15,
    lin_vel_scale: float = 1.0,
    ang_vel_scale: float = 0.5,
) -> torch.Tensor:
    """Penalize residual root motion while the velocity command is (near) zero.

    Unlike :func:`stand_still`, which uses the joint deviation from the default pose, this
    term measures the actual root velocity, so it also works on stairs / rough terrain where
    a stable stand needs bent joints (``dof_error`` stays large there and would be penalized
    by the pose-based proxy).
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command(command_name)
    zero_cmd = (torch.norm(cmd[:, :2], dim=1) < lin_threshold) & (torch.abs(cmd[:, 2]) < ang_threshold)

    lin_speed = torch.norm(asset.data.root_link_lin_vel_b[:, :2], dim=1)
    ang_speed = torch.abs(asset.data.root_link_ang_vel_b[:, 2])
    return (lin_vel_scale * lin_speed + ang_vel_scale * ang_speed) * zero_cmd


def feet_air_time(
    env: ManagerBasedRlEnv,
    command_name: str,
    vel_threshold: float,
    sensor_name: str,
) -> torch.Tensor:
    """Reward long steps taken by the feet for bipeds.

    This function rewards the agent for taking steps up to a specified threshold
    and also keeping one foot at a time in the air.

    If the commands are small (i.e. the agent is not supposed to take a step),
    then the reward is zero.
    """
    contact_sensor: ContactSensor = env.scene[sensor_name]
    air_time = contact_sensor.data.current_air_time
    contact_time = contact_sensor.data.current_contact_time
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]

    # no reward for zero command
    cmd = env.command_manager.get_command(command_name)
    reward *= torch.logical_or(
        torch.norm(cmd[:, :2], dim=1) > vel_threshold,
        torch.abs(cmd[:, 2]) > vel_threshold,
    )
    return reward


def feet_slide(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    threshold: float = 1.0,
) -> torch.Tensor:
    """Penalize foot sliding speed while feet are in contact."""
    asset: Entity = env.scene[asset_cfg.name]
    sensor: ContactSensor = env.scene[sensor_name]

    in_contact = torch.max(torch.linalg.vector_norm(sensor.data.force_history, dim=-1), dim=2)[0] > threshold
    foot_vel_xy = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
    slip_speed = torch.norm(foot_vel_xy, dim=-1)
    return torch.sum(slip_speed * in_contact.float(), dim=1)


def ang_vel_xy_l2(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=1)


def joint_deviation_square(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    joint_error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(joint_error), dim=1)


def joint_deviation_l1(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: Entity = env.scene[asset_cfg.name]
    joint_error = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(joint_error), dim=1)


def link_orientation(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalize non-flat link orientation using L2 squared kernel."""
    asset: Entity = env.scene[asset_cfg.name]
    link_quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids[0], :]
    link_projected_gravity = quat_apply_inverse(link_quat, asset.data.gravity_vec_w)
    return torch.sum(torch.square(link_projected_gravity[:, :2]), dim=1)


def feet_orientation_contact(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    contact_force_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward feet being oriented vertically when in contact with the ground."""
    asset: Entity = env.scene[asset_cfg.name]
    contact_sensor: ContactSensor = env.scene[sensor_name]

    body_link_quat_w = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]
    num_envs, num_feet = body_link_quat_w.shape[:2]

    gravity_w = asset.data.gravity_vec_w.unsqueeze(1).expand(-1, num_feet, -1)
    projected_gravity = quat_apply_inverse(body_link_quat_w.reshape(-1, 4), gravity_w.reshape(-1, 3)).reshape(
        num_envs, num_feet, 3
    )
    orientation_error = torch.linalg.vector_norm(projected_gravity[:, :, :2], dim=-1)

    in_contact = (
        torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0]
        > contact_force_threshold
    )

    return torch.sum(orientation_error * in_contact.float(), dim=1)


def heading_align(
    env: ManagerBasedRlEnv,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    near_threshold: float = 0.4,
) -> torch.Tensor:
    """机身朝向与"目标点方向"的偏差：1 - cos(Δψ)，只在离目标还远时计费。

    与 heading_error 互补：后者是 |ω_cmd|，在 28.6° 就 clamp 饱和；
    本项在 30°~180° 之间继续单调增大。
    """
    asset: Entity = env.scene[asset_cfg.name]
    cmd_term = env.command_manager.get_term(command_name)
    vec = cmd_term.pos_command_w[:, :2] - asset.data.root_link_pos_w[:, :2]
    desired = torch.atan2(vec[:, 1], vec[:, 0])
    err = torch.remainder(desired - asset.data.heading_w + torch.pi, 2.0 * torch.pi) - torch.pi
    far = (torch.linalg.vector_norm(vec, dim=1) > near_threshold).float()
    # 2026 11 5
    cmd_xy = env.command_manager.get_command(command_name)[:, :2]
    on = (torch.linalg.vector_norm(cmd_xy, dim=1) > 0.15).float()
    return (1.0 - torch.cos(err)) * far * on
    # return (1.0 - torch.cos(err)) * far


def feet_at_plane(
    env: ManagerBasedRlEnv,
    contact_sensor_name: str,
    left_height_scanner_name: str,
    right_height_scanner_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    height_offset: float = 0.035,
    contact_force_threshold: float = 1.0,
) -> torch.Tensor:
    """Reward feet being at certain height above the ground plane."""
    asset: Entity = env.scene[asset_cfg.name]
    body_link_pos_w = asset.data.body_link_pos_w

    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    is_contact = (
        torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0]
        > contact_force_threshold
    )

    left_sensor: RayCastSensor = env.scene[left_height_scanner_name]
    right_sensor: RayCastSensor = env.scene[right_height_scanner_name]
    left_hit_z = left_sensor.data.hit_pos_w[..., 2]
    right_hit_z = right_sensor.data.hit_pos_w[..., 2]
    left_hit_z = torch.where(left_sensor.data.distances < 0.0, 0.0, left_hit_z)
    right_hit_z = torch.where(right_sensor.data.distances < 0.0, 0.0, right_hit_z)

    left_height = body_link_pos_w[:, asset_cfg.body_ids[0], 2].unsqueeze(-1)
    right_height = body_link_pos_w[:, asset_cfg.body_ids[1], 2].unsqueeze(-1)

    left_contact = is_contact[:, 0:1].float()
    right_contact = is_contact[:, 1:2].float()

    left_reward = torch.clamp(left_height - left_hit_z - height_offset, min=0.0, max=0.3) * left_contact
    right_reward = torch.clamp(right_height - right_hit_z - height_offset, min=0.0, max=0.3) * right_contact
    return torch.sum(left_reward, dim=-1) + torch.sum(right_reward, dim=-1)


def feet_close_xy_gauss(
    env: ManagerBasedRlEnv,
    threshold: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    std: float = 0.1,
) -> torch.Tensor:
    """Penalize when feet are too close together in the y distance."""
    asset: Entity = env.scene[asset_cfg.name]
    body_link_pos_w = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]

    left_foot_xy = body_link_pos_w[:, 0, :2]
    right_foot_xy = body_link_pos_w[:, 1, :2]
    heading_w = asset.data.heading_w

    cos_heading = torch.cos(heading_w)
    sin_heading = torch.sin(heading_w)

    left_y = -sin_heading * left_foot_xy[:, 0] + cos_heading * left_foot_xy[:, 1]
    right_y = -sin_heading * right_foot_xy[:, 0] + cos_heading * right_foot_xy[:, 1]
    feet_distance_y = torch.abs(left_y - right_y)

    return torch.exp(-torch.clamp(threshold - feet_distance_y, min=0.0) / std**2) - 1


def foot_x_weights(pattern: torch.Tensor, mode: str, weight_min: float) -> torch.Tensor:
    """Per-point weights along the foot's local x (heel -> toe), (P,) in [weight_min, 1].

    ``toe``: toe-heavy for up-stairs (the toe leads into the step and hits the riser edge first);
    ``heel``: heel-heavy for down-stairs (the heel drops first); ``mid``: mid-foot-heavy.
    """
    if mode == "none":
        return torch.ones(pattern.shape[0], device=pattern.device, dtype=pattern.dtype)
    x = pattern[:, 0]
    x_frac = ((x - x.min()) / (x.max() - x.min() + 1e-8)).clamp(0.0, 1.0)
    span = 1.0 - float(weight_min)
    if mode == "toe":
        w = weight_min + span * x_frac
    elif mode == "heel":
        w = 1.0 - span * x_frac
    elif mode == "mid":
        w = weight_min + span * (1.0 - (2.0 * x_frac - 1.0).abs())
    else:
        raise ValueError(f"unknown foot weight mode: {mode}")
    return w


def volume_points_penetration(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    tolerance: float = 0.0,
    weight_mode: str = "none",
    weight_min: float = 0.2,
) -> torch.Tensor:
    """Penalize leg volume-point penetration into the virtual edge obstacles, weighted by point velocity.

    With ``weight_mode`` != "none" the per-foot points are additionally weighted along the foot's local x
    (see :func:`foot_x_weights`): up-stairs toe-heavy, down-stairs heel-heavy, otherwise mid-foot-heavy.
    """
    sensor = env.scene.sensors[sensor_name]
    penetration = sensor.data.penetration_offset
    points_vel = sensor.data.points_vel_w
    num_envs = env.num_envs
    num_bodies, num_points = penetration.shape[1], penetration.shape[2]

    penetration_depth = torch.linalg.vector_norm(penetration.reshape(num_envs, -1, 3), dim=-1)
    in_obstacle = (penetration_depth > tolerance).float()
    points_vel_norm = torch.linalg.vector_norm(points_vel.reshape(num_envs, -1, 3), dim=-1)
    velocity_times_penetration = in_obstacle * (points_vel_norm + 1e-6) * penetration_depth
    if weight_mode != "none":
        w = foot_x_weights(sensor._volume_points_pattern, weight_mode, weight_min)
        velocity_times_penetration = (
            velocity_times_penetration.view(num_envs, num_bodies, num_points) * w.unsqueeze(0).unsqueeze(0)
        ).reshape(num_envs, -1)
    return torch.sum(velocity_times_penetration, dim=-1)


def toe_in_penalty(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", joint_names=("left_hip_yaw_joint", "right_hip_yaw_joint")
    ),
) -> torch.Tensor:
    """Penalize only the toe-in direction of the hip yaw (G1 signs: left<0 and right>0 are toe-in).

    One-sided and linear (L1): normal toe-out is free, any crossing of the feet is charged in degrees of
    yaw. A sideways foot placement forces one leg to cross, so this catches lateral stepping in both
    directions (Adapted from robolab's ``rpo_thigh_yaw_joint_sign_penalty``).
    """
    asset: Entity = env.scene[asset_cfg.name]
    ids = list(asset_cfg.joint_ids)
    assert [asset.joint_names[i] for i in ids] == ["left_hip_yaw_joint", "right_hip_yaw_joint"], (
        "toe_in_penalty expects joint order (left, right)"
    )
    q = asset.data.joint_pos[:, ids]
    return torch.clamp(-q[:, 0], min=0.0) + torch.clamp(q[:, 1], min=0.0)


def motors_power_square(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    normalize_by_stiffness: bool = True,
    normalize_by_num_joints: bool = False,
) -> torch.Tensor:
    return _motors_power_square_general(
        env=env,
        asset_cfg=asset_cfg,
        normalize_by_stiffness=normalize_by_stiffness,
        normalize_by_num_joints=normalize_by_num_joints,
    )


def applied_torque_limits_by_ratio(
    env: ManagerBasedRlEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    limit_ratio: float = 0.8,
) -> torch.Tensor:
    """Penalize when the applied torque exceeds a ratio of torque limits."""
    return _applied_torque_limits_by_ratio_general(
        env=env,
        asset_cfg=asset_cfg,
        limit_ratio=limit_ratio,
    )

class impact_velocity:
    """落地冲击：|v_z|² 在接触时刻计费。

    环境侧用【上一步】的足端速度——落地那一步速度已被接触求解器抹平。
    解析侧（想象）同样使用 S0 的上一步速度（对齐报告 §3.2：此前用 S1 速度，
    即使 WM 完美预测也会在落地步差 -0.025）。两侧都是"撞前速度的离散近似"。
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        self.prev_vz: torch.Tensor | None = None
        
    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        """被重置的环境清空上一帧足速，避免用旧回合的速度产生虚假冲击惩罚。"""
        if self.prev_vz is None:
            return
        if env_ids is None:
            env_ids = slice(None)
        self.prev_vz[env_ids] = 0.0

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        sensor_name: str,
        asset_cfg: SceneEntityCfg = SceneEntityCfg(
            "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
        ),
        force_threshold: float = 1.0,
        vz_deadband: float = 0.35,
    ) -> torch.Tensor:
        asset: Entity = env.scene[asset_cfg.name]
        sensor: ContactSensor = env.scene[sensor_name]

        vz = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]          # (B,2) 本步
        if self.prev_vz is None or self.prev_vz.shape != vz.shape:
            self.prev_vz = torch.zeros_like(vz)

        contact = (
            torch.linalg.vector_norm(sensor.data.force_history, dim=-1).max(dim=2)[0] > force_threshold
        ).float()                                                              # (B,2)

        # Deadband: only the part of the impact speed above `vz_deadband` is charged. A needed foot lift
        # (climbing a step) otherwise lands fast by construction and the term suppresses stepping.
        vz_excess = (self.prev_vz.clamp(max=0.0).abs() - vz_deadband).clamp(min=0.0)
        out = (vz_excess.square() * contact).sum(-1)
        self.prev_vz = vz.detach().clone()                                     # 给下一帧用
        return out
    
    
class joint_vel_limits:
    """Penalize joints exceeding their soft velocity limits.

    The source limits come from URDF metadata that has no MJCF field. Resolve
    the configured name-to-limit mapping once, following mjlab's native
    class-based reward-term pattern.
    """

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
        asset: Entity = env.scene[cfg.params["asset_cfg"].name]
        _, joint_names = asset.find_joints(cfg.params["asset_cfg"].joint_names)
        _, _, velocity_limits = resolve_matching_names_values(
            data=cfg.params["velocity_limits"],
            list_of_strings=joint_names,
        )
        self.velocity_limits = torch.tensor(velocity_limits, device=env.device, dtype=torch.float32)

    def __call__(
        self,
        env: ManagerBasedRlEnv,
        soft_ratio: float,
        velocity_limits: dict[str, float],
        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ) -> torch.Tensor:
        del velocity_limits  # Resolved once in __init__.
        asset: Entity = env.scene[asset_cfg.name]
        out_of_limits = torch.abs(asset.data.joint_vel[:, asset_cfg.joint_ids]) - self.velocity_limits * soft_ratio
        return torch.sum(torch.clamp(out_of_limits, min=0.0, max=1.0), dim=1)


def undesired_contacts(
    env: ManagerBasedRlEnv,
    sensor_name: str,
    threshold: float,
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene[sensor_name]
    is_contact = torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0] > threshold
    return torch.sum(is_contact.float(), dim=1)
