"""Analytic (differentiable) task heads of the parkour task (``Instinct-Parkour-Target-Amp-G1-v0``) for SuperMimic.

Everything the imagination needs that is not learned: the velocity command derived from the target, the policy / AMP
observations in EXACTLY the env's format, the reward terms of the ``rewards`` group, the terminations and the critic
features, all as torch functions of the floating-base state. All constants (weights, thresholds, gains, limits, command
settings) are read once from the live env in ``__init__``.

Conventions (see ``sim.py`` for the layouts of the command parameters ``cmd``, the contacts and the feet timers):

- ``S = (p, R, v, w, q, qd)``: root (``pelvis``) position (B, 3), rotation matrix (B, 3, 3), world linear velocity of the
  root-frame origin (B, 3), world angular velocity (B, 3), joint positions (B, 29) and velocities (B, 29), joint order of
  the robot entity.
- ``cmd``: (B, CMD_DIM) command parameters. ``contact``: (B, NUM_CONTACTS) indicators or probabilities.
- Rewards are the env's per-step rewards: weight * term * dt (``scale_rewards_by_dt``).
- All functions are traced by ``torch.compile``: no host syncs, no data-dependent shapes (except
  ``volume_points_penetration``, which runs the env's warp kernel and is excluded from compilation).
"""

from __future__ import annotations

import inspect

import mujoco
import torch
from mjlab.utils.lab_api.math import wrap_to_pi
from mjlab.utils.lab_api.string import resolve_matching_names_values

from ..kinematics import G1Kinematics
from ..mdp import INV_DIM, invariant_features
from ..rotations import mv, yaw_mat
from ..sim import HEIGHT_SCANNER_MAX_DISTANCE, HEIGHT_SCANNER_RESOLUTION, HEIGHT_SCANNER_SIZE
from ..terrain import HeightScanner, load_or_build_heightmap
from .sim import CMD_MAX, CMD_ORIGIN, CMD_RANDOM, CMD_RANDOM_VEL, CMD_STANDING, CMD_TARGET

NUM_J = 29
HIST = 8  # history length of the proprioceptive policy terms
AMP_HIST = 10  # history length of the amp_policy terms
PROPRIO_DIM = 96  # one frame: base_ang_vel 3, projected_gravity 3, velocity_commands 3, joint_pos 29, joint_vel 29, actions 29
AMP_FRAME_DIM = 67  # one frame: projected_gravity 3, joint_pos_rel 29, joint_vel 29, base_lin_vel 3, base_ang_vel 3
DEPTH_SHAPE = (8, 18, 32)  # policy depth_image term: 8 frames of the processed depth camera
XI_DIM = NUM_J + 1  # normalized context: actuation delay of every joint (``sim.actuator_lags``), friction (``sim.friction``)

TRACKED = ["pelvis", "left_ankle_roll_link", "right_ankle_roll_link"]
K_PELVIS, K_LEFT, K_RIGHT = 0, 1, 2
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# one frame of the policy group: (start, end) of every term, in the env's term order
PROPRIO_TERMS = {"base_ang_vel": (0, 3), "projected_gravity": (3, 6), "velocity_commands": (6, 9), "joint_pos": (9, 38),
                 "joint_vel": (38, 67), "actions": (67, 96)}  # fmt: skip
AMP_TERMS = {"projected_gravity": (0, 3), "joint_pos_rel": (3, 32), "joint_vel": (32, 61), "base_lin_vel": (61, 64),
             "base_ang_vel": (64, 67)}  # fmt: skip


def _norm(x: torch.Tensor) -> torch.Tensor:
    """Euclidean norm over the last dim with a finite gradient at 0 (bias <= 1e-6)."""
    return torch.sqrt((x * x).sum(-1) + 1e-12)


class ParkourMDP:
    def __init__(self, env, kin: G1Kinematics, scanner: HeightScanner, device: str, agent_cfg=None):
        """``kin`` tracks (at least) ``pelvis``, ``left_ankle_roll_link`` and ``right_ankle_roll_link``; ``scanner`` is the
        terrain heightmap (``scan`` / ``ground_height``). Reads every constant from ``env`` (the unwrapped env).

        ``agent_cfg`` (the runner cfg dict) carries the analytic-only terms that have no env counterpart,
        currently ``swing_clearance`` (see :func:`swing_clearance_params`)."""
        self.kin, self.scanner, self.device = kin, scanner, device
        self._agent_cfg = agent_cfg or {}
        self.dt = env.step_dt
        robot = env.scene["robot"]
        rm, tm = env.reward_manager, env.termination_manager
        # ---- command ----
        c = env.command_manager.get_term("base_velocity").cfg
        assert c.only_positive_lin_vel_x, "only the only_positive_lin_vel_x=True branch of the command is implemented"
        self.cmd_cfg = c
        # ---- nominal joint data ----
        self.default_q = robot.data.default_joint_pos[0].to(device)
        self.default_qd = robot.data.default_joint_vel[0].to(device)
        limits = robot.data.soft_joint_pos_limits[0]
        self.soft_lo, self.soft_hi = limits[:, 0].to(device), limits[:, 1].to(device)
        self.act_scale = env.action_manager.get_term("joint_pos").scale[0].to(device)
        model = env.sim.mj_model
        self.kp = torch.zeros(NUM_J, device=device)
        self.kd = torch.zeros(NUM_J, device=device)
        self.effort_limit = torch.zeros(NUM_J, device=device)
        for act in robot.actuators:
            n = len(act.target_ids)
            ctrl = [int(i) for i in act.global_ctrl_ids]
            for k, j in enumerate(act.target_ids.tolist()):
                self.kp[j] = float(model.actuator_gainprm[ctrl[k], 0])
                self.kd[j] = float(model.actuator_gainprm[ctrl[n + k], 0])
                self.effort_limit[j] = float(abs(model.jnt_actfrcrange[int(robot.indexing.joint_ids[j])]).max())
        # ---- observation scales / noise (noise is applied BEFORE the scale in the env) ----
        pol = env.cfg.observations["policy"].terms
        assert list(env.observation_manager.active_terms["policy"]) == [*PROPRIO_TERMS, "depth_image"]
        scale = torch.ones(PROPRIO_DIM, device=device)
        noise = torch.zeros(PROPRIO_DIM, device=device)
        for name, (a, b) in PROPRIO_TERMS.items():
            term = pol[name]
            s_ = 1.0 if term.scale is None else float(term.scale)
            scale[a:b] = s_
            if term.noise is not None:
                assert term.noise.n_min == -term.noise.n_max
                noise[a:b] = float(term.noise.n_max) * s_
        self.proprio_scale, self.proprio_noise = scale, noise
        amp = env.cfg.observations["amp_policy"].terms
        assert list(env.observation_manager.active_terms["amp_policy"]) == list(AMP_TERMS)
        self.amp_vel_scale = 1.0 if amp["joint_vel"].scale is None else float(amp["joint_vel"].scale)
        # ---- rewards ----
        self.w = {n: rm.get_term_cfg(n).weight for n in rm.active_terms["rewards"]}
        # Analytic-only term (no env counterpart): its "weight" lives in the runner cfg. Injecting it into
        # ``self.w`` is what makes :meth:`reward` scale it by ``weight * dt`` and log it under
        # ``imagination/reward_term/swing_clearance``.
        _sc = self._agent_cfg.get("swing_clearance_coef", 0.0)
        self.sc_coef = float(_sc)
        # Analytic-only outcome term: pay when a swing foot lands on a tread that is higher than the
        # other foot's support. Six training attempts showed the *process* reward (foot lift) never
        # engaged (measured 7e-06 of the budget) because the policy dies at the first riser, so an
        # outcome signal that a successful step-up produces is added here. Parkour is unaffected:
        # the coefficient defaults to 0 and the term is only injected when positive.
        # Analytic-only potential term: pay for the *support* foot standing on a higher tread than the
        # cell's spawn platform. ``step_up_bonus`` only fires on the exact landing event and measured
        # 7e-05; this pays on every step while a foot is up on a tread, which is the dense "climb" signal
        # the up-stairs column was missing (the policy walked to the riser and stopped: dz = 0 for every
        # episode across v2..v9 while the down column was solved).
        self.climb_coef = float(self._agent_cfg.get("climb_bonus_coef", 0.0))
        if self.climb_coef > 0.0:
            self.climb_step = float(self._agent_cfg.get("climb_bonus_step", 0.10))
            self.w["climb_bonus"] = self.climb_coef
        # Analytic-only stand-still term: the robot stomped in place when commanded to stand. The env's
        # stand_vel_penalty only looks at the *root* velocity, which a stomp keeps near zero, so nothing
        # penalised the swing-foot motion. This pays -|v_foot| for a foot in swing while the command is
        # zero (parkour: coefficient 0 -> unchanged).
        # Analytic-only, stateless: pay when BOTH feet are in contact and standing on DIFFERENT treads,
        # i.e. the requested stair gait "foot A on tread 1, foot B on tread 2" (the user's observation was
        # that the robot puts both feet on the same tread). A one-leg hop has no double support at all, so
        # this cannot be farmed the way the old ``climb_bonus`` was (v12: 148 right-foot landings vs 9).
        # Analytic-only: penalise sideways body velocity when the command asks for pure forward motion.
        # Play showed the robot drifting/leaning to one side on flat ground with an x-only command (and
        # turning ~90 deg on the stairs); the Gaussian tracking term is too flat to suppress that.
        # Analytic-only: penalise left/right arm asymmetry. The AMP reference motions swing the arms
        # (the discriminator rewards that), so "freeze_upper_body" alone does not make the swing
        # symmetric; the user explicitly allows a light *symmetric* swing and forbids asymmetric one.
        # Analytic-only: hard limit on the arm *amplitude* (joint positions, not velocities). The AMP
        # discriminator actively rewards the reference motions' arm swing, so velocity-based terms
        # (freeze_upper_body / arm_symmetry_penalty) did not shrink it: measured 0.99-1.10 rad in v21.
        # A deadband on |q - q_default| keeps a light swing free and makes a large one expensive.
        self.armamp_coef = float(self._agent_cfg.get("arm_amplitude_coef", 0.0))
        if self.armamp_coef > 0.0:
            names = list(env.scene["robot"].joint_names)
            self.arm_pos_ids = [
                i for i, n in enumerate(names)
                if ("shoulder_pitch" in n or "shoulder_roll" in n or "elbow" in n)
            ]
            self.arm_deadband = float(self._agent_cfg.get("arm_amplitude_deadband", 0.30))
            self.w["arm_amplitude_penalty"] = -self.armamp_coef
        self.armsym_coef = float(self._agent_cfg.get("arm_symmetry_coef", 0.0))
        if self.armsym_coef > 0.0:
            names = list(env.scene["robot"].joint_names)
            self.arm_ids = [i for i, n in enumerate(names) if "shoulder_pitch" in n or "shoulder_roll" in n]
            self.w["arm_symmetry_penalty"] = -self.armsym_coef
        # ---- gait-quality terms requested from play observations (all analytic, parkour default 0) ----
        # leg symmetry: one leg swung/stanced much longer than the other ("left and right gait differ")
        self.legsym_coef = float(self._agent_cfg.get("leg_symmetry_coef", 0.0))
        if self.legsym_coef > 0.0:
            self.w["leg_symmetry_penalty"] = -self.legsym_coef
        # hover: a swing foot kept far above the local ground instead of being placed ("right leg hangs")
        # stride symmetry: the two legs must cover the same distance per step. A stateless proxy for
        # stride length is (air time) x (foot speed) during swing -- the user reported the left and right
        # stride lengths differ, which the air-time-only symmetry term did not capture (measured
        # stridesym 0.36-0.99).
        self.strsym_coef = float(self._agent_cfg.get("stride_symmetry_coef", 0.0))
        if self.strsym_coef > 0.0:
            self.w["stride_symmetry_penalty"] = -self.strsym_coef
        self.hover_coef = float(self._agent_cfg.get("hover_coef", 0.0))
        if self.hover_coef > 0.0:
            self.hover_deadband = float(self._agent_cfg.get("hover_deadband", 0.12))
            self.w["hover_penalty"] = -self.hover_coef
        # foot heading: the foot should point along the walking direction ("foot lands at an angle")
        self.footh_coef = float(self._agent_cfg.get("foot_heading_coef", 0.0))
        if self.footh_coef > 0.0:
            self.w["foot_heading_penalty"] = -self.footh_coef
        # foot lateral offset: the foot should land under the hip, not swing out sideways
        self.footlat_coef = float(self._agent_cfg.get("foot_lateral_coef", 0.0))
        if self.footlat_coef > 0.0:
            # 5 cm deadband: the user's requirement is "lateral error per step <= 5 cm"
            self.footlat_deadband = float(self._agent_cfg.get("foot_lateral_deadband", 0.05))
            self.w["foot_lateral_penalty"] = -self.footlat_coef
        self.lat_coef = float(self._agent_cfg.get("lateral_drift_coef", 0.0))
        if self.lat_coef > 0.0:
            self.w["lateral_drift_penalty"] = -self.lat_coef
        self.stagger_coef = float(self._agent_cfg.get("stagger_coef", 0.0))
        if self.stagger_coef > 0.0:
            self.w["stagger_bonus"] = self.stagger_coef
        self.still_coef = float(self._agent_cfg.get("stand_still_coef", 0.0))  # magnitude (>=0)
        if self.still_coef > 0.0:
            self.still_cmd_eps = float(self._agent_cfg.get("stand_still_cmd_eps", 0.05))
            self.w["stand_still_penalty"] = -self.still_coef  # negative weight = penalty
        self.sub_coef = float(self._agent_cfg.get("step_up_bonus_coef", 0.0))
        if self.sub_coef > 0.0:
            self.sub_min_rise = float(self._agent_cfg.get("step_up_bonus_min_rise", 0.04))
            self.w["step_up_bonus"] = self.sub_coef
        if self.sc_coef > 0.0:
            self.sc_delta = float(self._agent_cfg.get("swing_clearance_delta", 0.04))
            self.sc_look = float(self._agent_cfg.get("swing_clearance_lookahead", 0.12))
            self.sc_tau = float(self._agent_cfg.get("swing_clearance_tau", 0.01))
            self.sc_ref = float(self._agent_cfg.get("swing_clearance_ref", 0.10))
            self.sc_sole = float(self._agent_cfg.get("swing_clearance_sole_offset", 0.058))
            # Flat-ground floor of the step weight (0.0 = original behaviour: only pay in front of a riser).
            self.sc_floor = float(self._agent_cfg.get("swing_clearance_flat_floor", 0.0))
            self.w["swing_clearance"] = self.sc_coef
        self.params = {n: rm.get_term_cfg(n).params for n in rm.active_terms["rewards"]}
        self._funcs = {n: rm.get_term_cfg(n).func for n in rm.active_terms["rewards"]}
        self.joint_ids = {}
        for n in rm.active_terms["rewards"]:
            ac = self.params[n].get("asset_cfg")
            if ac is not None and ac.joint_ids is not None:
                self.joint_ids[n] = torch.arange(NUM_J)[ac.joint_ids].to(device)
        # for n in ("feet_slide", "feet_flat_ori", "feet_at_plane", "feet_close_xy"):
        for n in ("feet_slide", "feet_flat_ori", "feet_at_plane", "feet_close_xy",
                  "impact_velocity"):
            assert tuple(robot.body_names[i] for i in self.params[n]["asset_cfg"].body_ids) == FEET
        assert tuple(robot.body_names[i] for i in self.params["pelvis_orientation_l2"]["asset_cfg"].body_ids) == ("pelvis",)
        tracked_names = [kin.body_names[i] for i in kin.tracked_idx]
        assert tracked_names[: len(TRACKED)] == TRACKED
        names = robot.find_joints(self.params["dof_vel_limits"]["asset_cfg"].joint_names)[1]
        self.vel_limits = torch.tensor(
            resolve_matching_names_values(data=self.params["dof_vel_limits"]["velocity_limits"], list_of_strings=names)[2],
            device=device,
        )
        scanner_cfg = env.scene["left_height_scanner"].cfg
        assert env.scene["right_height_scanner"].cfg.pattern.generate_rays(None, "cpu")[0].equal(
            scanner_cfg.pattern.generate_rays(None, "cpu")[0]
        )
        self.foot_rays = scanner_cfg.pattern.generate_rays(None, device)[0][:, :2]  # (2, 2) offsets in the foot yaw frame
        self.ray_max_distance = scanner_cfg.max_distance
        # ---- volume points ----
        self.vp_sensor = env.scene[self.params["volume_points_penetration"]["sensor_name"]]
        assert self.vp_sensor.body_names == list(FEET)
        self.vp_pattern = self.vp_sensor._volume_points_pattern.to(device)  # (P, 3) in the link frame
        # Foot-local penetration weights along x (heel -> toe), mirroring ``foot_x_weights`` in rewards.py.
        vp_mode = self.params["volume_points_penetration"].get("weight_mode", "none")
        vp_wmin = float(self.params["volume_points_penetration"].get("weight_min", 0.2))
        _x = self.vp_pattern[:, 0]
        _xf = ((_x - _x.min()) / (_x.max() - _x.min() + 1e-8)).clamp(0.0, 1.0)
        if vp_mode == "toe":
            _w = vp_wmin + (1.0 - vp_wmin) * _xf
        elif vp_mode == "heel":
            _w = 1.0 - (1.0 - vp_wmin) * _xf
        elif vp_mode == "mid":
            _w = vp_wmin + (1.0 - vp_wmin) * (1.0 - (2.0 * _xf - 1.0).abs())
        else:
            _w = torch.ones_like(_x)
        self.vp_weights = _w.reshape(1, 1, -1)  # (1, 1, P)
        # Centre-of-mass tables: the sensor converts ``cvel`` (referenced to the COM of the whole robot) with the subtree COM of
        # the link itself, which shifts its linear velocity by w x (com_robot - com_link_subtree); replicated in
        # ``volume_points_penetration``. Every body is attached to its nearest jointed ancestor (all of them are tracked).
        mj = model
        data = mujoco.MjData(mj)
        mujoco.mj_forward(mj, data)
        id2name = dict(zip(robot.indexing.body_ids.tolist(), robot.body_names))
        mass = torch.zeros(len(tracked_names), device=device)
        moment = torch.zeros(len(tracked_names), 3, device=device)  # sum of m * (com position in the ancestor frame)
        for bid in robot.indexing.body_ids.tolist():
            anc = bid
            while mj.body_jntnum[anc] == 0:
                anc = int(mj.body_parentid[anc])
            k = tracked_names.index(id2name[anc])
            com_w = data.xpos[bid] + data.xmat[bid].reshape(3, 3) @ mj.body_ipos[bid]
            rel = data.xmat[anc].reshape(3, 3).T @ (com_w - data.xpos[anc])
            mass[k] += float(mj.body_mass[bid])
            moment[k] += float(mj.body_mass[bid]) * torch.as_tensor(rel, device=device, dtype=torch.float32)
        self.com_mass, self.com_moment = mass, moment
        # ---- terminations ----
        self.limit_angle = tm.get_term_cfg("bad_orientation").params["limit_angle"]
        # Play disables the root-height termination (``cfg.terminations["root_height"] = None``);
        # the analytic MDP still needs the threshold for its imagined rollouts, so keep the
        # training default of the parkour cfg in that case. Training reads the term as before.
        self.min_height = (
            tm.get_term_cfg("root_height").params["minimum_height"] if "root_height" in tm.active_terms else 0.5
        )
        self.critic_dim = INV_DIM + 3 + 3 + 3 + 2 + 4 + XI_DIM + scanner.num_rays

    dt: float
    proprio_noise: torch.Tensor  # (PROPRIO_DIM,) half widths of the uniform noise in the SCALED units of the frame
    critic_dim: int

    def _param(self, term: str, key: str):
        """Reward parameter: the cfg value, else the default of the reward function."""
        if key in self.params[term]:
            return self.params[term][key]
        return inspect.signature(self._funcs[term]).parameters[key].default

    # ---------------- command / observations ----------------
    def velocity_command(self, S, cmd) -> torch.Tensor:
        """(..., 3) ``vel_command_b`` of ``PoseVelocityCommand._update_command`` for the state ``S``."""
        p, R = S[0], S[1]
        c = self.cmd_cfg
        target_vec = cmd[..., CMD_TARGET] - p
        target_dist = torch.linalg.vector_norm(target_vec[..., :2], dim=-1)
        pos_b = mv(yaw_mat(R).transpose(-1, -2), target_vec)  # quat_rotate_inverse(yaw_quat(root_quat), target_vec)
        vxy = pos_b[..., :2] * c.velocity_control_stiffness
        target_direction = torch.atan2(target_vec[..., 1], target_vec[..., 0])
        heading_w = torch.atan2(R[..., 1, 0], R[..., 0, 0])  # root heading: yaw of the x axis
        wz = wrap_to_pi(target_direction - heading_w) * c.heading_control_stiffness
        max_cmd = cmd[..., CMD_MAX]
        vx = torch.clamp(vxy[..., 0], min=torch.zeros_like(max_cmd[..., 0]), max=max_cmd[..., 0])  # only_positive_lin_vel_x
        vy = torch.clamp(vxy[..., 1], min=-max_cmd[..., 1], max=max_cmd[..., 1])
        wz = torch.clamp(wz, c.ranges.ang_vel_z[0], c.ranges.ang_vel_z[1])
        near = (target_dist > c.target_dis_threshold).float()
        vx, vy, wz = vx * near, vy * near, wz * near
        lin_ok = (torch.sqrt(vx * vx + vy * vy) > c.lin_vel_threshold).float()
        vx, vy = vx * lin_ok, vy * lin_ok
        wz = wz * (wz.abs() > c.ang_vel_threshold).float()
        v = torch.stack((vx, vy, wz), -1)
        v = torch.where(cmd[..., CMD_RANDOM] > 0.5, cmd[..., CMD_RANDOM_VEL], v)
        return torch.where(cmd[..., CMD_STANDING] > 0.5, torch.zeros_like(v), v)

    def proprio(self, S, a_prev, cmd) -> torch.Tensor:
        """(..., PROPRIO_DIM) noise-free, scaled frame of the proprioceptive policy terms at ``S`` (``a_prev``: the last
        action, the one that led to ``S``)."""
        p, R, v, w, q, qd = S
        frame = torch.cat(
            (
                mv(R.transpose(-1, -2), w),
                -R[..., 2, :],  # R^T (0, 0, -1)
                self.velocity_command(S, cmd),
                q - self.default_q,
                qd - self.default_qd,
                a_prev,
            ),
            -1,
        )
        return frame * self.proprio_scale

    def add_proprio_noise(self, o: torch.Tensor) -> torch.Tensor:
        """The policy group's observation noise (uniform, applied before the scale in the env)."""
        return o + (2 * torch.rand_like(o) - 1) * self.proprio_noise

    def policy_obs(self, o_hist: torch.Tensor, depth: torch.Tensor) -> torch.Tensor:
        """Flat ``policy`` observation in the env's order and flattening. ``o_hist``: (B, HIST, PROPRIO_DIM) oldest first;
        ``depth``: (B, *DEPTH_SHAPE)."""
        hist = [o_hist[..., a:b].flatten(1) for a, b in PROPRIO_TERMS.values()]
        return torch.cat((*hist, depth.flatten(1)), -1)

    def amp_frame(self, S) -> torch.Tensor:
        """(..., AMP_FRAME_DIM) one frame of the ``amp_policy`` terms at ``S`` (no noise)."""
        p, R, v, w, q, qd = S
        Rt = R.transpose(-1, -2)
        return torch.cat(
            (-R[..., 2, :], q - self.default_q, (qd - self.default_qd) * self.amp_vel_scale, mv(Rt, v), mv(Rt, w)), -1
        )

    def amp_window(self, frames: torch.Tensor) -> torch.Tensor:
        """Flat ``amp_policy`` observation from (B, AMP_HIST, AMP_FRAME_DIM) frames (oldest first), in the env's order."""
        return torch.cat([frames[..., a:b].flatten(1) for a, b in AMP_TERMS.values()], -1)

    def scan(self, S) -> torch.Tensor:
        """(..., scan_dim) terrain height scan around the root (world-model input), see ``HeightScanner.height_scan``."""
        p, R = S[0], S[1]
        lead = p.shape[:-1]
        out = self.scanner.height_scan(p.reshape(-1, 3), R.reshape(-1, 3, 3))
        return out.reshape(*lead, -1)

    # ---------------- rewards ----------------
    def advance_feet_timers(self, timers: torch.Tensor, contact: torch.Tensor) -> torch.Tensor:
        """Feet air / contact timers one env step later, given the (predicted) feet contact at the new state.

        接触事件语义（对齐报告 §3.3，三种事件不得互相替代）：
        1. 瞬时接触 = 传感器力 > 阈值（真实侧）或 WM 接触概率 c（想象侧）——用于冲击/滑移等逐步计费；
        2. 首次接触 = 离地后 c 的上升沿——用于落点标签与落地统计；
        3. 持续承重 = 接触计时器超过 warmup（foothold 的 stance 权重 = clamp(cont/dt, 0, 1)）。
        想象里 c 是软概率，air/cont 是软递推：c=0.5 持续 32 步会让 air 与 cont 都非零，
        这**不是**真实的半接触半腾空，只是可导代理；跨步对比时必须用同一事件的同一表示。"""
        c = contact[..., :2]
        air, cont = timers[..., 0:2], timers[..., 2:4]
        return torch.cat(((air + self.dt) * (1 - c), (cont + self.dt) * c), -1)

    def _torque(self, q, qd, a) -> torch.Tensor:
        """Applied PD torque (clamped to the effort limit) of the position + velocity actuators."""
        tau = self.kp * (self.default_q + self.act_scale * a - q) - self.kd * qd
        return torch.maximum(torch.minimum(tau, self.effort_limit), -self.effort_limit)

    def reward(self, S0, S1, a, a_prev, cmd, timers1, contact1, terms: bool = False):
        """Per-step reward of the transition ``S0 -> S1`` (action ``a``, previous action ``a_prev``), with the feet timers
        and contacts at ``S1``: the sum of all weighted, dt-scaled terms of the ``rewards`` group except
        ``volume_points_penetration`` (see below). Returns ``r`` (B,) or ``(r, {name: weighted term})``.

        ``cmd`` are the command parameters at ``S0``. Timing (measured): the env evaluates the reward BEFORE the command
        manager updates, so the velocity command is the one of the PRE-step state ``S0``; the velocity / pose of the base
        and feet are those of ``S1``; the ``feet_at_plane`` rays were cast by the previous ``sense()``, i.e. from the feet
        of ``S0``. ``dof_acc_l2`` is approximated by ((qd1 - qd0) / dt)^2 (the env uses the simulator's last-substep ``qacc``).
        """
        p, R, v, w, q, qd = S1
        qd0 = S0[5]
        w_ = self.w
        dt = self.dt
        vc = self.velocity_command(S0, cmd)
        bp, bR, bv, bw = self.kin.forward(*S1)
        v_b, w_b = mv(R.transpose(-1, -2), v), mv(R.transpose(-1, -2), w)
        c = contact1[..., :2]
        tau = self._torque(q, qd, a)
        P = self.params
        t = {}
        std = P["track_lin_vel_xy_exp"]["std"]
        t["track_lin_vel_xy_exp"] = torch.exp(-((vc[..., :2] - v_b[..., :2]) ** 2).sum(-1) / std**2)
        std = P["track_ang_vel_z_exp"]["std"]
        t["track_ang_vel_z_exp"] = torch.exp(-((vc[..., 2] - w_b[..., 2]) ** 2) / std**2)
        t["heading_error"] = vc[..., 2].abs()
        
        # 机身朝向 vs 目标方向（世界锚定；脚跟着身转也能抓到）
        tgt = cmd[..., CMD_TARGET] - p
        desired = torch.atan2(tgt[..., 1], tgt[..., 0])
        body_yaw = torch.atan2(R[..., 1, 0], R[..., 0, 0])
        err = torch.remainder(desired - body_yaw + torch.pi, 2.0 * torch.pi) - torch.pi
        far = (torch.linalg.vector_norm(tgt[..., :2], dim=-1) > 0.4).float()
        
        # t["heading_align"] = (1.0 - torch.cos(err)) * far
        # parkour/mdp.py 解析侧
        cmd_on = (torch.linalg.vector_norm(vc[..., :2], dim=-1) > 0.15).float()
        t["heading_align"] = (1.0 - torch.cos(err)) * far * cmd_on
        
        eps = self._param("dont_wait", "v_eps")
        lt = lambda v, x: torch.clamp((x - v) / eps, 0.0, 1.0)  # noqa: E731
        t["dont_wait"] = (vc[..., 0] > self._param("dont_wait", "v_cmd_min")).float() * (
            lt(v_b[..., 0], self._param("dont_wait", "v_stall"))
            + lt(v_b[..., 0], 0.0)
            + lt(v_b[..., 0], self._param("dont_wait", "v_retreat"))
        )
        
        t["is_alive"] = torch.ones_like(vc[..., 0])  # the algorithm multiplies by the survival probability
        # zero-command anti-drift: penalize the actual root velocity (works on stairs, where
        # ``stand_still``'s pose-deviation proxy is unreliable because standing needs bent joints)
        sp = P["stand_vel_penalty"]
        zero_cmd = (torch.linalg.vector_norm(vc[..., :2], dim=-1) < sp["lin_threshold"]).float() * (
            vc[..., 2].abs() < sp["ang_threshold"]
        ).float()
        t["stand_vel_penalty"] = (
            sp["lin_vel_scale"] * torch.linalg.vector_norm(v_b[..., :2], dim=-1)
            + sp["ang_vel_scale"] * w_b[..., 2].abs()
        ) * zero_cmd
        # feet_air_time: soft single stance, in-mode time of each foot, min over the feet, gated by the command
        air, cont = timers1[..., 0:2], timers1[..., 2:4]
        single = c[..., 0] * (1 - c[..., 1]) + c[..., 1] * (1 - c[..., 0])
        in_mode = c * cont + (1 - c) * air
        vel_thr = P["feet_air_time"]["vel_threshold"]
        gate = ((torch.linalg.vector_norm(vc[..., :2], dim=-1) > vel_thr) | (vc[..., 2].abs() > vel_thr)).float()
        t["feet_air_time"] = single * in_mode.amin(-1) * gate
        if self.sc_coef > 0.0:
            t["swing_clearance"] = self.swing_clearance(bp, R, S1[2], c)
        if self.sub_coef > 0.0:
            t["step_up_bonus"] = self.step_up_bonus(bp, c, timers1)
        if self.climb_coef > 0.0:
            t["climb_bonus"] = self.climb_bonus(bp, c)
        if self.still_coef > 0.0:
            t["stand_still_penalty"] = self.stand_still_penalty(bv, c, vc)
        if self.stagger_coef > 0.0:
            t["stagger_bonus"] = self.stagger_bonus(bp, c)
        if self.lat_coef > 0.0:
            t["lateral_drift_penalty"] = self.lateral_drift_penalty(bv, vc, R)
        if self.armamp_coef > 0.0:
            q_arm = q[..., self.arm_pos_ids]
            q0_arm = self.default_q[self.arm_pos_ids]
            t["arm_amplitude_penalty"] = ((q_arm - q0_arm).abs() - self.arm_deadband).clamp(min=0.0).square().sum(-1)
        if self.armsym_coef > 0.0:
            qd_arm = qd[..., self.arm_ids]
            half = qd_arm.shape[-1] // 2
            t["arm_symmetry_penalty"] = (qd_arm[..., :half] - qd_arm[..., half:]).abs().mean(-1)
        feet_v = bv[..., K_LEFT : K_RIGHT + 1, :2]
        t["feet_slide"] = (_norm(feet_v) * c).sum(-1)
        if self.strsym_coef > 0.0:
            air_s = timers1[..., 0:2]
            spd = torch.linalg.vector_norm(bv[..., K_LEFT : K_RIGHT + 1, :], dim=-1)
            stride = air_s * spd
            t["stride_symmetry_penalty"] = (stride[..., 0] - stride[..., 1]).abs() / 0.30
        if self.legsym_coef > 0.0:
            air = timers1[..., 0:2]
            single = c[..., 0] * (1 - c[..., 1]) + c[..., 1] * (1 - c[..., 0])
            t["leg_symmetry_penalty"] = (air[..., 0] - air[..., 1]).abs() * single
        if self.hover_coef > 0.0:
            feet3 = bp[..., K_LEFT : K_RIGHT + 1, :]
            h_under = self.scanner.ground_height(feet3[..., :2])
            lift = (feet3[..., 2] - 0.058) - h_under
            t["hover_penalty"] = ((lift - self.hover_deadband).clamp(min=0.0) * (1.0 - c)).sum(-1)
        if self.footh_coef > 0.0:
            fwd_root = R[..., :2, 0]
            yaw_root = torch.atan2(fwd_root[..., 1], fwd_root[..., 0])
            fx = bR[..., K_LEFT : K_RIGHT + 1, :2, 0]
            yaw_foot = torch.atan2(fx[..., 1], fx[..., 0])
            dyaw = (yaw_foot - yaw_root.unsqueeze(-1) + torch.pi) % (2 * torch.pi) - torch.pi
            t["foot_heading_penalty"] = dyaw.abs().mean(-1)
        if self.footlat_coef > 0.0:
            feet2 = bp[..., K_LEFT : K_RIGHT + 1, :2]
            right = R[..., :2, 1]
            # deviation from the hip line (0 = directly under the hip): the executable form of the
            # "lateral repeatability" requirement
            lat = ((feet2 - p[..., None, :2]) * right.unsqueeze(-2)).sum(-1).abs()
            t["foot_lateral_penalty"] = (lat - self.footlat_deadband).clamp(min=0.0).mean(-1)
        t["joint_deviation_hip"] = ((q - self.default_q)[..., self.joint_ids["joint_deviation_hip"]] ** 2).sum(-1)
        # toe_in_penalty: one-sided L1 on hip yaw (G1: left<0 / right>0 = toe-in), as in rewards.py
        qj = q[..., self.joint_ids["toe_in_penalty"]]
        t["toe_in_penalty"] = torch.clamp(-qj[..., 0], min=0.0) + torch.clamp(qj[..., 1], min=0.0)
        t["ang_vel_xy_l2"] = (w_b[..., :2] ** 2).sum(-1)
        t["dof_torques_l2"] = (tau[..., self.joint_ids["dof_torques_l2"]] ** 2).sum(-1)
        t["dof_acc_l2"] = (((qd - qd0) / dt) ** 2).sum(-1)
        t["dof_vel_l2"] = (qd**2).sum(-1)
        t["action_rate_l2"] = ((a - a_prev) ** 2).sum(-1)
        t["flat_orientation_l2"] = (R[..., 2, :2] ** 2).sum(-1)
        t["pelvis_orientation_l2"] = (bR[..., K_PELVIS, 2, :2] ** 2).sum(-1)
        feet_R = bR[..., K_LEFT : K_RIGHT + 1, :, :]
        t["feet_flat_ori"] = (_norm(feet_R[..., 2, :2]) * c).sum(-1)

        # 落地冲击：与真实环境同一时间语义 —— 用【S0 上一步】的足端垂直速度 × 本步接触。
        # 环境侧 impact_velocity 用 prev_vz（接触求解前一步的速度）乘当前接触；解析侧此前误用 S1
        # 的预测速度（接触求解后已被抹平），即使 WM 完美预测也会在落地步差 -0.025（对齐报告 §3.2）。
        bp0, bR0, bv0, _ = self.kin.forward(*S0)
        feet_vz0 = bv0[..., K_LEFT:K_RIGHT + 1, 2]                            # (B,2) 撞前速度的离散近似
        _vz_dead = self._param("impact_velocity", "vz_deadband")
        _vz_excess = (feet_vz0.clamp(max=0.0).abs() - _vz_dead).clamp(min=0.0)
        t["impact_velocity"] = (_vz_excess.square() * c).sum(-1)
        
        # feet_at_plane: two rays per foot at x = +-0.06 m in the foot yaw frame, cast from the feet of S0
        # (bp0, bR0 已在上面的 impact 块解出，直接复用)
        feet_p0 = bp0[..., K_LEFT : K_RIGHT + 1, :]
        col = yaw_mat(bR0[..., K_LEFT : K_RIGHT + 1, :, :])[..., :2, :2]  # (B, 2, 2, 2)
        ray_xy = feet_p0[..., None, :2] + mv(col.unsqueeze(-3), self.foot_rays)  # (B, feet, rays, 2)
        gz = self.scanner.ground_height(ray_xy.flatten(-3, -2)).reshape(ray_xy.shape[:-1])
        hit_z = torch.where(feet_p0[..., None, 2] - gz > self.ray_max_distance, torch.zeros_like(gz), gz)  # miss -> 0
        off = self._param("feet_at_plane", "height_offset")
        h = torch.clamp(bp[..., K_LEFT : K_RIGHT + 1, None, 2] - hit_z - off, min=0.0, max=0.3)
        t["feet_at_plane"] = (h * c[..., None]).sum((-2, -1))
        heading = _norm(R[..., :2, 0])
        cos_h, sin_h = R[..., 0, 0] / heading, R[..., 1, 0] / heading
        feet_y = -sin_h[..., None] * bp[..., K_LEFT : K_RIGHT + 1, 0] + cos_h[..., None] * bp[..., K_LEFT : K_RIGHT + 1, 1]
        dist_y = (feet_y[..., 0] - feet_y[..., 1]).abs()
        t["feet_close_xy"] = torch.exp(-torch.clamp(P["feet_close_xy"]["threshold"] - dist_y, min=0.0) / P["feet_close_xy"]["std"] ** 2) - 1
        power = (tau * qd / self.kp)[..., self.joint_ids["energy"]]  # normalize_by_stiffness
        t["energy"] = (power**2).sum(-1)
        t["freeze_upper_body"] = (q - self.default_q)[..., self.joint_ids["freeze_upper_body"]].abs().sum(-1)
        t["dof_pos_limits"] = (torch.relu(self.soft_lo - q) + torch.relu(q - self.soft_hi)).sum(-1)
        t["dof_vel_limits"] = torch.clamp(qd.abs() - self.vel_limits * P["dof_vel_limits"]["soft_ratio"], 0.0, 1.0).sum(-1)
        limit = self.effort_limit * P["torque_limits"]["limit_ratio"]
        t["torque_limits"] = (torch.relu(tau.abs() - limit) ** 2).sum(-1)
        t["undesired_contacts"] = contact1[..., 3:].sum(-1)
        t = {k: t[k] * w_[k] * dt for k in w_ if k != "volume_points_penetration"}
        r = sum(t.values())
        return (r, t) if terms else r

    def swing_clearance(self, bp, R, v, c) -> torch.Tensor:
        """Process reward: pay for lifting the swing foot **by the height of the step ahead**.

        For each foot, ``h_here`` is the terrain under the foot, ``h_ahead`` the terrain ``lookahead``
        metres in front of it (along the root heading) and ``step_ahead = clamp(h_ahead - h_here, 0, 0.4)``
        the height of the step about to be taken. The bonus is the **bounded linear ramp**

            ``ramp = clamp(lift / (step_ahead + delta), 0, 1)``,  ``lift = (z_sole - h_here)``

        gated by the swing phase ``(1 - c)``, the step size ``min(step_ahead / ref, 1)`` and a forward
        motion gate ``clamp(v_forward / 0.10, 0, 1)`` so that lifting in place pays nothing.

        Why a ramp and not a sigmoid: the previous form ``sigmoid((clear - delta) / tau)`` with
        ``clear = z_sole - h_ahead`` is evaluated *relative to the top of the step*, so while the foot is
        still on the lower tread ``clear`` is ~ -0.13 m and the sigmoid sits on its flat tail -- at a
        0.10 m riser the local gradient was ~5e-6 per metre, i.e. the only stair-related shaping term was
        numerically dead (measured: 0.14% of the reward budget, and the trained policy stopped dead at
        the first riser with 98-100% termination on both stair columns while flat was solved at level
        5.8). The ramp has slope ``1/(step_ahead + delta)`` *everywhere* below the target, so the first
        centimetre of lift already pays.
        """
        sl = slice(K_LEFT, K_RIGHT + 1)
        feet = bp[..., sl, :]                                               # (B,2,3) ankle positions
        fwd = R[..., :2, 0]                                                 # (B,2) heading (unnormalised)
        fwd = fwd / (fwd.norm(dim=-1, keepdim=True) + 1e-6)                  # (B,2) unit heading
        ahead_xy = feet[..., :2] + self.sc_look * fwd.unsqueeze(-2)          # (B,2,2)
        h_ahead = self.scanner.ground_height(ahead_xy)                       # (B,2)
        h_here = self.scanner.ground_height(feet[..., :2])                   # (B,2)
        step_ahead = (h_ahead - h_here).clamp(min=0.0, max=0.4)
        lift = (feet[..., 2] - self.sc_sole) - h_here                        # (B,2) sole height above local ground
        need = (step_ahead + self.sc_delta).clamp(min=0.02)                  # (B,2) lift required (riser + margin)
        ramp = (lift / need).clamp(min=0.0, max=1.0)                         # (B,2) bounded, linear, non-degenerate
        # A step >= ref pays fully; **flat ground keeps a 25% floor**. Without the floor the term is
        # exactly zero everywhere except in the ~0.12 m lookahead window in front of a riser -- and since
        # the policy dies before it ever gets that close (measured 1.7e-11 of the budget) the only term
        # that teaches foot lift was dead. With the floor the policy is paid for lifting the foot on flat
        # ground too, which is the exact skill a 0.10 m riser needs.
        w_step = (step_ahead / self.sc_ref).clamp(min=self.sc_floor, max=1.0)
        # forward-motion gate: only pay for lifting while actually advancing (no "lift in place" farming)
        v_fwd = (v[..., :2] * fwd).sum(-1)                                   # (B,) forward speed, world frame
        v_gate = (v_fwd / 0.10).clamp(0.0, 1.0)                              # (B,)
        return (ramp * w_step * (1.0 - c)).sum(-1) * v_gate

    def climb_bonus(self, bp, c) -> torch.Tensor:
        """Potential reward: pay while the two feet stand on **different treads** (a stair stride).

        ``clamp((max_f h_f - min_f h_f) / step, 0, 1)`` -- exactly 0 on flat ground (both feet on the same
        surface) and 1.0 once one foot is a riser above the other. It is paid on every step of a stair
        stride, i.e. it is dense, unlike ``step_up_bonus`` which only pays on the landing transition.

        Why: across v2..v9 the down-stairs column was solved (13 treads, alternation 0.76-0.85, no falls)
        while the up-stairs column never gained a centimetre -- the policy walks up to the riser, lifts the
        foot (swing duration 0.09 -> 0.24 s, lift reward 0.037 after the flat floor) and stops. No term
        rewarded *having a foot up on a tread*, so this adds that potential. Implemented from the terrain
        height under the feet only (no env-indexed tensor), so it is shape-safe inside the batched
        imagination rollout.
        """
        sl = slice(K_LEFT, K_RIGHT + 1)
        feet = bp[..., sl, :]
        h = self.scanner.ground_height(feet[..., :2])                       # (B,2) terrain under each foot
        spread = (h.max(dim=-1).values - h.min(dim=-1).values).clamp(min=0.0)
        return (spread / self.climb_step).clamp(max=1.0)

    def lateral_drift_penalty(self, bv, vc, R) -> torch.Tensor:
        """``|v_y,body|`` while the commanded lateral velocity is ~0 (stop the sideways drift / lean)."""
        root_v = bv[:, 0, :] if bv.dim() == 3 else bv                       # (B,3) root link velocity, world
        right = R[..., :2, 1]                                              # (B,2) body y axis in the world
        v_lat = (root_v[..., :2] * right).sum(-1).abs()                     # (B,) lateral body speed
        no_lat_cmd = (vc[..., 1].abs() < 0.05).float()
        return v_lat * no_lat_cmd

    def stagger_bonus(self, bp, c) -> torch.Tensor:
        """Pay while both feet are in contact on *different* treads (the requested stair stride).

        ``both_contact * clamp(|h_left - h_right| / 0.10, 0, 1)``: 0 when both feet share a tread (or only
        one foot is down) and 1.0 once the feet are a riser apart. This is the explicit "foot A on tread 1,
        foot B on tread 2" signal; being a double-support term it cannot be collected by a one-legged hop.
        """
        sl = slice(K_LEFT, K_RIGHT + 1)
        h = self.scanner.ground_height(bp[..., sl, :2])                  # (B,2)
        spread = (h[..., 0] - h[..., 1]).abs()
        return (spread / 0.10).clamp(max=1.0) * c.all(dim=-1).float()

    def stand_still_penalty(self, bv, c, vc) -> torch.Tensor:
        """Penalise swing-foot motion while the command is ~0 (the "stomping in place" gait).

        ``sum_f |v_foot,world| * (1 - c_f) * [|cmd| < eps]``: on a zero command the feet must stay still,
        so a foot that keeps swinging costs its own speed. Paid as a negative weight.
        """
        sl = slice(K_LEFT, K_RIGHT + 1)
        feet_v = torch.linalg.vector_norm(bv[..., sl, :], dim=-1)            # (B,2) world-frame foot speeds
        still = (vc.abs().sum(-1) < self.still_cmd_eps).float()               # (B,) commanded to stand
        return (feet_v * (1.0 - c)).sum(-1) * still

    def step_up_bonus(self, bp, c, timers) -> torch.Tensor:
        """Outcome reward: pay when a swing foot lands on a tread higher than the other foot's support.

        The process reward (:meth:`swing_clearance`) pays for lifting the foot toward the step ahead, but
        it only pays *near a riser* and was measured at ~7e-06 of the reward budget across six attempts --
        the policy never got close enough for it to matter. This term instead pays for the *result*: a foot
        that just made contact (air timer reset) while the terrain under it is at least ``min_rise`` above
        the terrain under the other foot. It is a sparse, discrete bonus but it is exactly the event the
        stair task needs, and it needs no extra network or sensor.

        Args:
          bp: body positions (B, BOD, 3).
          c: contacts (B, 2) at the current state (1 = in contact).
          timers: (B, 4) feet timers at the current state: air times first, then contact times.
        """
        sl = slice(K_LEFT, K_RIGHT + 1)
        feet = bp[..., sl, :]                                             # (B,2,3)
        h = self.scanner.ground_height(feet[..., :2])                     # (B,2) terrain under each foot
        landed = (timers[..., 0:2] <= 1e-6) & c.bool()                    # (B,2) just made contact
        higher = ((h - h.flip(-1)) > self.sub_min_rise).float()           # (B,2) this foot is on a higher tread
        return (landed.float() * higher).sum(-1)

    @torch.compiler.disable
    def volume_points_penetration(self, S1) -> torch.Tensor:
        """Weighted, dt-scaled ``volume_points_penetration`` term (B,): exact value of the env's virtual edge-cylinder
        penetration of the leg volume points at ``S1``; gradient first order along the penetration direction."""
        bp, bR, bv, bw = self.kin.forward(*S1)
        sl = slice(K_LEFT, K_RIGHT + 1)
        pos, rot, lin, ang = bp[:, sl], bR[:, sl], bv[:, sl], bw[:, sl]
        # subtree COMs: whole robot (the reference point of ``cvel``) and the link itself (used by the sensor)
        com_all = ((bp * self.com_mass[:, None] + mv(bR, self.com_moment)).sum(1)) / self.com_mass.sum()
        com_link = pos + mv(rot, self.com_moment[sl] / self.com_mass[sl, None])
        lin = lin + torch.linalg.cross(ang, com_all.unsqueeze(1) - com_link, dim=-1)  # the sensor's (shifted) link velocity
        pts = mv(rot.unsqueeze(-3), self.vp_pattern) + pos.unsqueeze(-2)  # (B, 2, P, 3), world
        vel = lin.unsqueeze(-2) + torch.linalg.cross(ang.unsqueeze(-2), pts - pos.unsqueeze(-2), dim=-1)
        # penetration offsets exactly as ``VolumePoints._refresh_penetration_offset`` (no grad)
        flat = pts.detach().reshape(-1, 3).contiguous()
        offset_buf = torch.zeros_like(flat)
        depth_buf = torch.zeros_like(flat[:, 0])
        for obstacle in self.vp_sensor._virtual_obstacles.values():
            offset = obstacle.get_points_penetration_offset(flat)
            depth = torch.norm(offset, dim=-1)
            mask = depth > depth_buf
            depth_buf[mask] = depth[mask]
            offset_buf[mask] = offset[mask]
        depth0 = depth_buf.reshape(pts.shape[:-1])
        direction = offset_buf.reshape(pts.shape) / depth0.clamp(min=1e-12).unsqueeze(-1)
        depth = depth0 + ((pts - pts.detach()) * direction).sum(-1)
        tol = self._param("volume_points_penetration", "tolerance")
        in_obstacle = (depth0 > tol).float()
        weighted = in_obstacle * (torch.linalg.vector_norm(vel, dim=-1) + 1e-6) * depth * self.vp_weights
        val = weighted.flatten(1).sum(-1)
        return val * self.w["volume_points_penetration"] * self.dt

    # ---------------- terminations / critic ----------------
    def _tilt(self, R: torch.Tensor) -> torch.Tensor:
        """acos(-projected_gravity_z) = acos(R_zz), smooth."""
        return torch.atan2(_norm(R[..., 2, :2]), R[..., 2, 2])

    def hard_termination(self, S, cmd, contact) -> torch.Tensor:
        """(B,) bool: ``base_contact`` | ``bad_orientation`` | ``root_height`` (the time-out terms are not terminations)."""
        p, R = S[0], S[1]
        base_contact = contact[..., 2] > 0.5
        bad_orientation = torch.acos(torch.clamp(R[..., 2, 2], -1.0, 1.0)).abs() > self.limit_angle
        low = p[..., 2] - torch.clamp(cmd[..., CMD_ORIGIN][..., 2], max=0.0) < self.min_height
        return base_contact | bad_orientation | low

    def soft_termination(self, S, cmd, contact, tz: float = 0.02, tt: float = 0.04) -> torch.Tensor:
        """(B,) differentiable probability version of ``hard_termination``."""
        p, R = S[0], S[1]
        height = p[..., 2] - torch.clamp(cmd[..., CMD_ORIGIN][..., 2], max=0.0)
        alive = 1 - contact[..., 2]
        alive = alive * (1 - torch.sigmoid((self._tilt(R) - self.limit_angle) / tt))
        alive = alive * (1 - torch.sigmoid((self.min_height - height) / tz))
        return 1 - alive

    def critic_features(self, S, cmd, timers, xi_n) -> torch.Tensor:
        """(..., critic_dim) privileged critic / failure-head features (no noise)."""
        p, R = S[0], S[1]
        t_b = mv(yaw_mat(R).transpose(-1, -2), cmd[..., CMD_TARGET] - p)
        target = torch.cat((t_b[..., :2], _norm(t_b[..., :2]).unsqueeze(-1)), -1)
        return torch.cat(
            (
                invariant_features(S),
                self.velocity_command(S, cmd),
                target,
                cmd[..., CMD_MAX],
                cmd[..., CMD_STANDING],
                cmd[..., CMD_RANDOM],
                timers,
                xi_n,
                self.scan(S),
            ),
            -1,
        )


def build_parkour_mdp(env, heightmap_resolution: float, heightmap_cache_dir: str, device: str, agent_cfg=None):
    """FK, heightmap scanner and analytic MDP for the live (unwrapped) parkour env: ``(kin, scanner, mdp)``."""
    joint_names = list(env.scene["robot"].joint_names)
    names = G1Kinematics(device, joint_names, TRACKED).body_names
    kin = G1Kinematics(device, joint_names, TRACKED + [n for n in names if n not in TRACKED])  # all bodies: COM tables
    heights, x0, y0 = load_or_build_heightmap(env.sim.mj_model, None, heightmap_resolution, heightmap_cache_dir)
    scanner = HeightScanner(
        heights, x0, y0, heightmap_resolution, HEIGHT_SCANNER_SIZE, HEIGHT_SCANNER_RESOLUTION, HEIGHT_SCANNER_MAX_DISTANCE, device
    )
    return kin, scanner, ParkourMDP(env, kin, scanner, device, agent_cfg)
