"""SSR (arXiv 2605.30770v1) reward set, Table 6, adapted from the 21-DoF X2 to the 29-DoF G1.

The previous task carried a long hand-tuned reward stack (is_alive, lateral_drift, stand_hop,
arm_swing, valid_step, feet_clearance/stride, flight_penalty, dont_wait, ...). The user asked to
**throw that away and use the paper's reward terms with the paper's coefficients**, so this module
implements exactly Table 6:

(a) locomotion group (advantage weight w_l = 1.0) -- 20 terms,
(b) foothold group (w_f = 0.25) -- already implemented in ``rl/stairs_ssr/terrain.py``,
(c) style group (w_s = 0.2) -- the AMP discriminator, already implemented.

Coefficients are the paper's. Where a quantity is robot-specific it is taken from the G1 asset or
scaled in the obvious way, and the deviation is documented in the term docstring:

* ``N`` (the per-joint normaliser) becomes 29 instead of 21 -- that is exactly the paper's definition
  (``1/N``), so no coefficient is changed, only the value of N.
* target base height ``h_b^tar``: the paper uses 0.68 m for the X2; the G1 stands at ~0.74 m, so the
  env cfg passes the G1 value.
* every other threshold (epsilon 0.15, sigma_v/w/g/h/d, d_y^min 0.22, t_air^tar 0.4) is the paper's.

Sign convention: this repo's reward manager multiplies the returned value by ``weight * dt`` and
*sums*; so a penalty term returns a **positive magnitude** and the weight is negative, exactly like
the paper's table.
"""

from __future__ import annotations

import torch

from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor

from instinct_mj.rl.stairs_ssr.route import command_direction

# ---------------------------------------------------------------------------------------------
# paper constants (Table 7)
# ---------------------------------------------------------------------------------------------
SIGMA_V = 0.10      # linear velocity tracking -- 0.25 -> 0.10 (2026-11-19 20:20, user request).
                    # The paper's 0.25 gives a 1/e tolerance of 0.50 m/s = 45% of the flat command band
                    # and 62% of the stair band, so a *stationary* robot still scored 0.70 at cmd 0.3 and
                    # 0.53 at cmd 0.4 (measured). 0.10 (tolerance 0.32 m/s) maximises the
                    # walking-vs-standing separation for the measured gait error of 0.245-0.275 m/s:
                    # separation at cmd 0.4 is 0.307 (vs 0.236 at 0.25), at cmd 0.3 it is 0.102 (vs 0.065).
                    # WARNING: 0.10 alone is harmful (see the v26/v27/v28 note below) -- it must be
                    # paired with ``track_lin_shortfall`` below, which keeps a gradient at errors far
                    # outside the Gaussian core and stops "stand still" from winning the normalised
                    # advantage. This change is applied from a mid-training checkpoint, not from scratch.
                    #
                    # (history) 0.10 was tried ALONE on 2026-11-17 and three from-scratch runs
                    # (v26/v27/v28) never learned to walk: at a stair command of 0.6-0.8 m/s the
                    # achievable error is 0.2-0.4, where sigma 0.10 pays 0.02-0.20 with a very sharp
                    # peak, so the only samples with high reward were the zero-command ones (0.81) and
                    # PPO's normalised advantage favoured "stand still". Restored to the paper's 0.25.
SIGMA_W = 0.25      # angular velocity tracking / angular velocity (xy)
SIGMA_G = 0.01      # orientation
SIGMA_H = 0.01      # base height
SIGMA_D = 0.03      # feet lateral distance
EPS_COMMAND = 0.15  # zero-command threshold
TARGET_AIR_TIME = 0.45   # 2026-11-19 14:45 (S3): 0.35 -> 0.45. The AMP walk clips swing ~0.4 s, so the
                         # old 0.35 cap penalised the reference gait itself and actively shortened the
                         # step (measured stride 1.2 cm). The hang deterrent now comes from the stride
                         # gate instead: a foot above 0.45 s loses the stride reward AND keeps paying here.
                         # (history) 2026-11-19 11:50: "no-hang" window 0.35 The AMP stair clips swing ~0.4 s
                         # (median), and the policy's own swings are 0.16-0.25 s, so 0.35 s sits above
                         # every legitimate swing and below the dangling-foot regime the user reported.
                         # (history) paper: 0.4 s; raised to 0.55 on 2026-11-18 for the mode-B gait:
                         # one foot per tread needs a stride >= the 0.30 m tread depth, and the swing
                         # time of such a step is 0.4-0.6 s, so a 0.4 s cap actively penalised the
                         # longer swing the alternating cross-step requires.
MIN_LATERAL_DISTANCE = 0.22
SINGLE_SUPPORT_WINDOW = 0.2  # seconds
SOLE_OFFSET_Z = -0.035   # sole point below the ankle_roll_link frame origin (bare-foot spec, see
                         # rl/stairs_ssr/terrain.py ``sole_offset``). Used by ``foot_landing_soft`` to
                         # decide whether the landing foot actually sits ON a surface (tread top / ground).


# ---------------------------------------------------------------------------------------------
# Zero-command stillness helpers (2026-11-19 12:10, analysis section 5)
#
# Measured problem: the standing jitter (0.10 m/s base, 0.71 rad/s per joint, 10 cm / 2 s drift) was
# already worth ~0.030/step in the reward -- as much as the whole task reward -- yet it did not go away,
# for four reasons: (1) the joint-velocity terms were dominated by the training action noise
# (sigma 0.79 * 0.248 rad = 0.196 rad/step -> ~9.8 rad/s, i.e. 14x the jitter to be removed),
# (2) the hard ``||cmd|| <= eps`` gate made the penalties active on only ~12% of the batch and nearly
# constant inside that subset, so their PPO advantage (normalised within the batch) was ~0,
# (3) several terms were saturated at zero command (``single_support`` clamped to 1, ``dof_velocity``
# normalised by 32 rad/s, ``stand_still`` measuring pose not motion), and
# (4) nothing penalised *position* drift at all.
#
# The three fixes below follow that analysis 1:1 and touch no architecture: same observation/action
# spaces, same networks, same reward plumbing -- only these scalar terms change.
# ---------------------------------------------------------------------------------------------
STILL_FADE = 0.08     # m/s: gate is 1 at zero command and 0 at ||cmd|| >= 0.08 (walking untouched)
QD_LPF_BETA = 0.15    # EMA coefficient: attenuates the ~10 rad/s action-noise by ~9x, keeps the
                      # ~0.7 rad/s systematic oscillation
QDD_REF = 20.0        # rad/s^2 normalisation for the low-pass filtered acceleration


def _still_gate(cmd: torch.Tensor, fade: float = STILL_FADE) -> torch.Tensor:
    """Continuous stand-still weight ``clamp(1 - ||cmd|| / fade, 0, 1)``.

    Replaces the hard ``||cmd|| <= eps`` indicator: commands >= ``fade`` are completely unaffected
    (so flat walking and every stair command above 0.08 m/s are untouched), while the *graded* weight
    gives the penalty real **variance inside the training batch** -- the missing ingredient that made
    the previous gated form invisible to PPO's advantage normalisation.
    """
    mag = torch.linalg.vector_norm(cmd, dim=1)
    # NaN audit 2026-11-19 20:20: ``fade`` comes from the cfg, so a 0.0 there would divide by zero and
    # poison the batch mean (a single NaN sample is enough). Floor it; 0 then degenerates to the hard gate.
    return torch.clamp(1.0 - mag / max(float(fade), 1e-3), min=0.0, max=1.0)


def _lpf_joint_vel(env, asset, beta: float = QD_LPF_BETA) -> torch.Tensor:
    """Exponential moving average of the joint velocity, advanced once per control step.

    At training time the realised joint velocity is dominated by the exploration noise (~9.8 rad/s),
    which alternates sign every step; an EMA with beta = 0.15 suppresses that by ~9x while a sustained
    sub-Hz oscillation (~0.7 rad/s) passes through almost unchanged. That is what lifts the stillness
    signal above the noise floor *without* changing the action noise itself (no architecture change).
    """
    qd = asset.data.joint_vel
    state = getattr(env, "_ssr_qd_lpf", None)
    now = None
    try:
        now = float(env.sim.data.time.cpu())
    except Exception:  # noqa: BLE001 - guard is optional
        now = None
    if state is None or state.shape != qd.shape:
        env._ssr_qd_lpf = qd.clone()
        env._ssr_qd_lpf_prev = qd.clone()
        env._ssr_qd_lpf_t = now
        return env._ssr_qd_lpf
    if now is not None and getattr(env, "_ssr_qd_lpf_t", None) == now:
        return state                     # already advanced for this control step
    env._ssr_qd_lpf_prev = state
    new_state = state + beta * (qd - state)
    # AUDIT FIX (2026-11-19 12:25): a fresh episode must not inherit the previous episode's filtered
    # velocity; without this the filter carries a transient across the reset (and across teleports).
    fresh = getattr(env, "episode_length_buf", None)
    if fresh is not None and fresh.shape == (qd.shape[0],):
        reset = (fresh == 0).unsqueeze(-1)
        new_state = torch.where(reset, qd, new_state)
        env._ssr_qd_lpf_prev = torch.where(reset, qd, env._ssr_qd_lpf_prev)
    env._ssr_qd_lpf = new_state
    env._ssr_qd_lpf_t = now
    return new_state


def _asset(env, asset_cfg: SceneEntityCfg):
    return env.scene[asset_cfg.name]


def _limits(env, asset_cfg: SceneEntityCfg):
    """Per-joint ``(vel_limit, effort_limit)`` tensors, cached on the env.

    mjlab exposes the effort limits through the robot's actuator groups (``cfg.articulation.actuators``)
    and has no per-joint velocity limit field, so the velocity limit is the G1 datasheet value
    (32 rad/s for every actuated joint). Both are constants, so they are built once.
    """
    import re

    cached = getattr(env, "_ssr_joint_limits", None)
    if cached is not None:
        return cached
    asset = _asset(env, asset_cfg)
    names = list(asset.joint_names)
    n = len(names)
    effort = torch.full((n,), 25.0, device=env.device)
    try:
        for group in asset.cfg.articulation.actuators:
            limit = float(getattr(group, "effort_limit", 0.0) or 0.0)
            if limit <= 0.0:
                continue
            for expr in getattr(group, "target_names_expr", ()):
                for i, name in enumerate(names):
                    if re.fullmatch(expr, name) or re.search(expr, name):
                        effort[i] = limit
    except Exception:  # pragma: no cover - keep the datasheet default if the cfg shape changes
        pass
    velocity = torch.full((n,), 32.0, device=env.device)
    env._ssr_joint_limits = (velocity, effort)
    return env._ssr_joint_limits


def _command(env, command_name: str) -> torch.Tensor:
    return env.command_manager.get_command(command_name)


def _contact_flags(env, sensor_name: str, threshold: float) -> torch.Tensor:
    sensor: ContactSensor = env.scene[sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    return torch.max(force, dim=2)[0] > threshold


def _travel_direction(env, command):
    if getattr(env, "ssr_bidirectional", False):
        return command_direction(command)
    return torch.ones_like(command)


def _foot_swing_state(env, key: str, asset, feet_ids, contact: torch.Tensor,
                      command_name="base_velocity"):
    """Clearance and body-frame fore-aft travel of each foot **since it last left the ground**.

    Returns ``(travel, lift)``, both ``(N, 2)``:

    * ``lift`` -- world-z rise above the position the foot had on its last stance frame. Measuring
      against the **foot's own** last ground position (not against the other foot) matters on stairs:
      two feet standing on different treads are 0.06-0.12 m apart in z without either being lifted.
    * ``travel`` -- forward displacement in the body heading frame. Moving with the body cancels out,
      so only the foot's motion **relative to the torso** counts, which is what a step is.

    Two terms read the same physics, so each owns a private buffer (``key``); sharing one and
    advancing it twice per step is exactly bug B6 (``action_rate`` vs ``action_smoothness``).

    A stance foot re-anchors to its current position *after* the measurement, so a touchdown frame
    still reports the full liftoff -> landing travel; the anchor then freezes when the foot lifts.
    On ``episode_length_buf == 0`` the anchor is force-reset, so a teleport across a reset cannot be
    read as a 5 m step.
    """
    pos = asset.data.body_link_pos_w[:, feet_ids, :]                     # (N, 2, 3)
    anchor = getattr(env, f"_ssr_{key}_anchor", None)
    if anchor is None or anchor.shape != pos.shape:
        anchor = pos.clone()
    fresh = getattr(env, "episode_length_buf", None)
    if fresh is not None and fresh.shape == (pos.shape[0],):
        anchor = torch.where((fresh == 0).view(-1, 1, 1), pos, anchor)
    delta = pos - anchor
    anchor = torch.where(contact[..., None], pos, anchor)               # re-anchor stance feet
    setattr(env, f"_ssr_{key}_anchor", anchor)
    q = asset.data.root_link_quat_w
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    travel = torch.cos(yaw)[:, None] * delta[..., 0] + torch.sin(yaw)[:, None] * delta[..., 1]
    if getattr(env, "ssr_bidirectional", False):
        direction = _travel_direction(env, _command(env, command_name)[:, 0])[:, None]
        latched = getattr(env, f"_ssr_{key}_direction", direction.expand_as(travel))
        if fresh is not None:
            latched = torch.where((fresh == 0)[:, None], direction, latched)
        # Use the last stance command for the entire swing, including touchdown.
        travel = travel * latched
        setattr(env, f"_ssr_{key}_direction", torch.where(contact, direction, latched))
    return travel, delta[..., 2]


def _action_prev(env, key: str, lag: int) -> list[torch.Tensor]:
    """Previous ``lag`` actions for the term identified by ``key``, in its own ring buffer.

    AUDIT FIX 2026-11-19 15:25 (bug B6): ``action_rate`` and ``action_smoothness`` used to share one
    history helper that advanced on **every call**, so the second term of each step saw ``prev == a_t``
    and ``action_smoothness`` degenerated into a signed duplicate of ``action_rate`` (its true second
    difference was never evaluated). Each term now owns a private buffer, so the order of evaluation and
    the number of other terms cannot corrupt it. A fresh episode re-seeds its buffer with the current
    action, so the discontinuity across a reset is not charged.
    """
    action = env.action_manager.action
    buf = getattr(env, f"_ssr_{key}_hist", None)
    if buf is None or buf.shape != (lag + 1,) + action.shape:
        buf = action.unsqueeze(0).repeat((lag + 1,) + (1,) * action.dim())
        setattr(env, f"_ssr_{key}_hist", buf)
    prevs = [buf[i].clone() for i in range(lag)]
    for i in range(lag, 0, -1):
        buf[i] = buf[i - 1]
    buf[0] = action
    fresh = getattr(env, "episode_length_buf", None)
    if fresh is not None and fresh.shape == (action.shape[0],):
        reset = (fresh == 0).unsqueeze(-1)
        for i in range(lag + 1):
            buf[i] = torch.where(reset, action, buf[i])
        prevs = [torch.where(reset, action, p) for p in prevs]
    setattr(env, f"_ssr_{key}_hist", buf)
    return prevs


def track_lin_vel_xy(env, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``exp(-||v_xy - v_cmd_xy||^2 / sigma_v)``, weight 1.0."""
    vel = _asset(env, asset_cfg).data.root_link_lin_vel_b[:, :2]
    err = torch.sum(torch.square(vel - _command(env, command_name)[:, :2]), dim=1)
    return torch.exp(-err / SIGMA_V)


def track_lin_shortfall(
    env,
    command_name: str = "base_velocity",
    command_eps: float = 0.10,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Relative forward-speed shortfall ``clip(1 - v_x / v_cmd_x, 0, 1)``, penalty weight -0.5.

    **NOT in the paper** (added 2026-11-19 20:20 together with ``SIGMA_V`` 0.25 -> 0.10). Why it is
    needed: a Gaussian only has a usable gradient inside its core. With sigma_v = 0.10 the *measured*
    gait error on flat ground is 0.245-0.275 m/s at cmd 0.4-1.1, and on stairs it is larger, so
    ``exp(-err^2/sigma)`` is 0.03-0.5 there and almost flat; at cmd 1.1 the achievable speed (0.34)
    sits so far outside the core that the Gaussian contributes ~0 to the gradient in exactly the band
    where the robot must learn to go faster. An absolute-angle linear term ``clip(cmd - vx, 0, c)``
    does not fix that either: at cmd 1.1 the error 0.76 exceeds any sensible ``c``, so its slope is
    zero exactly there.

    The relative form has a constant positive slope ``w / cmd_x`` for every speed below the command
    and **zero above it**, which makes it structurally impossible to push the optimum past the
    command: when ``v_x >= cmd_x`` the term is 0, so the total tracking reward is
    ``exp(-||e||^2/sigma) <= 1`` with its unique maximum at ``v = cmd``.

    NaN safety (audited 2026-11-19 20:20): the naive ``1 - vx / cmd`` divides by zero whenever the
    command is zero, and ``clamp`` does **not** remove the NaN (all comparisons with NaN are False).
    A single NaN sample turns the batch-mean reward into NaN and silently destroys the policy. Hence
    the denominator is floored at ``command_eps`` *and* the term is gated to ``cmd > command_eps``,
    so the ratio is always ``(max(cmd, eps) - vx) / max(cmd, eps)`` -- bounded and finite.
    """
    asset = _asset(env, asset_cfg)
    v_x = asset.data.root_link_lin_vel_b[:, 0]
    cmd_x = _command(env, command_name)[:, 0]
    if getattr(env, "ssr_bidirectional", False):
        v_x = v_x * _travel_direction(env, cmd_x)
        cmd_x = cmd_x.abs()
    denom = torch.clamp(cmd_x, min=command_eps)          # never zero -> never inf/NaN
    short = torch.clamp((denom - v_x) / denom, 0.0, 1.0)  # 0 when v >= cmd, 1 when v <= 0
    active = (cmd_x > command_eps).float()                # zero command pays nothing
    return short * active


def track_ang_vel_z(env, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``exp(-(w_yaw - w_cmd)^2 / sigma_w)``, weight 0.8."""
    w = _asset(env, asset_cfg).data.root_link_ang_vel_b[:, 2]
    err = torch.square(w - _command(env, command_name)[:, 2])
    return torch.exp(-err / SIGMA_W)


def orientation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``exp(-||g_xy||^2 / sigma_g)`` -- torso upright, weight 0.5."""
    gravity = _asset(env, asset_cfg).data.projected_gravity_b[:, :2]
    return torch.exp(-torch.sum(torch.square(gravity), dim=1) / SIGMA_G)


def ang_vel_xy(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``exp(-||w_xy||^2 / sigma_w)`` -- suppress roll/pitch rate, weight 0.25."""
    w = _asset(env, asset_cfg).data.root_link_ang_vel_b[:, :2]
    return torch.exp(-torch.sum(torch.square(w), dim=1) / SIGMA_W)


def base_height(env, target_height: float = 0.74, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``exp(-(h_b - h_b^tar)^2 / sigma_h)``, weight 0.4.

    ``h_b`` is the root height above the terrain directly below it (fine 0.015 m field), which is the
    paper's "relative to the ground" definition. The paper's X2 target is 0.68 m; the G1 stands at
    ~0.74 m, so the cfg passes the G1 value.
    """
    from instinct_mj.rl.terrain_sampler import get_sampler

    asset = _asset(env, asset_cfg)
    root = asset.data.root_link_pos_w
    sampler = get_sampler(env, env.device)
    ground = sampler.foot_ground(root[:, None, :2])[:, 0]
    return torch.exp(-torch.square((root[:, 2] - ground) - target_height) / SIGMA_H)


def action_rate(env) -> torch.Tensor:
    """``(1/N)||a_t - a_{t-1}||^2``, weight -0.12 (private history, see ``_action_prev``)."""
    action = env.action_manager.action
    prev, = _action_prev(env, "action_rate", 1)
    return torch.sum(torch.square(action - prev), dim=1) / action.shape[1]


def action_smoothness(env) -> torch.Tensor:
    """``(1/N)||a_t - 2a_{t-1} + a_{t-2}||^2``, weight -0.06 (private history)."""
    action = env.action_manager.action
    prev, prev2 = _action_prev(env, "action_smoothness", 2)
    return torch.sum(torch.square(action - 2.0 * prev + prev2), dim=1) / action.shape[1]


def dof_velocity(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(1/N)||theta_dot / theta_dot_max||^2``, weight -0.96."""
    asset = _asset(env, asset_cfg)
    _, _ = _limits(env, asset_cfg)
    limits = torch.clamp(_limits(env, asset_cfg)[0], min=1e-3)
    ratio = asset.data.joint_vel / limits
    return torch.sum(torch.square(ratio), dim=1) / ratio.shape[1]


def dof_torque(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(1/N)||tau / tau_max||^2``, weight -0.6."""
    asset = _asset(env, asset_cfg)
    limits = torch.clamp(_limits(env, asset_cfg)[1], min=1e-3)
    torque = asset.data.qfrc_actuator  # joint-space actuator force (``joint_torques`` is ambiguous)
    ratio = torque / limits
    return torch.sum(torch.square(ratio), dim=1) / ratio.shape[1]


def dof_deviation(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(1/N)||theta - theta_def||_1``, weight -1.8."""
    asset = _asset(env, asset_cfg)
    return torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1) / asset.data.joint_pos.shape[1]


def dof_pos_limits(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(1/N)||1(theta outside [theta_min, theta_max])||_1``, weight -1.5."""
    asset = _asset(env, asset_cfg)
    q = asset.data.joint_pos
    limits = asset.data.joint_pos_limits
    out = (q < limits[..., 0]) | (q > limits[..., 1])
    return out.float().sum(dim=1) / q.shape[1]


def dof_vel_limits(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(1/N)||1(|theta_dot| > theta_dot_max)||_1``, weight -6.0."""
    asset = _asset(env, asset_cfg)
    out = torch.abs(asset.data.joint_vel) > _limits(env, asset_cfg)[0]
    return out.float().sum(dim=1) / asset.data.joint_vel.shape[1]


def dof_torque_limits(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(1/N)||1(|tau| > tau_max)||_1``, weight -6.0."""
    asset = _asset(env, asset_cfg)
    torque = asset.data.qfrc_actuator
    out = torch.abs(torque) > _limits(env, asset_cfg)[1]
    return out.float().sum(dim=1) / torque.shape[1]


def stand_still(env, command_name: str = "base_velocity", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``(1/N)||theta - theta_def||_1 * 1(||u_t|| <= eps)``, weight -0.12."""
    asset = _asset(env, asset_cfg)
    deviation = torch.sum(torch.abs(asset.data.joint_pos - asset.data.default_joint_pos), dim=1)
    deviation = deviation / asset.data.joint_pos.shape[1]
    cmd = _command(env, command_name)
    still = (torch.linalg.vector_norm(cmd, dim=1) <= EPS_COMMAND).float()
    return deviation * still


def single_support(
    env,
    sensor_name: str = "contact_forces",
    command_name: str = "base_velocity",
    contact_threshold: float = 1.0,
    stairs_scale: float = 1.0,
) -> torch.Tensor:
    """``1[exists t' in [t-0.2s, t] with n_con(t') = 1]``, weight 0.2.

    The 0.2 s window is kept in a small ring buffer on the env.

    2026-11-19 20:20 (user request): the ``OR ||u_t|| <= eps`` branch is **removed**. It paid a full
    +1.0 (0.2 raw, +0.004/step) whenever the command was <= 0.15 m/s -- a gradient-free bonus on the
    exact behaviour the stillness terms exist to remove (measured: it offset ~30% of their cost), and
    it made the paper term unable to distinguish "standing" from "walking". The metric itself is
    unchanged for walking: the recent-single-support window is the same. ``command_name`` is kept in
    the signature so existing cfgs keep loading, but is no longer read.
    """
    contact = _contact_flags(env, sensor_name, contact_threshold)
    window = int(round(SINGLE_SUPPORT_WINDOW / 0.02))  # control step = 0.02 s
    buf = getattr(env, "_ssr_single_support_buf", None)
    if buf is None or buf.shape != (window, contact.shape[0]):
        buf = torch.zeros((window, contact.shape[0]), device=contact.device)
        env._ssr_single_support_buf = buf
    buf = torch.roll(buf, shifts=1, dims=0)
    buf[0] = (contact.sum(dim=1) == 1).float()
    env._ssr_single_support_buf = buf
    out = buf.max(dim=0).values
    # P1 (2026-11-19 14:15): on the stair columns this paper term duplicates ``single_support_stairs``
    # (weight 0.8) -- the two together paid up to 1.0 raw (~57% of the whole task reward) for the same
    # behaviour, which is what taught v70 to march in place (alt 0.71-0.92 with only 1-5 treads and
    # 154-182 landings per trial). ``stairs_scale`` lets the cfg suppress it on stairs while keeping it
    # on flat; at zero command it was also a gradient-free +0.004/step that offset 30% of the stillness
    # penalties.
    if stairs_scale != 1.0:
        stairs = (env.scene.terrain.terrain_types != 0)
        out = torch.where(stairs, out * float(stairs_scale), out)
    return out


def impact_velocity(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``sum_i v_{z,i}^2 * c_i`` -- vertical foot speed while in contact, weight -1.3."""
    asset = _asset(env, asset_cfg)
    contact = _contact_flags(env, sensor_name, contact_threshold).float()
    vz = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]
    return torch.sum(torch.square(vz) * contact, dim=1)


def contact_slippage(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``sum_i ||v_{xy,i}||^2 * c_i`` -- horizontal foot speed while in contact, weight -0.2."""
    asset = _asset(env, asset_cfg)
    contact = _contact_flags(env, sensor_name, contact_threshold).float()
    vxy = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(torch.sum(torch.square(vxy), dim=-1) * contact, dim=1)


def swing_back_penalty(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    ),
) -> torch.Tensor:
    """``sum_i max(0, -v_rel_x,i)^2 * 1[airborne]`` -- penalise the swing foot drifting BACKWARD. NOT in the paper.

    Why (measured 2026-11-19 22:10 on v76/model_8500, 96 envs x 240 steps): **34 % of the airborne time the
    foot moves backwards** at -0.60..-0.78 m/s before being whipped forward at +1.04..+1.52 m/s. No term in
    the 29-term set prices that: the phase-split reward accounting shows the trailing phase earns **2.51**
    raw/step vs 2.67 in the leading phase (94 %), because every body-level term keeps paying and
    ``single_support_stairs``/``single_support`` pay for "a foot is off the ground" regardless of direction,
    while ``stride_length`` only settles the NET displacement at touchdown (so "back 5 cm then forward 30 cm"
    scores full marks). Squared form: it is 0 at rest (standing is free) and 0 for any forward swing, so it
    cannot fight the stride term; the quadratic keeps the gradient proportional to how bad the drag is.

    Measured magnitudes: at the observed -0.7 m/s drag the raw value is 0.49 per trailing foot and the term
    fires on ~34 % of frames -> ~0.17 raw/step, which is the amount needed to push the trailing phase below
    the stance phase (2.51 -> 2.34 vs 2.42 stance).
    """
    asset = _asset(env, asset_cfg)
    contact = _contact_flags(env, sensor_name, contact_threshold)
    root_v = asset.data.root_link_lin_vel_w[:, None, :]
    rel = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :] - root_v
    q = asset.data.root_link_quat_w
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    rel_x = torch.cos(yaw)[:, None] * rel[..., 0] + torch.sin(yaw)[:, None] * rel[..., 1]
    if getattr(env, "ssr_bidirectional", False):
        direction = _travel_direction(env, _command(env, "base_velocity")[:, 0])[:, None]
        latched = getattr(env, "_ssr_swing_velocity_direction", direction.expand_as(rel_x))
        anchor = contact | (env.episode_length_buf == 0)[:, None]
        direction = torch.where(anchor, direction, latched)
        env._ssr_swing_velocity_direction = direction
        rel_x = rel_x * direction
    # ``max=2.0``: defensive clamp. A single physics glitch (body teleport, solver blow-up) can report a
    # foot speed of thousands of m/s, and squaring that produced -4390 / -1799 reward spikes in training
    # (iter 9942 and 10082). A real swing never exceeds ~2 m/s, so the clamp costs nothing.
    back = torch.clamp(-rel_x, min=0.0, max=2.0)
    return torch.sum(torch.square(back) * (~contact).float(), dim=1)


def foot_landing_soft(
    env,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    min_air: float = 0.12,
    min_travel: float = 0.06,
    travel_ref: float = 0.16,
    vz_ref: float = 0.50,
    tread_tol: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    ),
) -> torch.Tensor:
    """Reward a **soft touchdown on a real surface**: ``exp(-(v_z^- / vz_ref)^2) * step_frac``, once per landing.

    User request 2026-11-19 22:23: the robot should not *stomp*, especially on the stair treads. Design points:

    Calibration (measured 2026-11-19 22:40 on v76/model_8500, 96 envs x 160 steps): the policy lands with a
    **descent speed of 0.66-0.93 m/s median** (p90 1.3-1.6 m/s) -- that is the stomp the user hears. With
    ``vz_ref = 0.5`` a 0.3 m/s landing scores 0.70, the current 0.75 m/s scores 0.11, and a 1.0 m/s slam scores
    0.02, so the kernel has a usable gradient exactly in the measured band; unbounded punishment of the worst
    landings is already provided by ``impact_velocity`` (quadratic, -0.6).

    * **Landing speed is sampled one frame BEFORE contact** (``vz_prev``), because on the touchdown frame the
      solver has already killed the vertical velocity -- reading it there would pay every landing equally.
      ``v_z^- = max(0, -min(v_z, v_z_prev))`` is the downward speed of the approach.
    * **Only a real step pays**: the term fires on the contact rising edge, requires ``air >= min_air``
      (0.12 s) and ``travel >= min_travel`` (0.06 m) *and* scales linearly with ``travel / travel_ref``.
      Micro-steps ("碎步") therefore earn at most ``0.06/0.16 = 0.37`` of a full step, and shuffling in place
      (travel ~0) earns nothing -- without this factor a soft 2 cm tap would collect the same bonus as a
      genuine tread-to-tread step.
    * **Only a real surface pays**: the foot's sole point (``SOLE_OFFSET_Z = -0.035`` below the
      ankle_roll_link frame, bare foot) must sit within ``tread_tol`` of the ground/tread height under it
      (``sampler._foot_ground``). Landing on a riser edge, on the other foot or in mid-air fails the check.
    * Gated on ``cmd_x > command_eps`` so the zero-command stillness regime is untouched.
    """
    asset = _asset(env, asset_cfg)
    feet_ids = asset_cfg.body_ids
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force_history[:, :, -1, :] if sensor.data.force_history.dim() == 4 else sensor.data.force
    contact = torch.linalg.vector_norm(force, dim=-1) > contact_threshold
    n = contact.shape[0]
    dt = float(getattr(env, "step_dt", 0.02))

    prev = getattr(env, "_ssr_softland_contact", None)
    air = getattr(env, "_ssr_softland_air", None)
    vz_prev = getattr(env, "_ssr_softland_vz", None)
    if prev is None or prev.shape != contact.shape:
        prev = contact.clone()
        air = torch.zeros(contact.shape, device=contact.device)
        vz_prev = torch.zeros((n, len(feet_ids)), device=contact.device)
    fresh = getattr(env, "episode_length_buf", None)
    fresh_mask = (fresh == 0) if (fresh is not None and fresh.shape == (n,)) else None
    if fresh_mask is not None:
        air = torch.where(fresh_mask[:, None], torch.zeros_like(air), air)

    touchdown = contact & (~prev)
    if fresh_mask is not None:
        touchdown = touchdown & (~fresh_mask)[:, None]

    vz = asset.data.body_link_lin_vel_w[:, feet_ids, 2]
    descent = torch.clamp(-torch.minimum(vz, vz_prev), min=0.0)
    travel, _lift = _foot_swing_state(env, "softland", asset, feet_ids, contact, command_name)

    feet = asset.data.body_link_pos_w[:, feet_ids, :]
    from instinct_mj.rl.terrain_sampler import get_sampler

    sampler = get_sampler(env, env.device)
    ground = sampler._foot_ground(feet[..., :2])
    on_surface = (torch.abs(feet[..., 2] + SOLE_OFFSET_Z - ground) < tread_tol).float()

    step_frac = torch.clamp(travel / max(float(travel_ref), 1e-3), min=0.0, max=1.0)
    soft = torch.exp(-torch.square(descent / max(float(vz_ref), 1e-3)))
    gate = (
        touchdown.float()
        * (air >= float(min_air)).float()
        * (travel >= float(min_travel)).float()
        * on_surface
    )
    cmd = _command(env, command_name)
    vx_cmd = cmd[:, 0]
    if getattr(env, "ssr_bidirectional", False):
        vx_cmd = vx_cmd.abs()
    active = (vx_cmd > command_eps).float()
    out = torch.sum(soft * step_frac * gate, dim=1) * active

    setattr(env, "_ssr_softland_contact", contact.clone())
    setattr(env, "_ssr_softland_air", torch.where(contact, torch.zeros_like(air), air + dt))
    setattr(env, "_ssr_softland_vz", vz.clone())
    return out


def feet_air_time_penalty(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
) -> torch.Tensor:
    """``sum_i max(t_air,i - t_air^tar, 0) * c_i^first`` -- penalise over-long swing on the first contact.

    Note the paper's sign: this is a *penalty* for excessively long air time (weight -2.0), the opposite
    of the "reward long steps" term this repo used before.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    # CONTINUOUS penalty (2026-11-19 11:50): the previous version charged the excess only on the first
    # contact after the swing (``first = contact & ~prev``), so a foot that kept **dangling** -- never
    # landing inside the episode -- was never charged at all. Combined with ``single_support_stairs``
    # (which pays whenever exactly one foot is in contact) that made "hang one leg, shuffle forward on the
    # other" a profitable strategy: measured 1.0% of samples had one foot above 0.5 s air time with the
    # other in contact. Charging every step makes the hang cost accumulate instead of being free.
    excess = torch.clamp(air - TARGET_AIR_TIME, min=0.0)
    return torch.sum(excess, dim=1)


def feet_stumble(
    env,
    sensor_name: str = "contact_forces",
    ratio: float = 3.0,
) -> torch.Tensor:
    """``sum_i 1(||F_{xy,i}|| > 3|F_{z,i}|)``, weight -2.0."""
    sensor: ContactSensor = env.scene[sensor_name]
    force = sensor.data.force_history[:, :, -1, :] if sensor.data.force_history.dim() == 4 else sensor.data.force
    fxy = torch.linalg.vector_norm(force[..., :2], dim=-1)
    fz = torch.abs(force[..., 2])
    return torch.sum((fxy > ratio * fz).float(), dim=1)


def feet_lateral_distance(
    env,
    min_distance: float = MIN_LATERAL_DISTANCE,
    near_distance: float = 0.18,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    ),
) -> torch.Tensor:
    """``exp(min(d_y - d_y^min, 0) / sigma_d) * 1[cmd_x > eps]`` -- paper term, restored 2026-11-20.

    Rewards keeping the ankles ``d_y >= min_distance`` apart, decaying exponentially on a 3 cm scale
    below it. Three changes from the version that was deleted on 2026-11-19 22:30 (user request):

    * **torso frame, not world frame.** The old body measured ``body_link_pos_w[..., 1]``, so any yaw
      mixed the fore-aft step into the "lateral" distance (at 30 deg yaw a 0.25 m stride reads as
      0.125 m of lateral separation) and the term silently changed meaning whenever the robot turned.
      Here the relative foot position is rotated into the torso frame with the root yaw.
    * **command gate.** The old term paid at ``cmd = 0`` as well, so standing still with a wide stance
      collected it. Now it is active only under a forward command, like every other gait term.
    * **explicit ``body_names``.** The old default ``SceneEntityCfg("robot")`` left ``body_ids``
      unresolved, so a direct call would have compared body 0 with body 1 of the whole robot.

    **Kernel change 2026-11-21 22:30 (user request, "换核"): linear ramp, not an exponential well.**
    The exp version scored ``exp(min(d - 0.28, 0) / 0.03)``: at the stance the policy actually walks
    (14-16 cm, measured on v86/model_20000) it paid 0.0017/step with a gradient of 0.0004/cm, i.e. it
    was numerically dead exactly where it was needed and only woke up above 19 cm. Audit
    (``docs/STAIRS_PPO.md`` "20:50 走钢丝审计") priced the asymmetry: widening to 28 cm was worth at
    most +0.078/step while staying narrow earned +0.27/step through ``track_lin_vel_xy`` (a narrow
    stance needs less lateral weight shift, so velocity tracking is steadier) -- a 3.5:1 preference
    for the tightrope gait. The ramp below has a constant gradient (1/ramp_width) from
    ``near_distance`` to ``min_distance``, so the policy always gets a signal to widen:

    ``r = clamp((d_y - near_distance) / (min_distance - near_distance), 0, 1) * 1[cmd_x > eps]``

    With ``near_distance = 0.18``, ``min_distance = 0.28`` and weight 0.3: 16 cm -> 0, 22 cm -> 0.12,
    28 cm -> 0.3/step (vs 0.078 max before, i.e. ~4x the ceiling). Expected price: every 3 cm of extra
    width costs ~0.02/step of ``track_lin_vel_xy``, so the task reward drops first and the commanded
    speed may settle near 0.35-0.40 m/s instead of 0.44.
    """
    asset = _asset(env, asset_cfg)
    pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
    rel = pos - asset.data.root_link_pos_w[:, None, :]
    q = asset.data.root_link_quat_w
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    y_b = -torch.sin(yaw)[:, None] * rel[..., 0] + torch.cos(yaw)[:, None] * rel[..., 1]
    d_y = (y_b[:, 0] - y_b[:, 1]).abs()
    # NaN audit: never divide by 0, and keep the ramp finite if the caller passes a degenerate pair.
    span = max(float(min_distance) - float(near_distance), 1e-3)
    value = torch.clamp((d_y - float(near_distance)) / span, min=0.0, max=1.0)
    cmd = _command(env, command_name)
    return value * (cmd[:, 0].abs() > command_eps).float()


def forward_progress(
    env,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Linear forward-progress reward, active only under a forward command.

    **This term is NOT part of the paper's Table 6** -- it is an explicit addition documented in
    ``docs/STAIRS_PPO.md`` (2026-11-17). Why it exists: the paper's tracking reward is a Gaussian in
    the velocity error, so around a 0.2-0.6 m/s error (the regime every from-scratch run sits in) its
    value is 0.24-0.85 with a *broad, flat* region, and six consecutive from-scratch runs
    (v26..v32) settled on "stand still": the deterministic policy's forward velocity stayed at
    0.01-0.15 m/s while the command was 0.4-0.6 m/s. The measured advantage of standing is not tiny,
    but the *gradient* near v = 0 is weak compared with the risk of terminating.

    ``r = clamp(v_x, 0, cmd_x) / max(cmd_x, 0.1)`` is linear in v_x, so its slope at v_x = 0 is the
    largest possible (``1/cmd_x``), and it is capped at 1 when the robot reaches the commanded speed --
    no incentive to overspeed, and no reward at all when the command is ~0.
    """
    asset = _asset(env, asset_cfg)
    v_x = asset.data.root_link_lin_vel_b[:, 0]
    cmd = _command(env, command_name)[:, 0]
    if getattr(env, "ssr_bidirectional", False):
        v_x = v_x * _travel_direction(env, cmd)
        cmd = cmd.abs()
    denom = torch.clamp(cmd, min=0.1)
    active = (cmd > command_eps).float()
    progress = torch.clamp(v_x, min=0.0) .clamp(max=denom)
    return progress / denom * active


def tilt_linear(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """``||g_xy||`` -- linear tilt penalty, **not in the paper** (added 2026-11-17).

    Why: the paper's ``orientation`` reward is a Gaussian with ``sigma_g = 0.01``, so it is worth
    0.885 at 2 deg, 0.144 at 8 deg, 0.049 at 10 deg and **exactly 0 from ~15 deg on** while its gradient
    dies with it (|dr/dg| = 0.06 at 15 deg, 6e-4 at 20 deg). Measured on v40/model_1000 the torso sits
    at -15.7 deg pitch *and* the orientation term is only 0.095/0.5, i.e. the reward is already
    saturated: nothing pushes a large lean back. That is the " torso leans backwards" seen in play
    (and it costs the depth camera its forward view). A linear term keeps a constant restoring force
    at any tilt, so the policy can no longer park in the saturated zone.
    """
    gravity = _asset(env, asset_cfg).data.projected_gravity_b[:, :2]
    return torch.linalg.vector_norm(gravity, dim=-1)


def still_displacement(
    env,
    command_name: str = "base_velocity",
    fade: float = STILL_FADE,
    max_disp: float = 0.30,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``gate * clamp(||p_xy - p_ref||, 0, max_disp)`` -- penalise slow **position** creep. NOT in the paper.

    Analysis section 5, point 3: the reward previously contained no position term at all, so the measured
    10 cm / 2 s creep (5 cm/s) was almost invisible -- only its velocity appeared, and that velocity term
    is flat near zero (Gaussian sigma_v = 0.25). This term measures the displacement itself.

    ``p_ref`` follows the robot while the stand-still gate is zero (i.e. while it is being commanded to
    move) and **freezes** at the position where the command drops to zero, so the penalty is exactly
    "how far did you wander after being asked to stop". Applied on every terrain (inactive once the
    command exceeds 0.08 m/s, so stairs climbing and walking are untouched).
    """
    asset = _asset(env, asset_cfg)
    p = asset.data.root_link_pos_w[:, :2]
    cmd = _command(env, command_name)
    gate = _still_gate(cmd, fade)
    ref = getattr(env, "_ssr_still_ref", None)
    if ref is None or ref.shape != p.shape:
        ref = p.clone()
        env._ssr_still_ref = ref
    moving = (gate < 1e-3).unsqueeze(-1)
    ref = torch.where(moving, p, ref)
    # AUDIT FIX (2026-11-19 12:25): a reset teleports the robot back to the spawn, so a frozen reference
    # would charge the teleport distance (saturated at max_disp) for every standing env right after a
    # reset. Re-anchor the reference on the first step of each episode.
    fresh = getattr(env, "episode_length_buf", None)
    if fresh is not None and fresh.shape == (p.shape[0],):
        ref = torch.where((fresh == 0).unsqueeze(-1), p, ref)
    env._ssr_still_ref = ref
    disp = torch.linalg.vector_norm(p - ref, dim=1)
    return gate * torch.clamp(disp, max=max_disp)


def cross_step(
    env,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    riser: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    ),
) -> torch.Tensor:
    """Continuous **cross-step** reward: the two feet must be on *different* treads. NOT in the paper.

    Why this replaces the event form (``valid_step_bonus``): that term only fires when a foot lands on
    a tread at least ``tread_tol`` above the other foot, which is exactly the behaviour it is supposed
    to teach -- so it can never bootstrap. Measured on v43/model_7500 over 120 steps: only **4.1%** of
    new contacts qualified and the inter-foot tread difference was 0.0000 m in **97%** of steps, i.e.
    the robot alternates *feet* but keeps both on the *same* tread (a hop gait). The rubric 1.1 asks
    for "foot 1 to step 1, foot 2 to step 2", which is literally |h_L - h_R| ~= one riser.

    ``r = clip(|h_L - h_R| / riser, 0, 1)`` while the forward command is non-zero: it is continuous, it
    fires from the first step, and it is maximised exactly by the alternating cross-step pattern.
    """
    asset = _asset(env, asset_cfg)
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
    from instinct_mj.rl.terrain_sampler import get_sampler

    sampler = get_sampler(env, env.device)
    h = sampler._foot_ground(feet[..., :2])          # (N, 2) sole-centre tread heights
    separation = (h[:, 0] - h[:, 1]).abs()
    cmd = _command(env, command_name)
    active = (cmd[:, 0] > command_eps).float()
    # NaN audit: ``riser`` comes from the cfg -> floor it before dividing.
    return torch.clamp(separation / max(float(riser), 1e-3), max=1.0) * active


def same_tread_penalty(
    env,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    rise: float = 0.06,
    fraction: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    ),
) -> torch.Tensor:
    """Penalise **both feet standing on the same tread** while moving. NOT in the paper.

    This is the direct inverse of the required gait (user directive 2026-11-18: "I need mode B, not
    mode A"). Mode A = foot1 -> step1, foot2 -> **step1**, foot1 -> step2, foot2 -> step2 (both feet
    share a tread and the body hops one step at a time); mode B = foot1 -> step1, foot2 -> **step2**,
    foot1 -> step3 (each foot owns a tread, so at any instant the two sole heights differ by one
    riser). Measured on the v43 policy the inter-foot tread gap is 0.0000 m in 97% of steps, i.e. pure
    mode A.

    ``r = 1[cmd_x > eps] * 1[|h_L - h_R| < fraction * rise]`` -- positive magnitude, used with a
    negative weight. Gated on the command so standing still is not punished.
    """
    asset = _asset(env, asset_cfg)
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
    from instinct_mj.rl.terrain_sampler import get_sampler

    sampler = get_sampler(env, env.device)
    h = sampler._foot_ground(feet[..., :2])
    gap = (h[:, 0] - h[:, 1]).abs()
    cmd = _command(env, command_name)
    # stair columns only: on flat the gap is always 0, so an ungated penalty would fire whenever the
    # robot walks on flat ground and swamp the task reward (measured: -0.020/step vs task 0.014).
    stairs = (env.scene.terrain.terrain_types != 0).float()
    active = (cmd[:, 0] > command_eps).float() * stairs
    return (gap < fraction * rise).float() * active


def dof_vel_still(
    env,
    command_name: str = "base_velocity",
    fade: float = STILL_FADE,
    ref: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``(1/N)*sum|qdot_lpf| / ref`` weighted by the continuous stand-still gate. NOT in the paper.

    Two changes from the previous version (analysis section 5, 2026-11-19 12:10):
    * the velocity is **low-pass filtered** (``_lpf_joint_vel``) so the term measures the policy's
      oscillation rather than the ~10 rad/s action noise (previously a 14:1 noise-to-signal ratio);
    * the hard ``||cmd|| <= eps`` indicator is replaced by the **continuous** ``_still_gate`` so the
      penalty varies inside the batch (commands >= 0.08 m/s are still completely free, i.e. walking and
      stair climbing are unaffected).
    """
    asset = _asset(env, asset_cfg)
    qd = _lpf_joint_vel(env, asset).abs()
    cmd = _command(env, command_name)
    # NaN audit: ``ref`` comes from the cfg -> floor it (0 would divide by zero).
    return torch.sum(qd, dim=1) / qd.shape[1] / max(float(ref), 1e-3) * _still_gate(cmd, fade)


def dof_acc_still(
    env,
    command_name: str = "base_velocity",
    fade: float = STILL_FADE,
    ref: float = QDD_REF,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """``(1/N)*sum|qddot_lpf| / ref`` weighted by the continuous stand-still gate. NOT in the paper.

    The acceleration is now the finite difference of the **low-pass filtered** velocity (previously the
    raw ``joint_acc``, whose per-step value is entirely action noise at 50 Hz), and the gate is the same
    continuous weight as ``dof_vel_still``. Must be evaluated after ``dof_vel_still`` in the same step so
    that ``_ssr_qd_lpf_prev`` is the previous step's filtered value (the manager keeps insertion order).
    """
    asset = _asset(env, asset_cfg)
    qd_signed = _lpf_joint_vel(env, asset)
    prev = getattr(env, "_ssr_qd_lpf_prev", qd_signed)
    dt = max(float(getattr(env, "step_dt", 0.02)), 1e-6)   # NaN audit: never divide by 0
    # AUDIT FIX: the difference must be taken on the SIGNED filtered velocity (taking |q| first throws
    # away the direction and halves the measured acceleration of a back-and-forth oscillation).
    acc = (qd_signed - prev).abs() / dt
    cmd = _command(env, command_name)
    return torch.sum(acc, dim=1) / acc.shape[1] / max(float(ref), 1e-3) * _still_gate(cmd, fade)


def hold_velocity(
    env,
    command_name: str = "base_velocity",
    fade: float = STILL_FADE,
    yaw_weight: float = 0.5,
    flat_only: bool = True,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """**Linear** base-velocity penalty while the command is ~zero. NOT in the paper.

    Why: the paper's ``track_lin_vel_xy`` is a Gaussian with ``sigma_v = 0.25``, so a 5 cm/s creep
    costs only ``1 - exp(-0.05^2/0.25) = 0.01`` of that term -- 2e-4 per step, i.e. free. Measured on
    v50/model_9000 the joint-level still terms had already cut joint velocity by 40% and base speed by
    43% (0.0898 -> 0.0511 m/s), yet the 2 s drift stayed at 9.2 cm: the residual is a *slow whole-body
    translation* that a Gaussian tracker cannot see and that joint penalties cannot reach.

    ``r = (||v_b,xy|| + yaw_weight * |omega_z|) * 1[||u_t|| <= eps]`` -- linear, so its gradient does
    not vanish at the origin. Gated at ``eps = 0.05`` (12.2% of samples are true zeros, 7.5% lie in the
    (0.05, 0.15) band that must keep walking); the same threshold as the other still terms.
    """
    asset = _asset(env, asset_cfg)
    v = asset.data.root_link_lin_vel_b
    w = asset.data.root_link_ang_vel_b
    cmd = _command(env, command_name)
    # continuous gate (2026-11-19 12:10): commands >= 0.08 m/s are free, as before with eps = 0.02,
    # but the graded weight gives the term variance inside the batch.
    still = _still_gate(cmd, fade)
    # DEVIATION form (2026-11-18 22:20): penalise the distance to the *commanded* velocity, not the raw
    # speed. v51 used the raw speed with a 0.05 gate and climbing collapsed (stairs 5/8 -> 0/8): the
    # stairs command law samples v_fwd ~ U(0, 1.2), so many samples are "slow but must still climb" and
    # the raw-speed form charged them for moving at all. With the deviation form a small command is
    # free to track, and only *uncommanded* motion is punished.
    speed = torch.linalg.vector_norm(v[:, :2] - cmd[:, :2], dim=1) + yaw_weight * (
        w[:, 2] - cmd[:, 2]
    ).abs()
    if flat_only:
        # 2026-11-19 02:45: measured A/B -- v57 (barefoot, no hold_velocity) = 6/8 at level 0, while the
        # same lineage with this term sank to 0/8. Zero-command standing only matters on flat ground, so
        # the term is restricted to the flat column and the stairs are left untouched.
        speed = speed * (env.scene.terrain.terrain_types == 0).float()
    return speed * still


def alternating_step(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    wrong_foot_scale: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward **foot-order alternation**: +1 when the foot that just landed differs from the previous
    landing foot, -``wrong_foot_scale`` when the same foot lands twice in a row. NOT in the paper.

    Why this exists (2026-11-19 04:50): with the terrain curriculum fixed and the policy training at
    level 0, v65/model_7500 climbs **9-14 treads** on both directions but the evaluation still fails on
    the alternation metric ``alt`` (0.45-0.67, the rubric wants >=0.7). The earlier attempts to shape
    this used *tread heights* (``valid_step`` / ``cross_step``), which the policy could satisfy by
    parking one foot on a higher step (measured: legasym 0.45-1.03) or which never fired at all.
    This term looks only at the **landing order**, so it cannot be satisfied by a static stance: it is
    measured at each new contact and pays exactly the quantity the rubric asks for (foot1 -> step1,
    foot2 -> step2, foot1 -> step3 ...).
    """
    force = env.scene[sensor_name].data.force_history
    contact = torch.linalg.vector_norm(force, dim=-1).max(dim=2)[0] > contact_threshold
    prev = getattr(env, "_alt_prev_contact", None)
    prev_foot = getattr(env, "_alt_prev_foot", None)
    n = contact.shape[0]
    if prev_foot is None or prev_foot.shape != (n,):
        prev_foot = torch.full((n,), -1, dtype=torch.long, device=contact.device)
        env._alt_prev_foot = prev_foot
    reward = torch.zeros(n, device=contact.device)
    if prev is not None and prev.shape == contact.shape:
        new = contact & (~prev)
        landed_left = new[:, 0]
        landed_right = new[:, 1]
        only_one = landed_left ^ landed_right          # both feet at once is ambiguous -> ignore
        foot = landed_right.long()                     # 0 = left, 1 = right
        have_prev = prev_foot >= 0
        same = have_prev & only_one & (foot == prev_foot)
        other = have_prev & only_one & (foot != prev_foot)
        reward = other.float() - wrong_foot_scale * same.float()
        prev_foot = torch.where(only_one, foot, prev_foot)
        env._alt_prev_foot = prev_foot
    env._alt_prev_contact = contact.clone()
    return reward


def single_support_stairs(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    min_lift: float = 0.06,
    air_target_flat: float = 0.28,
    air_target_stairs: float = 0.40,
    air_sigma: float = 0.10,
    min_lateral: float = 0.04,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    ),
) -> torch.Tensor:
    """Reward **exactly one foot in contact, with the other foot actually lifted**, while climbing.

    NOT in the paper.

    Why (2026-11-19 07:30): the rubric wants foot1 -> step1, foot2 -> step2, foot1 -> step3, i.e. a
    walking gait in which the body is supported by one foot at a time. Measured on v65/v68 the robot
    climbs 9-14 treads but its alternation metric stays at 0.45-0.61 because it spends large stretches
    in **double support on the same tread** (the "two feet per step" pattern). Two earlier attempts to
    shape this from the landing side were exploited (``cross_step`` -> park one foot higher;
    ``alternating_step`` -> hop on one leg), because both were scored on *events*.

    This term is a per-step state, gated to the stair columns and a non-zero forward command.

    2026-11-19 20:20 (user request): add a **clearance gate** ``lift >= min_lift`` (6 cm) on the
    airborne foot. Measured on v75/model_8000, the 1 N contact threshold made this term fire on 87% of
    the steps while the "airborne" foot was only **3.2 cm** above the tread it left and being dragged
    backwards at -0.36 m/s relative to the torso -- 0.70 raw/step, ~45% of the stair reward, paid for
    skimming rather than stepping. Real swings in the same trace lift 12.6-16.8 cm, so 6 cm sits
    between the two regimes with a wide margin (and it is measured against the foot's **own** last
    ground position, so standing on two different treads cannot fake it).

    2026-11-20 12:05 (user request "补充两个门 抑制走钢丝步 及其滞空"): the flat 0.8/frame payment
    was the root cause of both pathologies. It now passes through two gates:
    * **A, air-time bell** -- see the comment at ``bell`` below. Payment peaks at a normal swing
      duration (flat 0.28 s, stairs 0.40 s) and decays on both sides, so hovering past the target
      *loses* money instead of earning the same rate until the 0.45 s cliff.
    * **B, lateral ownership** -- the two feet must straddle the body midline, so the swing foot may
      no longer pass inside the stance foot ("tightrope" gait). Measured median offset on
      v79/model_12500 was -0.082 m INSIDE the stance foot.
    """
    force = env.scene[sensor_name].data.force_history
    contact = torch.linalg.vector_norm(force, dim=-1).max(dim=2)[0] > contact_threshold
    one = contact.sum(dim=1) == 1
    airborne = (~contact).float()
    asset = _asset(env, asset_cfg)
    _, lift = _foot_swing_state(env, "ss_stairs", asset, asset_cfg.body_ids, contact)
    lift_air = (lift * airborne).sum(dim=1)              # exactly one airborne ⇒ its lift
    hoisted = lift_air >= float(min_lift)
    # GATE A (2026-11-20 12:05, user request "抑制滞空"): the previous form paid a FLAT 0.8 for every
    # frame in which the airborne foot was >= 6 cm up and t_air <= 0.45 s, so a swing's income grew
    # linearly with its duration and only stopped at the 0.45 s cliff -- measured on v79/model_12500,
    # 45.7 % of flat swings lasted > 0.35 s and p90 was 0.62 s. The bell peaks at a normal swing
    # duration and DECAYS on both sides: flat t* = 0.28 s, stairs t* = 0.40 s (0.26 m tread at 0.3 m/s
    # means a real stair swing is ~0.4 s, so it must not be trimmed), sigma = 0.10 s. Per-swing income
    # is now bounded by sqrt(2*pi)*sigma = 0.25 s worth of frames (was a 0.45 s cap) and past t* the
    # marginal payment is negative.
    air = env.scene[sensor_name].data.current_air_time                # [B, 2]
    stairs_mask = env.scene.terrain.terrain_types != 0
    t_star = torch.where(
        stairs_mask,
        torch.full_like(air[:, 0], float(air_target_stairs)),
        torch.full_like(air[:, 0], float(air_target_flat)),
    )
    sigma = max(float(air_sigma), 1e-3)                              # NaN audit: never divide by 0
    bell = torch.exp(-0.5 * torch.square((air - t_star[:, None]) / sigma))
    bell_air = (bell * airborne).sum(dim=1)
    # GATE B (same request, "抑制走钢丝步"): no term in the 29-term set measures lateral foot placement
    # any more (the paper's feet_lateral_distance 0.08 was removed on 2026-11-19 22:30), so the stance
    # width is a free variable and the swing foot drifts inside the stance foot. Order-independent
    # test (it does not rely on the body-id order): the two feet must be on OPPOSITE sides of the body
    # midline and separated by >= min_lateral in the torso frame.
    pos = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
    rel = pos - asset.data.root_link_pos_w[:, None, :]
    q = asset.data.root_link_quat_w
    qw, qx, qy, qz = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    yaw = torch.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))
    y_b = -torch.sin(yaw)[:, None] * rel[..., 0] + torch.cos(yaw)[:, None] * rel[..., 1]
    y_sw = (y_b * airborne).sum(dim=1)
    y_st = (y_b * contact.float()).sum(dim=1)
    straddle = (y_sw * y_st) < 0.0
    separated = (y_sw - y_st).abs() >= float(min_lateral)
    owned = (straddle & separated).float()
    one = one & hoisted
    stairs = (env.scene.terrain.terrain_types != 0).float()
    cmd = _command(env, command_name)
    active = (cmd[:, 0].abs() > command_eps).float() * stairs
    # ALSO require real forward motion (2026-11-19 10:55). Measured at v70/model_9500: the term raised the
    # alternation to 0.71-0.92 but the robot satisfied it by **marching in place** (one trial logged 182
    # landings while gaining 0 treads). Gating on the base forward speed makes the payment conditional on
    # "alternating while advancing", which is the rubric's actual requirement.
    vx = asset.data.root_link_lin_vel_b[:, 0]
    vx = vx * _travel_direction(env, cmd[:, 0])
    moving = (vx > 0.08).float()
    return one.float() * bell_air * owned * active * moving


def support_fraction(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    tolerance: float = 0.025,
    min_air: float = 0.08,
    stairs_only: bool = True,
) -> torch.Tensor:
    """Linear sole-support ramp, paid **once per landing**, in ``[0, 2]`` (1.0 per foot).

    NOT in the paper. This is the **slope** next to the SSR foothold channel's cliff.

    Why (2026-11-20 17:30, user request "把断崖改成斜坡"). The foothold channel scores
    ``exp(-(sum_f rho_f)**2 / 0.0625)``, which is flat-topped and then collapses: with one foot in
    stance, 80 % of the sole on the tread scores 0.53, 70 % -> 0.24, **50 % (foot on the nose) -> 0.018**,
    40 % -> 0.003, 20 % -> 4e-9. Measured on v81/model_14500 (``/tmp/probe_edge.py``), 25 % of the
    level-0 stair landings sit at ``rho > 0.4``: a third of the data lands where that kernel is
    numerically zero, so it can say "wrong" but never "how far".

    **v2, 2026-11-20 19:45 -- the first version paid every contacting frame and had to be rebuilt.**
    It paid ``0.5 * sum_f c_f (1 - rho_f)`` per step, which (a) paid double support twice as much as
    single support, and (b) turned *contact frames* into income, so landing, lifting 2 cm and touching
    down again was profitable -- the same "chatty contact" pathology this file complains about for
    ``single_support_stairs``. Trained 500 iterations from v81/model_15000 (v82) and the stairs eval
    went 13/16 -> **9/16**, with ``alt`` collapsing on the level-1 column (down L1 alt 0.63-0.79 ->
    **0.14-0.51**) while treads/dz/falls stayed fine and the *landing* support genuinely improved
    (level-1 landing rho p90 0.218 -> 0.000, rho>0.4 8.2 % -> 5.8 %; level-0 p90 0.86 -> 0.70). So the
    shaping worked on the quantity it measures and broke the rubric elsewhere. The culprit is the
    payment *structure*, not the shaping signal.

    v2 therefore pays each foot **once per landing** (contact rising edge), gated on a real swing
    (``air >= min_air``, which rejects chatter pairs and toe taps), and pays the support fraction of the
    sole *at the moment of touchdown*:

    .. code-block:: text

        pay = sum_f  1[rising_f and air_f >= min_air] * (1 - rho_f)

    No per-frame income, no double-support jackpot (each foot pays once, at its own landing). Same
    geometry as the foothold channel (``TerrainGeometry.deficiency``: 50 points over the whole sole,
    2.5 cm tolerance; points over the riser of a neighbouring step count as unsupported), so the two
    terms cannot disagree about what "supported" means: the exponential stays as the reward for a
    *clean* landing, this one is the ramp that tells the policy how far it is from clean.
    """
    from instinct_mj.rl.stairs_ssr.mdp import physical
    from instinct_mj.rl.stairs_ssr.terrain import geometry

    force = env.scene[sensor_name].data.force_history
    # index 0 of the history buffer is the NEWEST sample (mjlab/tests/test_contact_sensor.py:949).
    contact = torch.linalg.vector_norm(force[:, :, 0], dim=-1) > contact_threshold
    prev = getattr(env, "_ssr_supp_contact", None)
    air = getattr(env, "_ssr_supp_air", None)
    if prev is None or prev.shape != contact.shape:
        prev = torch.zeros_like(contact)
        air = torch.zeros_like(contact, dtype=torch.float32)
    dt = float(env.step_dt)
    rising = contact & (~prev)
    landed = rising & (air >= float(min_air))          # air holds the swing duration from before this frame
    if bool(landed.any()):
        state = physical(env)
        rho = geometry(env).deficiency(
            state["sole"][..., :2],
            state["foot_yaw"],
            float(tolerance),
            state["sole"][..., 2],
        )
        pay = ((1.0 - rho.clamp(0.0, 1.0)) * landed.float()).sum(dim=1)
    else:
        pay = torch.zeros(contact.shape[0], device=contact.device)
    env._ssr_supp_air = torch.where(contact, torch.zeros_like(air), air + dt)
    env._ssr_supp_contact = contact.clone()
    cmd = _command(env, command_name)
    gate = (cmd[:, 0].abs() > command_eps).float()
    if stairs_only:
        gate = gate * (env.scene.terrain.terrain_types != 0).float()
    return pay * gate


def stride_length(
    env,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    min_speed: float = 0.10,
    max_air: float = 0.45,
    target: float = 0.25,
    stairs_target: float = None,
    down_target: float = None,
    min_lift: float = 0.04,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    ),
) -> torch.Tensor:
    """**Swing-foot travel** ``x_land - x_liftoff`` (body heading frame), gated. NOT in the paper.

    Why (2026-11-19 14:45): measured on v72 the current policy advanced **1.2 cm per step** while the
    AMP reference clips walk with ~15-25 cm steps; the reward set had **no term at all** on fore-aft
    stride (``feet_lateral_distance`` only covers the lateral separation), while every joint-amplitude
    term (``dof_deviation`` / ``dof_velocity`` / ``dof_torque`` / ``impact_velocity`` /
    ``feet_air_time``) made a long, high step more expensive. Micro-stepping was therefore the
    cheapest gait.

    2026-11-19 20:20 (user request): the original version measured the **static separation**
    ``|x_L - x_R|``. Measured on v75/model_8000 that was satisfiable without stepping at all: the
    policy kept the feet 21.5 cm apart (0.86 of full credit) while dragging the swing foot 3.2 cm above
    the ground, backwards at -0.36 m/s relative to the torso. The term now measures the **airborne
    foot's own displacement since it left the ground**, so "hold a wide stance" pays 0 and only a real
    swing of the foot **relative to the body** pays. Target (0.25 m), weight (0.5) and the monotone
    ramp are unchanged; only the measured quantity changed.

    Gates (each closes one exploit that an ungated stride term invites):
    * ``cmd_x > command_eps``     -- otherwise the policy widens its stance at zero command (jitter);
    * ``v_b,x > min_speed``       -- otherwise "plant one foot, hold the other forward" (a hang) pays;
    * exactly one foot in contact -- flight is not a step (and both contacts are not a swing);
    * airborne air time ``<= max_air`` -- a dangling leg scores **0** here while ``feet_air_time``
      keeps charging it, so hanging is a net loss;
    * airborne clearance ``>= min_lift`` (4 cm) -- dragging the foot along the ground is not a step.

    Monotone ramp (``min(travel / target, 1)``) instead of a Gaussian peak: no flat top for the policy
    to "park" on, and the gradient never vanishes below the target.
    """
    asset = _asset(env, asset_cfg)
    contact = _contact_flags(env, sensor_name, contact_threshold)
    travel, lift = _foot_swing_state(env, "stride", asset, asset_cfg.body_ids, contact, command_name)
    airborne = (~contact).float()
    one_air = (airborne.sum(dim=1) == 1).float()
    swing = (torch.clamp(travel, min=0.0) * airborne).sum(dim=1)   # the airborne foot's travel
    lift_air = (lift * airborne).sum(dim=1)
    air = env.scene[sensor_name].data.current_air_time
    swing_ok = (air <= max_air).all(dim=1).float()
    cmd = _command(env, command_name)
    vx = asset.data.root_link_lin_vel_b[:, 0]
    vx_cmd = cmd[:, 0]
    direction = _travel_direction(env, vx_cmd)
    if getattr(env, "ssr_bidirectional", False):
        vx = vx * direction
        vx_cmd = vx_cmd.abs()
    gate = (
        (vx_cmd > command_eps).float()
        * (vx > min_speed).float()
        * one_air
        * swing_ok
        * (lift_air >= float(min_lift)).float()
    )
    # 2026-11-21 02:40 (triggered by the pre-registered criterion): the stair columns get a shorter
    # target travel than the flat ground. Measured: up L1 and down L1 alternation collapsed to
    # alt 0.50-0.64 for two consecutive checkpoints (17000, 17500) while L0 stayed 4/4 -> the swing
    # foot overshoots on the 0.26 m tread and the policy starts re-using the same leading foot.
    # 0.20 m leaves a 6 cm margin instead of 1 cm. The flat colony keeps 0.25 m (1.03 m/s reference).
    # 2026-11-21 04:30: split up/down. With one stair target (0.20) v84/model_18500 reached
    # **up L1 4/4 with alt 0.88-0.94** (was 2/4, alt 0.63) but **down L1 fell to 1/4 (alt 0.47)**:
    # descending wants a longer reach (the foot must clear the nosing and land one step lower),
    # so the down columns keep the old 0.25 m.
    terrain = env.scene.terrain.terrain_types if env.scene.terrain is not None else None
    if terrain is None:
        tgt = float(target)
    else:
        tgt = torch.full_like(terrain, 0, dtype=swing.dtype) + float(target)
        if stairs_target is not None:
            tgt = torch.where(terrain != 0, torch.full_like(tgt, float(stairs_target)), tgt)
        if down_target is not None:
            descending = terrain == 2
            if getattr(env, "ssr_bidirectional", False):
                term = env.command_manager.get_term(command_name)
                ground_direction = getattr(term, "edge_direction", None)
                if ground_direction is not None:
                    descending = torch.where(
                        ground_direction != 0, ground_direction * direction < 0,
                        descending | (terrain == 4) | (terrain == 6),
                    )
            tgt = torch.where(descending, torch.full_like(tgt, float(down_target)), tgt)
    return torch.clamp(swing / torch.clamp(tgt, min=1e-3), max=1.0) * gate
