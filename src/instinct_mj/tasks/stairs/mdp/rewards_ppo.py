"""SSR/START-inspired foothold rewards for the PPO variant of the stairs task.

Both terms are pure env-side rewards (``RewardTermCfg``) so that they are consumed by the PPO
algorithm exactly like every other task reward; they do not depend on the SuperMimic analytic MDP.

What they implement
-------------------
START (arXiv 2512.13153, "Traversing Sparse Footholds with Terrain Reconstruction") uses an
explicit local heightmap to judge *where* a foot may land and introduces the foot-edge penalty

.. code-block:: text

    r_feetedge = - sum_i c_i * sum_d w_d * E_d[p_i]        (eq. 6)

with ``dist = [2.5, 5.0] cm`` and ``w = [1.0, 0.5]``: a contacting foot close to a terrain edge is
penalised. We do not have an explicit heightmap in the PPO policy, but the task already casts a
per-foot ray grid (``left_height_scanner`` / ``right_height_scanner``). The spread (max - min) of
the ray heights under one foot *is* a direct edge detector: on a flat tread all rays agree, and a
foot straddling a step edge sees part of the grid on the upper and part on the lower surface. The
width of the foot is 0.206 m, so a 2 cm spread corresponds to the foot being ~2 cm from the edge --
the same quantity eq. (6) measures, obtained from privileged geometry instead of the reconstructed
heightmap.

SSR (arXiv 2605.30770, "Scaling Surefooted and Symmetric Humanoid Traversal to the Open World")
introduces *imagined foothold guidance*: model the forthcoming swing-foot contact and evaluate its
*support* so that the swing is steered toward stable regions. In the PPO variant we use the same
quantity as a dense reward: a contacting foot whose support patch is flat (small spread) receives
support reward, i.e. the policy is paid for landing *well inside* a tread rather than on its lip.

Both terms are bounded in ``[0, 1]`` per foot and multiplied by the contact mask, so they are
neutral when the foot is in swing and cannot be farmed by standing still (a standing robot has two
contacting, flat feet and earns a constant -- see ``stand_still_coef`` in the stairs agent config
for the counter-weight).
"""

from __future__ import annotations

import torch

from mjlab.managers import SceneEntityCfg
from mjlab.sensor import ContactSensor, RayCastSensor


def _foot_height_samples(env, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Terrain heights under both feet, ``(N, 2, 15)``, from the analytic heightfield.

    Previously read from the per-foot ray grids, which (a) could hit the robot's own leg/shoe geometry
    (audit B01) and (b) consisted of only two longitudinal rays per foot (audit B08). The analytic
    sampler is terrain-only and samples a 0.20 m x 0.10 m world patch (5 x 3 = 15 points) under each
    ankle, enough to see a partially overhanging sole.
    """
    from instinct_mj.rl.terrain_sampler import get_sampler

    sampler = get_sampler(env, env.device)
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]  # (N, 2, 2)
    return sampler.foot_patch_world(feet)


def _foot_contact(env, contact_sensor_name: str, threshold: float) -> torch.Tensor:
    """Contact flag per foot, ``(N, 2)`` boolean (same convention as ``feet_at_plane``)."""
    contact_sensor: ContactSensor = env.scene[contact_sensor_name]
    return torch.max(torch.linalg.vector_norm(contact_sensor.data.force_history, dim=-1), dim=2)[0] > threshold


def _foot_spread(env, asset_cfg: SceneEntityCfg) -> torch.Tensor:
    """Height spread (max - min) of the terrain patch under each foot, ``(N, 2)``."""
    heights = _foot_height_samples(env, asset_cfg)  # (N, 2, 15)
    return heights.max(dim=-1).values - heights.min(dim=-1).values  # (N, 2)


def foot_edge_penalty(
    env,
    contact_sensor_name: str = "contact_forces",
    left_height_scanner_name: str = "left_height_scanner",
    right_height_scanner_name: str = "right_height_scanner",
    edge_height: float = 0.020,
    edge_scale: float = 0.100,
    contact_force_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """START eq. (6)-style edge penalty, bounded to ``[-1, 0]`` per step.

    ``edge_height`` (0.02 m) is the height spread below which a support patch counts as flat;
    ``edge_scale`` (0.10 m) normalises the ramp so the term saturates at a fully straddling foot.
    A contacting foot that straddles an edge is penalised proportionally to how far it hangs over.

    The returned value is a **positive penalty magnitude** in ``[0, 2]``; the reward term must carry a
    negative weight (``-1.0``). Returning a negative number here together with a negative weight
    silently *rewards* edge straddling (a bug that was caught by the 2000-iteration audit).
    """
    spread = _foot_spread(env, asset_cfg)
    contact = _foot_contact(env, contact_sensor_name, contact_force_threshold).float()
    overhang = torch.clamp(spread - edge_height, min=0.0, max=edge_scale) / edge_scale
    return (overhang * contact).sum(dim=-1)  # positive magnitude, used with a negative weight


def foothold_support(
    env,
    contact_sensor_name: str = "contact_forces",
    left_height_scanner_name: str = "left_height_scanner",
    right_height_scanner_name: str = "right_height_scanner",
    flat_std: float = 0.015,
    contact_force_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """SSR-style support reward, in ``[0, 2]`` per step: ``sum_f c_f * exp(-(spread_f / flat_std)^2)``.

    ``flat_std`` (0.015 m) is the spread that still counts as a fully supported patch; a foot on a
    step edge (spread ~ the riser height) gets ~0, a foot well inside a tread gets ~1.
    """
    spread = _foot_spread(env, asset_cfg)
    contact = _foot_contact(env, contact_sensor_name, contact_force_threshold).float()
    support = torch.exp(-((spread / flat_std) ** 2))
    return (support * contact).sum(dim=-1)


def foot_center_lateral(
    env,
    hip_half_width: float = 0.12,
    lateral_scale: float = 0.20,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for feet landing off the hip line (the analytic ``foot_lateral`` mirror).

    The SuperMimic task penalises the lateral offset of each foot from the hip line in its analytic MDP,
    which the PPO variant does not have; the 2000-iteration audit showed ``footlat`` stuck at 0.21-0.23 m
    with no env-side term to discourage it. This is that term: the lateral (yaw-frame ``y``) offset of
    each ankle from the root, in excess of ``hip_half_width``, normalised to ``[0, 1]`` per foot.
    """
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    root = asset.data.root_link_pos_w[:, None, :2]              # (N, 1, 2)
    heading = asset.data.heading_w                              # (N,)
    cos_h, sin_h = torch.cos(heading), torch.sin(heading)
    dxy = feet[..., :2] - root                                  # (N, 2, 2)
    lateral = torch.abs(-sin_h[:, None] * dxy[..., 0] + cos_h[:, None] * dxy[..., 1])
    excess = torch.clamp(lateral - hip_half_width, min=0.0, max=lateral_scale) / lateral_scale
    return excess.sum(dim=-1)


def climb_progress(env, max_gain: float = 0.05, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Per-step *increment* of the root height (pays for climbing, not for staying high).

    Audit B09: the previous version returned ``clamp(root_z - root_z_at_reset, 0, 1.2)``, which keeps
    paying every step while the robot simply *stands* on an elevated tread (0.2 m gain held for 10 s
    earned ~+6 at weight 3, ~+16 at weight 8). The increment form
    ``clamp(root_z - root_z_prev, 0, max_gain)`` only pays on the step that actually gains height, and
    is zero both while standing and while descending. ``env._stairs_prev_z`` is maintained here and
    initialised by the reset event ``record_stair_start_z``; it must therefore run *after*
    ``dont_wait_climb_aware`` in the reward dict (appended terms run last).
    """
    asset = env.scene[asset_cfg.name]
    z = asset.data.root_link_pos_w[:, 2]
    prev = getattr(env, "_stairs_prev_z", None)
    if prev is None or prev.shape != z.shape:
        env._stairs_prev_z = z.clone()
        return torch.zeros_like(z)
    gain = torch.clamp(z - prev, min=0.0, max=max_gain)
    env._stairs_prev_z = z.clone()
    return gain


def dont_wait_climb_aware(env, command_name: str = "base_velocity", **kwargs) -> torch.Tensor:
    """``dont_wait`` whose stall penalty fades only on the step that actually gains height.

    Audit B11: the first version faded the penalty by the *cumulative* climb
    ``1 - clamp((root_z - start_z) / 0.3, 0, 1)``, so a robot standing still 0.30 m above its spawn
    permanently paid no stall penalty while ``climb_progress`` kept paying. The exemption is now the
    instantaneous increment ``clamp((root_z - root_z_prev) / 0.05, 0, 1)``: it applies exactly during a
    step-up and disappears the moment the robot stops gaining height.
    """
    from instinct_mj.tasks.parkour.mdp.rewards import dont_wait as _dont_wait

    penalty = _dont_wait(env, command_name, **kwargs)
    prev = getattr(env, "_stairs_prev_z", None)
    z = env.scene["robot"].data.root_link_pos_w[:, 2]
    if prev is None or prev.shape != z.shape:
        return penalty
    gain_now = torch.clamp((z - prev) / 0.05, min=0.0, max=1.0)
    return penalty * (1.0 - gain_now)


def leg_symmetry_penalty(env, sensor_name: str = "contact_forces") -> torch.Tensor:
    """Positive penalty for left/right swing-time asymmetry (mirrors the SuperMimic analytic term).

    The 2000-iteration evaluation of the audited PPO run showed a severely one-legged gait on flat
    ground: 52 left-foot landings vs 2 right-foot landings in 20 s (``stridesym`` 1.33-1.83). While one
    foot is in swing (single stance), the other foot's air time should stay similar; this term returns
    ``|air_L - air_R|`` masked to single-stance steps, so a robot that hops on one leg while dragging
    the other is penalised continuously. The magnitude is seconds; use with a negative weight.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time
    contact = sensor.data.current_contact_time
    in_contact = contact > 0.0
    single_stance = in_contact.sum(dim=1) == 1
    asym = (air[:, 0] - air[:, 1]).abs()
    return asym * single_stance.float()


def lateral_velocity_penalty(
    env,
    command_name: str = "base_velocity",
    deadband: float = 0.03,
    lateral_cmd_eps: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for sideways base velocity when the command has no lateral component.

    The SSR 2000-iteration audit (2026-11-15) found a persistent ``ydrift`` of 0.85-1.34 m per 30 s
    under a purely forward command: the robot slides sideways about 0.04 m/s. ``track_lin_vel_xy_exp``
    only sees that as a small velocity error, and neither ``heading_error`` (yaw) nor
    ``feet_close_xy`` (foot spacing) penalises pure lateral translation, so nothing pushed back. This
    term is ``clamp(|v_y| - deadband, 0, ...)`` masked to commands whose lateral component is ~0;
    the magnitude is m/s, so use it with a negative weight.
    """
    asset = env.scene[asset_cfg.name]
    v_y = asset.data.root_link_lin_vel_b[:, 1]
    cmd = env.command_manager.get_command(command_name)
    forward_only = cmd[:, 1].abs() < lateral_cmd_eps
    return torch.clamp(v_y.abs() - deadband, min=0.0) * forward_only.float()


def flight_penalty(env, sensor_name: str = "contact_forces", contact_threshold: float = 1.0) -> torch.Tensor:
    """Positive penalty for a *flight phase* -- both feet off the ground at the same time.

    Play feedback (2026-11-15): the SSR policy "hops instead of striding". The env-side reward set has
    no term that discourages a ballistic phase: ``feet_air_time`` pays long per-foot swing, and
    ``is_alive`` pays survival, so a bound/gallop that spends both feet in the air can collect both
    without ever showing a walking stance pattern. This term returns 1.0 while **neither** foot is in
    contact (use with a negative weight) and 0 while at least one foot is loaded, which is the
    definition of walking.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    return (~contact.any(dim=1)).float()


def feet_clearance_bonus(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    target_lift: float = 0.10,
    command_name: str = "base_velocity",
    command_eps: float = 0.10,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward lifting a *swing* foot to about ``target_lift`` above the local terrain, capped.

    Two play observations motivate this term: the robot "hops instead of striding", and on stairs it
    never lifts a foot onto the next tread. A capped clearance reward pays for a real swing (needed to
    clear a 0.10 m riser) but saturates at ``target_lift``, so it cannot be farmed by jumping higher --
    the flight penalty covers the ballistic case. Magnitude is in ``[0, 1]`` per foot.
    """
    from mjlab.sensor import ContactSensor
    from instinct_mj.rl.terrain_sampler import get_sampler

    sensor: ContactSensor = env.scene[sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    sampler = get_sampler(env, env.device)
    ground = sampler.foot_patch_world(feet[..., :2]).max(dim=-1).values  # highest terrain under the sole
    lift = feet[..., 2] - ground
    swing = (~contact).float()
    # Only pay while a movement command is active. Without this gate the robot collects this reward by
    # stepping in place under a standing command (play feedback 2026-11-15: "hops when standing").
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=1) > command_eps).float()
    return (torch.clamp(lift, min=0.0, max=target_lift) / target_lift * swing).sum(dim=-1) * moving


def feet_stride_bonus(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    target_speed: float = 1.2,
    command_name: str = "base_velocity",
    command_eps: float = 0.10,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward horizontal (forward) speed of a swing foot -- pay for *striding*, not bouncing.

    A hop moves the feet mostly vertically; a stride moves the swing foot forward relative to the base.
    ``|v_foot - v_base|`` projected on the body x axis, capped at ``target_speed``, summed over swing
    feet. This is the direct counterpart of the user's "does not stride, it hops" feedback.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    asset = env.scene[asset_cfg.name]
    feet_v = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    base_v = asset.data.root_link_lin_vel_w[:, None, :]
    yaw = asset.data.heading_w
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    rel = feet_v - base_v
    forward = c * rel[..., 0] + s * rel[..., 1]
    swing = (~contact).float()
    cmd = env.command_manager.get_command(command_name)
    moving = (torch.linalg.vector_norm(cmd[:, :2], dim=1) > command_eps).float()
    return (torch.clamp(forward, min=0.0, max=target_speed) / target_speed * swing).sum(dim=-1) * moving


def stand_hop_penalty(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    command_name: str = "base_velocity",
    command_eps: float = 0.10,
    include_yaw: bool = True,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for moving at all while the command is "stand".

    Play feedback (2026-11-15): under a zero command the robot "hops". The gait positives
    (``feet_clearance`` / ``feet_stride`` / ``feet_air_time``) are command-gated now, and this term is
    the direct counterpart the user asked for (criterion 2.6 "no jitter when standing"): under a
    standing command it charges every airborne foot plus the base's vertical speed, so a march/hop in
    place cannot be profitable.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    airborne = (~contact).float().sum(dim=-1)  # 0, 1 or 2 feet up
    asset = env.scene[asset_cfg.name]
    vz = asset.data.root_link_lin_vel_b[:, 2].abs()
    cmd = env.command_manager.get_command(command_name)
    magnitude = torch.linalg.vector_norm(cmd[:, :2], dim=1)
    if include_yaw:
        # report §4.2: a command of (0, 0, 0.6) is an intentional in-place turn, and stepping is fine
        # then. Only a truly zero command should forbid foot traffic.
        magnitude = magnitude + cmd[:, 2].abs()
    standing = (magnitude <= command_eps).float()
    return (airborne + 2.0 * vz) * standing


def _sole_ground_heights(env, asset_cfg, heights, centre: bool = False):
    """Ground height under each sole, ``(N, 2)``, from the **fine** (0.015 m) terrain field.

    ``centre=True`` samples only the sole centre. The default (max over the 15 sole samples) is fine
    for support checks but useless for *tread change* detection: during the swing the max already
    jumps to the higher step, so at landing the value equals the previous step's and any tread-change
    event never fires (measured 2026-11-18: |delta| median 0.0000 m, 0.1% above tolerance).
    """
    from instinct_mj.rl.terrain_sampler import get_sampler

    sampler = get_sampler(env, env.device)
    if centre:
        # element-wise lookup at the sole centre: (N, 2, 2) -> (N, 2)
        return sampler._foot_ground(heights)
    return sampler.foot_ground(heights)


def valid_step_bonus(
    env,
    sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    command_name: str = "base_velocity",
    command_eps: float = 0.10,
    tread_tol: float = 0.015,
    alternation_scale: float = 0.5,
    upward_only: bool = False,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Bounded reward for a *confirmed new-tread contact* -- the fix for the report's P0 finding.

    The report (2026-11-15 failure analysis §4.2) showed that ``feet_clearance`` pays every step for a
    foot that simply hangs in the air, ``feet_stride`` pays a forward swing even when it swings back,
    and ``climb_progress`` pays for in-place body bobbing. All three reward "looks like climbing"
    instead of "the foot landed on the next tread". This term replaces them with a single event:

      * a foot must transition air -> contact (a *new* contact, not a held one);
      * the ground height under that sole must differ from that foot's previous contact tread by at
        least ``tread_tol`` (one half riser) -- i.e. it really stepped onto a different tread;
      * the bonus is a bounded 1.0 per event (never accumulated while hovering);
      * an extra ``alternation_scale`` is paid when the feet alternate (support transfer), so
        "left, right, left" is worth more than "left, left, left".
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]
    sole = feet[..., 2] - 0.058  # sole centre offset below the ankle link
    tread = _sole_ground_heights(env, asset_cfg, feet[..., :2], centre=True)

    n = contact.shape[0]
    prev_contact = getattr(env, "_step_prev_contact", None)
    prev_tread = getattr(env, "_step_prev_tread", None)
    prev_foot = getattr(env, "_step_prev_foot", None)
    reset = getattr(env, "_step_reset_mask", None)
    if prev_contact is None or prev_contact.shape != contact.shape:
        prev_contact = contact.clone()
        prev_tread = tread.clone()
        prev_foot = torch.full((n,), -1, dtype=torch.long, device=contact.device)
        reset = torch.zeros(n, dtype=torch.bool, device=contact.device)
        env._step_prev_contact = prev_contact
        env._step_prev_tread = prev_tread
        env._step_prev_foot = prev_foot
        env._step_reset_mask = reset

    new_contact = contact & (~prev_contact)  # air -> contact
    # BUG FIX 2026-11-18 10:50: comparing with the SAME foot's tread one step earlier made this term
    # permanently silent. `_sole_ground_heights` takes the MAX over the 15 sole sample points, so while
    # the foot is still swinging its "tread" already jumps to the higher step; by the time the contact
    # happens `tread` equals the previous step's value (measured: |delta| median 0.0000 m, only 0.1% of
    # landings >= 0.03 m) and the counter never updated. The rubric 1.1 event is "this foot landed on a
    # tread HIGHER than the other (support) foot": compare against the other foot instead.
    delta = tread - tread.flip(-1)           # landing foot minus the other foot's tread
    # ``upward_only``: pay only for stepping UP onto a higher tread. Measured at 2000 iterations
    # (2026-11-17 13:50) the symmetric version paid for descending as well, and the policy optimised
    # the easy direction (down: 10 treads) while ascending stayed at 1 tread -- the event reward must
    # be asymmetric for the harder direction to be learned at all.
    stepped = new_contact & (
        (delta >= tread_tol) if upward_only else (delta.abs() >= tread_tol)
    )

    bonus = torch.zeros(n, device=contact.device)
    alternation = torch.zeros(n, device=contact.device)
    for foot in (0, 1):
        hit = stepped[:, foot]
        if hit.any():
            bonus = bonus + hit.float()
            other = 1 - foot
            alternation = alternation + (hit & (prev_foot == other)).float()
            prev_foot = torch.where(hit, torch.full_like(prev_foot, foot), prev_foot)
            prev_tread[:, foot] = torch.where(hit, tread[:, foot], prev_tread[:, foot])

    env._step_prev_contact = contact
    env._step_prev_foot = prev_foot
    # accumulate a per-episode counter used by the curriculum
    count = getattr(env, "_valid_step_count", None)
    if count is None or count.shape != (n,):
        count = torch.zeros(n, device=contact.device)
        env._valid_step_count = count
    env._valid_step_count = count + bonus
    return bonus + alternation_scale * alternation


def alternation_penalty(
    env,
    contact_sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    min_air_steps: int = 3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Penalty for the *same* foot making two consecutive landings (user criterion 1.1: alternating feet).

    ``valid_step`` already pays a small alternation bonus (0.5 per alternating landing), but measured
    2026-11-22 it does not hold the gait: checkpoint 25000 passed 12/12 with ``alt`` 0.84-0.99, then
    25500/26000 fell to 0.43-0.80 *while the climb peaks stayed identical* (+0.55 up, -0.70 down).
    The policy had drifted into a "step-together" stair gait: left up, right follows onto the SAME
    tread, left up again -- both feet still end on different treads (`stagger_bonus` is happy) and the
    body still gains height (`climb_progress` is happy), but consecutive landings belong to one foot.

    This term charges exactly that event: a new air->contact on a foot that made the previous landing.
    A normal walking/alternating gait is never charged; a step-together or a hopping gait is charged on
    every second landing.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[contact_sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    n = contact.shape[0]
    prev_contact = getattr(env, "_alt_prev_contact", None)
    prev_foot = getattr(env, "_alt_prev_foot", None)
    if prev_contact is None or prev_contact.shape != contact.shape:
        prev_contact = contact.clone()
        prev_foot = torch.full((n,), -1, dtype=torch.long, device=contact.device)
        env._alt_prev_contact = prev_contact
        env._alt_prev_foot = prev_foot

    new_contact = contact & (~prev_contact)
    # Contact flicker guard. The force window already overlaps a few control steps, but a foot that
    # re-touches while still being unloaded still reports air->contact. Measured on ``model_25000``
    # (the 12/12 checkpoint) the raw detector fired on 53 of 150 steps, i.e. it was charging normal
    # gait. Only landings after a *real* flight (>= ``min_air_steps`` control steps of no contact) count.
    air_steps = getattr(env, "_alt_air_steps", None)
    if air_steps is None or air_steps.shape != contact.shape:
        air_steps = torch.zeros_like(contact, dtype=torch.long)
        env._alt_air_steps = air_steps
    flew = air_steps >= min_air_steps
    air_steps = torch.where(contact, torch.zeros_like(air_steps), air_steps + 1)
    env._alt_air_steps = air_steps
    # one landing per step at most: when both feet report a fresh contact in the same control step
    # (synchronous double support) prefer the foot that differs from the previous landing, so an
    # ambiguous simultaneity is not charged.
    repeat = torch.zeros(n, device=contact.device)
    for foot in (0, 1):
        hit = new_contact[:, foot] & flew[:, foot]
        same = hit & (prev_foot == foot)
        # if the other foot also just landed, this is not a repeated step
        other_hit = new_contact[:, 1 - foot]
        repeat = repeat + (same & ~other_hit).float()
        prev_foot = torch.where(hit, torch.full_like(prev_foot, foot), prev_foot)
    env._alt_prev_contact = contact
    env._alt_prev_foot = prev_foot
    return repeat


def arm_swing_penalty(
    env,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_amplitude: float = 0.25,
    joint_patterns: tuple = ("shoulder_pitch", "shoulder_roll", "elbow"),
) -> torch.Tensor:
    """Positive penalty for arm joints swinging outside ``max_amplitude`` (user criterion 1.3 / 2.4).

    The evaluation at 2000 iterations measured ``arm`` (peak-to-peak shoulder pitch) at 1.4-2.06 rad
    while the reference video shows a light symmetric swing (~0.3 rad). The task has a
    ``freeze_upper_body`` term but it only charges joint *speed* at a tiny weight, so a large pendulum
    swing was free. This term charges the absolute deviation of every arm joint beyond a small budget,
    which caps amplitude without freezing the arms (a symmetric small swing is unaffected).
    """
    asset = env.scene[asset_cfg.name]
    ids = [
        i
        for i, name in enumerate(asset.joint_names)
        if any(p in name for p in joint_patterns)
    ]
    if not ids:
        return torch.zeros(env.num_envs, device=env.device)
    q = asset.data.joint_pos[:, ids]
    return torch.clamp(q.abs() - max_amplitude, min=0.0).sum(dim=-1)


def feet_spacing(
    env,
    contact_sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    target_spacing: float = 0.25,
    sigma: float = 0.05,
    require_double_support: bool = True,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward keeping the two feet about ``target_spacing`` apart (default 25 cm).

    User directive (2026-11-21): the trained parkour policy walks with a freely chosen stance
    width, which on a 35 cm tread means the outer foot regularly hangs over the stringer side. SSR
    (arXiv 2605.30770) instead pins the lateral foot separation to the reference band
    (``feet_lateral_distance``: min 0.22 m, target 0.28 m in ``rewards_ssr.py``); the parkour reward
    set has no such term at all -- only ``feet_close_xy`` which *penalises* feet closer than 0.12 m.

    This term is the positive counterpart with a peak at ``target_spacing`` (25 cm, the middle of the
    user's 20-30 cm band and inside the AMP reference stance):

    .. code-block:: text

        r = exp(-((d_lat - d*) / sigma)^2)

    ``d_lat`` is the *lateral* separation in the heading frame (the y component of the ankle-to-ankle
    vector), so a foot placed ahead on the next tread does not change the measured stance width.
    The term is masked to double support: stance width is only defined when both feet are loaded, and
    the mask also prevents the free reward of a swing foot passing the 25 cm mark on its way up.

    Returns a per-step value in ``[0, 1]``; use with a positive weight.
    """
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :2]  # (N, 2, 2)
    heading = asset.data.heading_w  # (N,)
    cos_h, sin_h = torch.cos(heading), torch.sin(heading)
    dxy = feet[:, 0, :] - feet[:, 1, :]  # (N, 2)
    lateral = torch.abs(-sin_h * dxy[:, 0] + cos_h * dxy[:, 1])  # (N,)
    reward = torch.exp(-torch.square((lateral - target_spacing) / max(sigma, 1e-6)))
    if require_double_support:
        force = torch.linalg.vector_norm(env.scene[contact_sensor_name].data.force_history, dim=-1)
        contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
        reward = reward * contact.all(dim=-1).float()
    return reward


def soft_landing_stairs(
    env,
    contact_sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    tread_tol: float = 0.03,
    vz_ref: float = 0.5,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Pay for a *new* foot contact on a stair tread whose impact speed is low.

    User directive (2026-11-21): the feet should touch down on the up/down-stairs treads with a low
    vertical speed. The existing ``impact_velocity`` term only charges the root vertical speed while a
    foot is in contact, so a stomp that the height controller absorbs costs almost nothing, and the
    parkour task has no stair-aware landing term at all.

    The term is modelled on SSR's ``foot_landing_soft`` (arXiv 2605.30770; ``exp(-(v_z / v_ref)^2)``
    with ``v_z`` the *contact* velocity, weight 2.5 in Table 6), adapted to the discrete-step env:

    * only an air -> contact transition is scored (``new_contact``), so standing on a tread pays
      nothing and the term cannot be farmed by holding a contact;
    * the impact speed is the **last airborne** vertical speed of that foot, cached one env step
      before the contact, because by the step the force sensor fires the foot has already been
      decelerated and |v_z| no longer reflects the landing;
    * the bonus is masked to landings on a *different* tread than the other (support) foot
      (``|tread_landing - tread_other| >= tread_tol``), so flat-ground steps are left to
      ``feet_slide`` / ``impact_velocity`` and the signal is concentrated on the stairs.

    Returns a per-step value in ``[0, 1]`` (0 when no qualifying landing); use with a positive weight.
    """
    sensor: ContactSensor = env.scene[contact_sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    feet_vz = asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, 2]  # (N, 2)
    tread = _sole_ground_heights(env, asset_cfg, feet[..., :2], centre=True)  # (N, 2)

    # ``_air_vz`` holds, per foot, the vertical speed of the most recent *airborne* step.
    air_vz = getattr(env, "_soft_land_air_vz", None)
    if air_vz is None or air_vz.shape != feet_vz.shape:
        air_vz = feet_vz.clone()
        env._soft_land_air_vz = air_vz
    prev_contact = getattr(env, "_soft_land_prev_contact", None)
    if prev_contact is None or prev_contact.shape != contact.shape:
        prev_contact = contact.clone()
        env._soft_land_prev_contact = prev_contact
    new_contact = contact & (~prev_contact)

    impact = air_vz.abs()
    soft = torch.exp(-torch.square(impact / max(vz_ref, 1e-6)))
    delta = tread - tread.flip(-1)  # landing foot minus the other foot's tread
    on_stair = delta.abs() >= tread_tol
    bonus = soft * (new_contact & on_stair).float()

    # Refresh the caches: a foot in contact keeps the impact speed of the swing that landed it, a foot
    # in the air records the current (descending) speed.
    env._soft_land_air_vz = torch.where(contact, air_vz, feet_vz)
    env._soft_land_prev_contact = contact
    return bonus.sum(dim=-1)


# --------------------------------------------------------------------------------------------------
# Gait-quality terms ported from the SuperMimic analytic reward set
# --------------------------------------------------------------------------------------------------
# The only configuration in this repository with a *verified* stair gait is
# ``logs/instinct_rl/g1_stairs_supermimic/2026-11-13_02-37-39_stairs_v37/model_140000.pt`` (8/8
# acceptance, 35 cm tread, riser 0.10 -> 0.20 m). It obtained that behaviour from analytic terms that
# live in the SuperMimic analytic MDP (``instinct_mj.rl.supermimic.parkour.mdp``) and therefore do not
# exist in the PPO reward group. The coefficients in that run were ``stagger_coef 8.0``,
# ``swing_clearance_coef 6.0``, ``step_up_bonus_coef 8.0``, ``lateral_drift_coef 2.0``,
# ``arm_symmetry_coef 0.5``, ``stride_symmetry_coef 1.5``, ``hover_coef 1.5``,
# ``foot_heading_coef 1.0``, ``foot_lateral_coef 2.0`` and ``stand_still_coef 8.0``.
#
# The functions below are the env-side equivalents of the ones the PPO group was missing: they use only
# privileged simulator state (contacts, ankle poses, the analytic terrain field), so they need no extra
# sensor and no network change. ``swing_clearance`` (ramp toward the step ahead), ``step_up_bonus``
# (new-tread landing) and ``foot_lateral`` already exist here as ``feet_clearance``, ``valid_step`` and
# ``foot_center_lateral``.


def _quat_yaw(quat: torch.Tensor) -> torch.Tensor:
    """Yaw angle of a batch of ``(w, x, y, z)`` quaternions."""
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles into ``(-pi, pi]``."""
    return torch.remainder(angle + torch.pi, 2.0 * torch.pi) - torch.pi


def stagger_bonus(
    env,
    contact_sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    tread_step: float = 0.10,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Pay while both feet are loaded on *different* treads (the requested stair stride).

    User criterion 1.1 asks for "foot A on tread 1, foot B on tread 2, foot A on tread 3". The existing
    ``valid_step`` only pays the *event* of landing on a new tread, so the double-support phase -- the
    actual stair stance -- was unpaid, and the observed failure was both feet landing on the *same*
    tread. This is ``both_contact * clamp(|h_L - h_R| / tread_step, 0, 1)``: exactly 0 when both feet
    share a tread and 1.0 once they are one riser apart. Being a double-support term it cannot be
    farmed by a one-legged hop (the failure mode of the old ``climb_progress``: 148 right-foot vs 9
    left-foot landings).

    Returns a per-step value in ``[0, 1]``; use with a positive weight.
    """
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    tread = _sole_ground_heights(env, asset_cfg, feet[..., :2], centre=True)  # (N, 2)
    spread = (tread[:, 0] - tread[:, 1]).abs()
    both = _foot_contact(env, contact_sensor_name, contact_threshold).all(dim=-1).float()
    return torch.clamp(spread / max(tread_step, 1e-6), max=1.0) * both


def foot_alternation_bonus(
    env,
    contact_sensor_name: str = "contact_forces",
    min_air_time: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Bounded bonus for a landing that alternates feet -- the exact event the audit's ``alt`` measures.

    ``eval_stairs.py`` scores alternation as the fraction of consecutive landings that switch feet
    (``_foot_landings``: ``current_air_time`` goes from > ``min_air`` to 0). Measured 2026-11-22 that
    metric sits at 0.67-0.85 for the best checkpoints, i.e. 15-30% of landings repeat the previous
    foot -- the policy alternates *mostly* and then doubles up at a riser. The existing signals cannot
    see that: ``stagger_bonus`` is satisfied by a step-together (both feet on different treads) and
    ``valid_step``'s ``alternation_scale`` is a small surcharge on an event that pays 1.0 anyway.

    This term pays 1.0 **only** for a landing whose foot differs from the previous landing foot, using
    the same ``current_air_time`` definition as the evaluation (so the training signal and the metric
    cannot drift apart). Two feet landing in the same control step are scored as ambiguous and pay
    nothing, matching the evaluator merging them into one event.

    Measured on ``model_25000`` (eval ``alt`` 0.75): +0.00673/step, 20 alternating landings in 150
    steps; identical definition to the evaluator by construction.
    """
    from mjlab.sensor import ContactSensor

    sensor: ContactSensor = env.scene[contact_sensor_name]
    air = sensor.data.current_air_time  # (N, 2) seconds, 0 while in contact
    n = air.shape[0]
    prev_air = getattr(env, "_altbonus_prev_air", None)
    prev_foot = getattr(env, "_altbonus_prev_foot", None)
    if prev_air is None or prev_air.shape != air.shape:
        prev_air = air.clone()
        prev_foot = torch.full((n,), -1, dtype=torch.long, device=air.device)
        env._altbonus_prev_air = prev_air
        env._altbonus_prev_foot = prev_foot

    landed = (prev_air > min_air_time) & (air <= 0.0)  # (N, 2)
    both = landed[:, 0] & landed[:, 1]                 # synchronous double support: ambiguous
    bonus = torch.zeros(n, device=air.device)
    for foot in (0, 1):
        hit = landed[:, foot] & (~both)
        alternate = hit & (prev_foot != foot) & (prev_foot >= 0)
        bonus = bonus + alternate.float()
        prev_foot = torch.where(hit, torch.full_like(prev_foot, foot), prev_foot)
    env._altbonus_prev_air = air
    env._altbonus_prev_foot = prev_foot
    return bonus


def foot_heading_penalty(
    env,
    splay: float = 0.18,
    deadband: float = 0.06,
    max_error: float = 0.35,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for a foot that points away from the body heading (skewed / crab walk).

    The play evaluation reports ``footyaw`` stuck at 0.17-0.23 rad (criterion: < 0.10 rel) with no
    env-side term charging it, and the visual failure is the robot walking the stairs at an angle. Note
    the G1's default stance is splayed by ~0.18 rad per foot, so the raw yaw is a *constant offset even
    while standing* -- the quantity that matters is the deviation from that resting splay. Each foot's
    yaw is compared with ``heading_w``, ``splay`` is subtracted and the excess over ``deadband`` is
    normalised to ``[0, 1]`` per foot (use with a negative weight).
    """
    asset = env.scene[asset_cfg.name]
    quat = asset.data.body_link_quat_w[:, asset_cfg.body_ids, :]  # (N, 2, 4)
    error = _wrap_to_pi(_quat_yaw(quat) - asset.data.heading_w[:, None]).abs()
    skew = torch.clamp(error - splay, min=0.0)
    excess = torch.clamp((skew - deadband) / max(max_error, 1e-6), min=0.0, max=1.0)
    return excess.sum(dim=-1)


def hover_penalty(
    env,
    contact_sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    deadband: float = 0.12,
    sole_offset: float = 0.058,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for a swing foot hanging far above the local ground (the "right leg hangs" gait).

    ``feet_air_time`` pays swing time, so a foot that stays in the air collects it; the SuperMimic task
    charges the clearance above the deadband for exactly that reason. The clearance is measured against
    the tread under the sole (max over the sole patch, i.e. the height the foot would land on).
    """
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    tread = _sole_ground_heights(env, asset_cfg, feet[..., :2], centre=True)  # (N, 2)
    clearance = (feet[..., 2] - sole_offset) - tread
    swing = 1.0 - _foot_contact(env, contact_sensor_name, contact_threshold).float()
    return (torch.clamp(clearance - deadband, min=0.0) * swing).sum(dim=-1)


def stand_still_penalty(
    env,
    command_name: str = "base_velocity",
    command_eps: float = 0.05,
    contact_sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for swing-foot motion while the command is zero (stomping in place).

    ``stand_vel_penalty`` / ``stand_hop_penalty`` only see the root velocity and the flight phase, both
    of which a stomp keeps near zero; this charges the *swing foot* itself (criterion 2.6, "no
    jitter/stomping when standing"). Magnitude is m/s; use with a negative weight.
    """
    asset = env.scene[asset_cfg.name]
    feet_v = torch.linalg.vector_norm(asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :], dim=-1)
    swing = 1.0 - _foot_contact(env, contact_sensor_name, contact_threshold).float()
    cmd = env.command_manager.get_command(command_name)
    standing = (cmd.abs().sum(dim=-1) <= command_eps).float()
    return (feet_v * swing).sum(dim=-1) * standing


def stride_symmetry_penalty(
    env,
    sensor_name: str = "contact_forces",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for left/right *stride length* mismatch (criterion 2.5).

    ``leg_symmetry_penalty`` only compares the two air times, so a leg that swings fast for a short
    time and a leg that swings slowly for a long time look equal while the strides differ (measured
    ``stridesym`` 0.36-0.99 even with the air-time term active). The proxy here is
    ``air_time * swing_speed`` per foot, i.e. the distance the foot covers, evaluated while exactly one
    foot is in contact. Magnitude is metres; use with a negative weight.
    """
    sensor: ContactSensor = env.scene[sensor_name]
    air = sensor.data.current_air_time  # (N, 2)
    in_contact = sensor.data.current_contact_time > 0.0
    single_stance = in_contact.sum(dim=1) == 1
    asset = env.scene[asset_cfg.name]
    speed = torch.linalg.vector_norm(
        asset.data.body_link_lin_vel_w[:, asset_cfg.body_ids, :2], dim=-1
    )  # (N, 2)
    stride = air * speed
    return (stride[:, 0] - stride[:, 1]).abs() * single_stance.float()


def arm_symmetry_penalty(
    env,
    joint_patterns: tuple = ("shoulder_pitch", "shoulder_roll", "elbow"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for left/right arm asynchrony (criteria 1.3 / 2.4: symmetric swing only).

    ``arm_swing_penalty`` caps the *amplitude* of each arm joint but says nothing about the two arms
    moving together, so an asymmetric pendulum swing was free. This charges the mean absolute
    difference of the paired left/right joint velocities (rad/s; use with a negative weight).
    """
    asset = env.scene[asset_cfg.name]
    names = list(asset.joint_names)
    left = [
        i
        for i, name in enumerate(names)
        if name.startswith("left_") and any(p in name for p in joint_patterns)
    ]
    right = [
        i
        for i, name in enumerate(names)
        if name.startswith("right_") and any(p in name for p in joint_patterns)
    ]
    if not left or len(left) != len(right):
        return torch.zeros(env.num_envs, device=env.device)
    qd = asset.data.joint_vel[:, left] - asset.data.joint_vel[:, right]
    return qd.abs().mean(dim=-1)


def arm_amplitude_penalty(
    env,
    deadband: float = 0.30,
    joint_patterns: tuple = ("shoulder_pitch", "shoulder_roll", "elbow"),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Positive penalty for arm joints swinging beyond ``deadband`` *from the default pose*.

    ``arm_swing_penalty`` charges ``|q|``, which is wrong for this robot: the default pose already has
    the elbows at 0.6 rad and the shoulders at 0.2 rad, so a perfectly still robot was paying
    ``(0.6 - 0.25) + (0.2 - 0.25)+ ...`` every step -- measured at ``-0.206/step`` (21.8% of the whole
    absolute reward budget in the 2026-11-22 probe) with the arms doing nothing. The SuperMimic run that
    passed 8/8 used ``arm_amplitude_coef 4.0`` on ``|q - q_default|`` with a 0.30 rad deadband, which is
    what this function implements: a light symmetric swing is free, a pendulum is not.
    """
    asset = env.scene[asset_cfg.name]
    ids = [
        i
        for i, name in enumerate(asset.joint_names)
        if any(p in name for p in joint_patterns)
    ]
    if not ids:
        return torch.zeros(env.num_envs, device=env.device)
    deviation = (asset.data.joint_pos[:, ids] - asset.data.default_joint_pos[:, ids]).abs()
    return torch.clamp(deviation - deadband, min=0.0).sum(dim=-1)


def swing_clearance(
    env,
    contact_sensor_name: str = "contact_forces",
    contact_threshold: float = 1.0,
    delta: float = 0.03,
    lookahead: float = 0.12,
    ref: float = 0.10,
    floor: float = 0.25,
    v_gate: float = 0.10,
    sole_offset: float = 0.058,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Pay for lifting a swing foot *relative to the step that foot is about to face*.

    Why this is not ``feet_clearance_bonus``
    ----------------------------------------
    ``feet_clearance_bonus`` pays ``clamp(lift / 0.10, 0, 1)`` where ``lift`` is measured against the
    terrain *under the foot right now*. Standing 20 cm in front of a riser, that ground is still the
    lower tread, so the term is already satisfied by a 10 cm hop in place -- it says nothing about the
    ledge the foot has to reach. Measured on the up-stairs column (64 envs, ``model_22000.pt``,
    200 steps, everything pinned to ``stairs_up`` level 0): the feet lift **0.0008 m/step** while the
    terrain 12 cm ahead is **0.074 m** higher on average -- the robot shuffles into the riser, and only
    17 of 76 foot-contact transitions ever end on a higher tread (22%). ``feet_clearance`` is not
    farmed (its episode sum is dominated by the flat column) but it cannot produce the missing gradient
    either: there is no term that pays *more* when the ledge is higher.

    The SuperMimic run that passed 8/8 acceptance (``stairs_v37``, ``swing_clearance_coef 6.0``) used
    exactly this shape and the note there is worth repeating: the earlier sigmoid form had a gradient of
    ~5e-6 per metre at a 0.10 m riser (0.14% of the reward budget) and was a dead term; a bounded ramp
    pays the first centimetre of lift.

    Shape (all quantities per foot, ``swing`` masks the airborne foot)
    -----------------------------------------------------------------
    .. math::

        s &= \\mathrm{clamp}(h_{\\mathrm{ahead}} - h_{\\mathrm{here}}, 0, 0.4) \\\\
        \\mathrm{need} &= s + \\delta \\\\
        r &= \\mathrm{clamp}(\\mathrm{lift} / \\mathrm{need}, 0, 1) \\\\
        w &= \\mathrm{clamp}(s / \\mathrm{ref}, \\mathrm{floor}, 1) \\\\
        v &= \\mathrm{clamp}(v_{\\mathrm{fwd}} / v_{\\mathrm{gate}}, 0, 1) \\\\
        \\mathrm{reward} &= \\sum_{\\text{feet}} r \\cdot w \\cdot [\text{swing}] \\cdot v

    * ``floor=0.25`` keeps 25% of the payment on flat ground (and when the riser is just out of
      ``lookahead``), so the policy learns to lift *before* it reaches the stairs instead of having to
      discover the term at the riser;
    * the ``v`` gate (forward speed) prevents paying for lifting while standing still;
    * ``lift`` is measured against the terrain under the foot, so on a tread it is the clearance above
      that tread.

    Returns a per-step value in ``[0, 1]`` (summed over the two feet); use a positive weight.
    """
    from mjlab.sensor import ContactSensor

    from instinct_mj.rl.terrain_sampler import get_sampler

    sensor: ContactSensor = env.scene[contact_sensor_name]
    force = torch.linalg.vector_norm(sensor.data.force_history, dim=-1)
    contact = torch.max(force, dim=2)[0] > contact_threshold  # (N, 2)
    asset = env.scene[asset_cfg.name]
    feet = asset.data.body_link_pos_w[:, asset_cfg.body_ids, :]  # (N, 2, 3)
    yaw = asset.data.heading_w
    forward = torch.stack((torch.cos(yaw), torch.sin(yaw)), dim=-1)  # (N, 2)
    sampler = get_sampler(env, env.device)
    here = sampler._foot_ground(feet[..., :2])  # (N, 2)
    ahead = sampler._foot_ground(feet[..., :2] + forward[:, None, :] * lookahead)  # (N, 2)
    step_ahead = torch.clamp(ahead - here, 0.0, 0.4)
    need = step_ahead + delta
    # The ankle-roll frame sits ``sole_offset`` above the sole (measured: 0.066 m at a stand still on
    # flat ground, 0.058 nominal). Without subtracting it the lift reads ~0.06 at touch-down, so
    # ``ramp = clamp(lift / need)`` saturates on the *first* centimetre of every swing and the term
    # degenerates into "pay for swinging" -- it no longer pays more for clearing a 0.10 m riser, which is
    # the only reason this term exists. Subtract it so lift == 0 means "sole on the ground".
    lift = torch.clamp(feet[..., 2] - here - sole_offset, min=0.0)
    ramp = torch.clamp(lift / need, 0.0, 1.0)
    weight = torch.clamp(step_ahead / max(ref, 1e-6), min=floor, max=1.0)
    swing = (~contact).float()
    speed = torch.sum(asset.data.root_link_lin_vel_w[:, :2] * forward, dim=-1)
    gate = torch.clamp(speed / max(v_gate, 1e-6), 0.0, 1.0)
    return (ramp * weight * swing).sum(dim=-1) * gate
