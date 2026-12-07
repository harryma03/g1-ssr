"""Observation contracts for G1 SSR. Coordinates and joint ordering are shared by real/reference AMP."""

import torch
from mjlab.utils.lab_api import math as math_utils
from mjlab.utils.lab_api.math import yaw_quat

from .terrain import geometry

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
HANDS = ("left_wrist_yaw_link", "right_wrist_yaw_link")


def body_ids(env, names):
    return [env.scene["robot"].body_names.index(n) for n in names]


NOISE_SCALE = 0.25   # 2026-11-19: global multiplier on the observation-noise amplitudes


def proprio(env, noise=False):
    r = env.scene["robot"].data
    parts = [
        r.root_link_ang_vel_b * 0.25,
        r.projected_gravity_b,
        env.command_manager.get_command("base_velocity"),
        r.joint_pos - r.default_joint_pos,
        (r.joint_vel - r.default_joint_vel) * 0.05,
        env.action_manager.action,
    ]
    out = torch.cat(parts, -1)
    if out.shape[-1] != 96:
        raise ValueError(f"G1 proprio must be 96, got {out.shape}")
    if noise:
        # Domain-randomisation ramp: the runner sets ``_ssr_dr_scale`` from 0.3 to 1.0 over the first
        # ~2000 iterations. Full-strength proprio noise from the very first iteration cost the locomotion
        # badly (2026-11-18 23:40: flat dx 3.1 -> 1.1 m, stairs 7/8 -> 1/8), so the noise is faded in.
        _dr = float(getattr(env, "_ssr_dr_scale", 1.0))
        # 2026-11-19 16:55 user directive: **noise reduced to 1/4 of the previous amplitude**.
        # Evidence for the reduction: the same-environment measurement of forward tracking at a 0.5 m/s
        # command fell 0.313 -> 0.151 exactly when ``enable_corruption`` was turned on (v57 -> v58) and
        # never recovered over the next two days. In real units the old amplitudes were +-0.2 rad/s on the
        # root angular velocity, +-0.01 rad on joint positions and **+-0.5 rad/s on joint velocities**
        # (17-25% of the walking signal), which is enough to make a fast, long-stride gait unlearnable.
        # NOISE_SCALE = 0.25 keeps a quarter of every entry below.
        scales = out.new_tensor(
            [0.05] * 3
            + [0.05] * 3
            + [0.0] * 3
            + [0.01] * 29
            + [0.025] * 29
            + [0.0] * 29
        ) * NOISE_SCALE
        out = out + (torch.rand_like(out) * 2 - 1) * scales * _dr
    return out


def depth(env, robust: bool = False):
    image = env.scene["camera"].data.output["distance_to_image_plane_noised"]
    if tuple(image.shape[1:3]) != (36, 36):
        raise ValueError(f"SSR expects 36x36 processed depth, got {image.shape}")
    if robust:
        image = _depth_camera_mismatch(image, env)
    return image.permute(0, 3, 1, 2)


def _depth_camera_mismatch(image, env=None):
    """Per-batch affine + 1-pixel shift on the normalized depth, emulating real-camera mismatch.

    The simulator renders with exactly the trained intrinsics; on hardware the focal length, mounting
    distance and lens differ slightly, which shows up as (a) a scale/bias in range and (b) a small
    reprojection offset. Both are cheap to emulate and neither changes the tensor shape.

    * range scale  : U(0.97, 1.03) per env
    * range bias   : U(-0.01, +0.01) m (in normalized units, / MAX_DEPTH)
    * pixel offset : each env shifts by (-1, 0, +1) in x and y
    """
    n = image.shape[0]
    _dr = float(getattr(env, "_ssr_dr_scale", 1.0)) if env is not None else 1.0
    # 2026-11-19 16:55: all amplitudes scaled by NOISE_SCALE (1/4). The +-1 px shift was worth about
    # +-5.5 cm of lateral error on a 36x36 map spanning ~2 m, which alone can break foot placement; the
    # sub-pixel half-pixel shift below keeps the *kind* of mismatch without the magnitude.
    scale = 1.0 + (torch.rand(n, 1, 1, 1, device=image.device) * 2 - 1) * 0.03 * NOISE_SCALE * _dr
    bias = (torch.rand(n, 1, 1, 1, device=image.device) * 2 - 1) * (0.01 / 2.5) * NOISE_SCALE * _dr
    keep = torch.rand(n, 1, 1, 1, device=image.device) < 0.5
    if _dr == 0.0:
        return image.clamp(0.0, 1.0)
    if _dr > 0.5:
        base = torch.roll(image, shifts=(1, 1), dims=(1, 2))
        shifted = base if NOISE_SCALE >= 0.9 else (0.5 * image + 0.5 * base)
        image = torch.where(keep, image, shifted)
    return (image * scale + bias).clamp(0.0, 1.0)


def contact(env):
    force = env.scene["contact_forces"].data.force_history
    # Sensor is explicitly ordered left, right; current force, not stale history maxima.
    return torch.linalg.vector_norm(force[:, :, 0], dim=-1) > 1.0


def physical(env, *, include_privileged=True):
    r = env.scene["robot"].data
    ids = body_ids(env, FEET)
    root = r.root_link_pos_w
    feet = r.body_link_pos_w[:, ids]
    fq = r.body_link_quat_w[:, ids]
    offset = geometry(env).sole_offset_tensor.to(feet).expand_as(feet)
    sole = feet + math_utils.quat_apply(fq, offset)
    foot_yaw = torch.atan2(
        2 * (fq[..., 0] * fq[..., 3] + fq[..., 1] * fq[..., 2]),
        1 - 2 * (fq[..., 2].square() + fq[..., 3].square()),
    )
    state = {
        "root": root,
        "yaw": r.heading_w,
        "sole": sole,
        "foot_yaw": foot_yaw,
        "contact": contact(env),
    }
    if include_privileged:
        q = r.root_link_quat_w[:, None, :].expand(-1, 2, -1)
        hands = body_ids(env, HANDS)
        state.update(
            feet_pos=math_utils.quat_apply_inverse(q, feet - root[:, None]),
            hands_pos=math_utils.quat_apply_inverse(q, r.body_link_pos_w[:, hands] - root[:, None]),
            feet_vel=math_utils.quat_apply_inverse(q, r.body_link_lin_vel_w[:, ids]),
        )
    return state


def privileged(env, unified_terrain=False):
    p = physical(env)
    geom = geometry(env)
    if unified_terrain:
        body, _, _ = geom.local_map(p["root"], p["yaw"])
        foot, valid = geom.patch(p["sole"], p["foot_yaw"], geom.foot_offsets)
        foot = torch.where(valid, foot - p["sole"][..., 2, None], 0).flatten(1)
    else:
        g = geom.labels(p["root"], p["yaw"], p["sole"], p["foot_yaw"])
        body, foot = g["hb"], g["hf"]
    x = torch.cat(
        (
            proprio(env),
            env.scene["robot"].data.root_link_lin_vel_b,
            p["feet_vel"].flatten(1),
            p["contact"].float(),
            p["hands_pos"].flatten(1),
            p["feet_pos"].flatten(1),
            body,
            foot,
        ),
        -1,
    )
    if x.shape[-1] != (461 if unified_terrain else 399):
        raise ValueError(f"Unexpected critic dimension {x.shape}")
    return x


def amp_frame(env, reference=False):
    r = env.scene["robot"].data
    if reference:
        ref = env.scene["motion_reference"]
        f = ref.reference_frame
        q = f.base_quat_w[:, 0]
        grav = math_utils.quat_apply_inverse(
            q, torch.tensor([0.0, 0.0, -1.0], device=env.device).expand(env.num_envs, 3)
        )
        linear = math_utils.quat_apply_inverse(q, f.base_lin_vel_w[:, 0])
        angular = math_utils.quat_apply_inverse(q, f.base_ang_vel_w[:, 0])
        joints = f.joint_pos[:, 0] - r.default_joint_pos
        vel = (f.joint_vel[:, 0] - r.default_joint_vel) * 0.05
        ids = [ref.body_names.index(n) for n in HANDS + FEET]
        limbs = f.link_pos_b[:, 0, ids].flatten(1)
    else:
        p = physical(env)
        grav = r.projected_gravity_b
        linear = r.root_link_lin_vel_b
        angular = r.root_link_ang_vel_b
        joints = r.joint_pos - r.default_joint_pos
        vel = (r.joint_vel - r.default_joint_vel) * 0.05
        limbs = torch.cat((p["hands_pos"].flatten(1), p["feet_pos"].flatten(1)), -1)
    return torch.cat((grav, linear, angular, joints, vel, limbs), -1)


AMP_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
    "left_shoulder_roll_link",
    "left_elbow_link",
    "left_wrist_yaw_link",
    "right_shoulder_roll_link",
    "right_elbow_link",
    "right_wrist_yaw_link",
)
"""The 12 bodies of the AMP_mjlab motion prior (legs, pelvis, arms) used as AMP features."""
AMP_ANCHOR = "torso_link"

AMP_VEL_BODIES = (
    "pelvis",
    "left_hip_roll_link",
    "left_knee_link",
    "left_ankle_roll_link",
    "right_hip_roll_link",
    "right_knee_link",
    "right_ankle_roll_link",
)
"""The 7 leg-chain bodies whose base-frame linear velocities join the AMP frame (2026-11-18)."""


def amp_body_frame(env, reference=False):
    """AMP feature frame: the 12 bodies' pose in the **torso frame** (AMP_mjlab layout).

    ``[pos_b(12*3), rotmat[:2](12*2)] = 60`` per frame. Deliberately *not* the joint-space frame
    this repo used before (gravity + base twist + 29 joints + 29 joint velocities + hands/feet):
    the base linear velocity inside that frame let the discriminator separate real from fake by
    "how fast it walks" alone (measured 0.494 vs 0.589 m/s on the up column), and 29 joint angles +
    velocities carry many style-irrelevant degrees of freedom.

    The temporal information now comes from stacking two frames (``history_length=2``), i.e. the
    AMP_mjlab ``(s_t, s_t+1)`` state pair.
    """
    if reference:
        ref = env.scene["motion_reference"]
        ids = [ref.body_names.index(n) for n in AMP_BODIES]
        pos_b = ref.data.link_pos_b[:, 0][:, ids]
        quat_b = ref.data.link_quat_b[:, 0][:, ids]
        # link_lin_vel_b is populated for the reference clips (velocity_estimation_method="frontward")
        vel_ids = [ref.body_names.index(n) for n in AMP_VEL_BODIES]
        vel_b = ref.data.link_lin_vel_b[:, 0][:, vel_ids]
    else:
        r = env.scene["robot"].data
        ids = body_ids(env, AMP_BODIES)
        anchor_ids = body_ids(env, (AMP_ANCHOR,))
        pos_w = r.body_link_pos_w[:, ids]
        quat_w = r.body_link_quat_w[:, ids]
        anchor_pos = r.body_link_pos_w[:, anchor_ids][:, 0]
        anchor_quat = r.body_link_quat_w[:, anchor_ids][:, 0]
        qa = anchor_quat[:, None, :].expand(-1, len(ids), -1)
        pos_b = math_utils.quat_apply_inverse(qa, pos_w - anchor_pos[:, None])
        vel_ids = body_ids(env, AMP_VEL_BODIES)
        # no base-frame link velocity on EntityData: rotate the world-frame one into the yaw frame
        root_yaw_q = yaw_quat(r.root_link_quat_w)
        qy = root_yaw_q[:, None, :].expand(-1, len(vel_ids), -1)
        vel_b = math_utils.quat_apply_inverse(qy, r.body_link_lin_vel_w[:, vel_ids])
        quat_b = math_utils.quat_mul(math_utils.quat_conjugate(qa), quat_w)
    # first two columns of the rotation matrix: orientation without the redundant 4th component
    # first two ROWS of the rotation matrix == 6 numbers per body (the AMP_mjlab layout)
    rot = math_utils.matrix_from_quat(quat_b)[..., :2, :]
    # + the 7 leg bodies' base-frame linear velocities (21 dims): without them the discriminator only
    # sees poses and the 0.02 s pair, so stride length / swing speed are invisible to the style prior.
    return torch.cat((pos_b.flatten(1), rot.flatten(1), vel_b.flatten(1)), -1)


def terrain_groups(env):
    from instinct_mj.tasks.stairs.mdp.events import column_motion_groups

    mapping = column_motion_groups(env.scene.terrain.cfg.terrain_generator)
    # Resolve semantic names, independent of the generator's dictionary order.
    aliases = {"flat": 0, "stairs_up": 1, "up": 1, "stairs_down": 2, "down": 2}
    try:
        table = torch.tensor([aliases[str(x)] for x in mapping], device=env.device)
    except KeyError as exc:
        raise ValueError(f"Unsupported SSR terrain groups {mapping}") from exc
    return table[env.scene.terrain.terrain_types]


def terrain_disc_groups(env):
    """Discriminator group per env: 0 = flat, 1 = stairs (up and down merged).

    The user directive (2026-11-17) is two AMP discriminators while keeping three terrain columns:
    ascending and descending are the two halves of *the same* staircase traversal, so one shared
    "stairs" discriminator sees both, while each column still samples its own reference clips
    (up column -> up clips, down column -> down clips, see ``resample_motion_by_terrain``).
    """
    table = torch.tensor([0, 1, 1], device=env.device)  # sampling group 0=flat 1=up 2=down
    return table[terrain_groups(env)]


def amp_history_valid(env):
    """Reject repeated reset padding and histories crossing a reference-clip reset.

    dataset_exhausted can reset just the motion sensor without resetting the
    robot or the observation history. Both clocks must span both AMP frames.
    """
    ref = env.scene["motion_reference"]
    valid = (
        (env.episode_length_buf >= 1)          # a 2-frame pair needs one previous frame
        & (ref._timestamp + 1e-6 >= 1 * env.step_dt)
        & ref.reference_frame.validity[:, 0].bool()
    )
    return valid[:, None]


def update_tread_progress(env) -> None:
    """Track **how far the feet have actually climbed** from the spawn tread, in metres.

    Replaces the earlier "count footfalls whose tread differs from the other foot" heuristic, which a
    single step onto the first riser could satisfy (so promotion was still possible by pacing on the
    platform). This tracks the running maximum of ``max(sole tread) - spawn_tread`` per environment,
    which is exactly the ``treads >= 2`` criterion the evaluation uses (two level-0 risers = 0.12 m).

    Independent of the reward set (the old counter lived inside ``rewards_ppo.valid_step_bonus`` and
    vanished when that reward was removed, silently disabling the curriculum gate).
    """
    from instinct_mj.rl.terrain_sampler import get_sampler

    asset = env.scene["robot"]
    feet_ids = body_ids(env, ("left_ankle_roll_link", "right_ankle_roll_link"))
    feet = asset.data.body_link_pos_w[:, feet_ids, :]
    sampler = get_sampler(env, env.device)
    tread = sampler._foot_ground(feet[..., :2])                  # (N, 2)
    highest = tread.max(dim=1).values

    spawn = getattr(env, "_tread_spawn_ground", None)
    reset_mask = getattr(env, "_tread_reset_mask", None)
    if spawn is None or spawn.shape != highest.shape:
        spawn = highest.clone()
        env._tread_spawn_ground = spawn
        env._tread_reset_mask = torch.zeros_like(highest, dtype=torch.bool)
        reset_mask = env._tread_reset_mask
    if reset_mask is not None and bool(reset_mask.any()):
        # Per-env spawn refresh. A global "pending" flag would re-baseline EVERY env's spawn tread
        # whenever a single env reset, restarting everyone's measured climb from wherever they stand --
        # the promotion gate would then never see 0.12 m and the level could only fall (observed
        # 2026-11-19: level decayed to 0.61 and stopped rising).
        spawn = torch.where(reset_mask, highest, spawn)
        env._tread_spawn_ground = spawn
        env._tread_reset_mask.zero_()
    gain = getattr(env, "_tread_gain", None)
    if gain is None or gain.shape != highest.shape:
        gain = torch.full_like(highest, -1.0e9)
        env._tread_gain = gain
    env._tread_gain = torch.maximum(gain, highest - spawn)


