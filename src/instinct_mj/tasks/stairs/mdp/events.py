"""Reset-time events of the stairs task: pair each robot's AMP reference motion with its terrain.

Why this event exists
---------------------
``Instinct-stairs-Teleop-SuperMimic-G1-V0`` trains three reference-motion groups and three terrain
columns, and each group must only be used on its own terrain (flat clips on flat ground, up-stairs
clips on up-stairs, down-stairs clips on down-stairs).

``AmassMotion`` samples one motion per environment at reset, but the reset sequence in mjlab is

    curriculum -> sim.reset -> **scene.reset (sensors, incl. motion_reference)** -> reset events

so the stock motion resampling happens *before* the ``reset_terrain_type`` event re-picks the env's
terrain column (and before ``reset_base`` rewrites ``env_origins``). Sampling there would pair the
reference with the *previous* episode's terrain.

``resample_motion_by_terrain`` is a ``mode="reset"`` event that must be placed **right after**
``reset_terrain_type`` (and before ``reset_base``): it

1. reads the env's freshly chosen terrain column (``terrain.terrain_types``),
2. maps that column to the reference-motion group declared by the terrain config
   (``COLUMN_TO_MOTION_GROUP``),
3. hands the per-env groups to the ``TerrainGroupedAmassMotion`` buffers, and
4. re-runs ``MotionReferenceManager.reset`` so the reference motion (and its start time, and its
   origin -- already updated by ``reset_terrain_type``) is sampled from the matching group.

Steps 3+4 leave the reference exactly as a stock reset would, only conditioned on the terrain the
robot is actually standing on.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from mjlab.managers import SceneEntityCfg

DEFAULT_COLUMN_TO_MOTION_GROUP = {
    "flat": "flat",
    "stairs_up": "up",
    "stairs_down": "down",
}
"""Sub-terrain name -> AMP reference-motion group; mirrors ``stairs_env_cfg.COLUMN_TO_MOTION_GROUP``."""


def proportional_counts(num_envs: int, proportions: Sequence[float]) -> list[int]:
    """Largest-remainder split of ``num_envs`` over ``proportions`` (exactly ``num_envs`` total).

    Mirrors the helper mjlab uses when it allocates environments to terrain columns itself, so the
    stairs task can enforce the same 30/35/35 split after the terrain importer has built the map.
    """
    p = np.asarray(proportions, dtype=np.float64)
    if p.size == 0 or p.sum() <= 0:
        raise ValueError("proportional_counts needs at least one positive proportion")
    p = p / p.sum()
    exact = p * float(num_envs)
    counts = np.floor(exact).astype(int)
    remainder = int(num_envs - counts.sum())
    if remainder > 0:
        order = np.argsort(-(exact - counts), kind="stable")
        for i in range(remainder):
            counts[order[i % counts.size]] += 1
    return counts.tolist()


def assign_terrain_quota(env, env_ids: Sequence[int] | None = None):
    """Startup event: allocate environments to terrain columns *by proportion* (30/35/35).

    Why this event is needed
    ------------------------
    mjlab's own terrain entity allocates environments to columns with the sub-terrain proportions
    (``TerrainEntity._configure_env_origins(origins, proportions)``), but the Instinct terrain
    importer re-configures the origins with ``configure_env_origins(origins)`` **without**
    proportions, and the base class then falls back to an *equal* split. With three columns that
    means a hard-coded 1/3-1/3-1/3 instead of 30/35/35, which silently decouples the reference-motion
    budget from the number of robots on each terrain.

    This event restores the documented split at startup (after the command manager exists, so the
    per-terrain command ranges can be refreshed in the same step). It is a no-op for a task whose
    columns are already proportional.
    """
    terrain = env.scene.terrain
    generator_cfg = getattr(terrain.cfg, "terrain_generator", None)
    if generator_cfg is None or not getattr(generator_cfg, "curriculum", False):
        return
    proportions = [float(sub.proportion) for sub in generator_cfg.sub_terrains.values()]
    num_columns = len(proportions)
    if num_columns == 0 or terrain.terrain_origins is None:
        return

    counts = proportional_counts(env.num_envs, proportions)
    device = terrain.terrain_types.device
    types = torch.repeat_interleave(
        torch.arange(num_columns, device=device, dtype=terrain.terrain_types.dtype),
        torch.tensor(counts, device=device),
    )
    terrain.terrain_types[:] = types
    origins = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    # ``TerrainImporter.env_origins`` and ``scene.env_origins`` are normally the same tensor (the
    # motion-reference manager holds it by reference), but assign both in place when they differ so
    # that no consumer keeps a stale copy.
    terrain_origins = getattr(terrain, "env_origins", None)
    if terrain_origins is not None and terrain_origins is not env.scene.env_origins:
        terrain_origins[:] = origins
    env.scene.env_origins[:] = origins
    print(f"[terrain-quota] envs per column {counts} (proportions {np.round(proportions, 3).tolist()})", flush=True)
    refresh_command_ranges(env)


def refresh_command_ranges(env) -> None:
    """Re-derive the per-terrain command ranges from ``terrain.terrain_types``.

    ``PoseVelocityCommand.assign_velocity_ranges`` runs once at command init, i.e. **before** the
    ``assign_terrain_quota`` startup event re-splits the columns. Without this call the per-env
    ranges would keep the values derived from the importer's equal-split assignment, and the
    documented per-terrain ranges (flat 0.15-1.0, stairs 0.20-0.55 m/s) would not actually hold.
    It is kept on every reset as well: the column is fixed per env in this task, but the call is
    idempotent and cheap, and it keeps the ranges correct if column resampling is ever re-enabled.
    """
    command_manager = getattr(env, "command_manager", None)
    if command_manager is None:
        return
    try:
        command = command_manager.get_term("base_velocity")
    except (KeyError, ValueError):
        return
    assign = getattr(command, "assign_velocity_ranges", None)
    if callable(assign):
        assign()


def column_sub_terrain_indices(terrain_generator_cfg) -> np.ndarray:
    """Index (in ``sub_terrains`` order) of the sub-terrain built on every generated column.

    Curriculum mode (the only mode the stairs task uses): the generator lays out one column per
    sub-terrain, so column ``i`` *is* sub-terrain ``i``. Random mode (kept for completeness, would
    only be hit if ``curriculum=False``): sub-terrains are drawn per column by proportion, reconstructed
    with the same inverse-CDF lookup. Mirrors ``mjlab.terrains.terrain_entity`` / ``TerrainImporter``.
    """
    names = list(terrain_generator_cfg.sub_terrains.keys())
    if terrain_generator_cfg.curriculum:
        return np.arange(len(names), dtype=np.int32)
    proportions = np.array([sub_cfg.proportion for sub_cfg in terrain_generator_cfg.sub_terrains.values()])
    proportions = proportions / proportions.sum()
    cumulative = np.cumsum(proportions)
    return np.array(
        [
            int(np.min(np.where((index / terrain_generator_cfg.num_cols) + 0.001 < cumulative)[0]))
            for index in range(terrain_generator_cfg.num_cols)
        ],
        dtype=np.int32,
    )


def column_motion_groups(terrain_generator_cfg, column_to_group: dict | None = None) -> list[str]:
    """Reference-motion group name of every generated terrain column."""
    mapping = dict(DEFAULT_COLUMN_TO_MOTION_GROUP if column_to_group is None else column_to_group)
    names = list(terrain_generator_cfg.sub_terrains.keys())
    groups: list[str] = []
    for sub_index in column_sub_terrain_indices(terrain_generator_cfg):
        name = names[int(sub_index)] if 0 <= int(sub_index) < len(names) else ""
        group = mapping.get(name)
        if group is None:
            # Unknown column name: fall back to the same name convention the selection table uses.
            low = name.lower()
            group = "down" if "down" in low else ("up" if "up" in low else "flat")
        groups.append(str(group))
    return groups


def resample_motion_by_terrain(
    env,
    env_ids: Sequence[int] | torch.Tensor,
    enabled: bool = True,
    motion_ref_cfg: SceneEntityCfg = SceneEntityCfg("motion_reference"),
    column_to_group: dict | None = None,
) -> None:
    """Pair each reset env's reference motion with the terrain column it was just placed on.

    Args:
      env: The environment.
      env_ids: Environments being reset (the event manager passes the concrete reset ids).
      enabled: Set ``False`` to fall back to the stock global ``motion_weights`` sampling.
      motion_ref_cfg: The motion reference sensor (``motion_reference``).
      column_to_group: Optional override of the sub-terrain-name -> group mapping.

    Ordering: must run after ``reset_terrain_type`` (which rewrites ``terrain_types`` /
    ``env_origins``) and before ``reset_base`` (so this reset is never overwritten by the spawn
    logic, and the reference origin is the new cell).
    """
    if not enabled or env_ids is None or len(env_ids) == 0:
        return

    terrain = env.scene.terrain
    generator_cfg = getattr(terrain.cfg, "terrain_generator", None)
    if generator_cfg is None:
        return  # flat-plane terrain: no columns, nothing to pair

    manager = env.scene[motion_ref_cfg.name]
    groups_by_column = column_motion_groups(generator_cfg, column_to_group)
    if not groups_by_column:
        return

    if isinstance(env_ids, slice):
        # Defensive: the env resolves reset ids to concrete indices, but a slice would still be a
        # valid reset selection for a caller that forwards a slice directly.
        env_ids = torch.arange(terrain.terrain_types.numel(), device=terrain.terrain_types.device)[env_ids]
    env_ids_t = torch.as_tensor(env_ids, dtype=torch.long, device=terrain.terrain_types.device)
    if env_ids_t.numel() == 0:
        return
    types = terrain.terrain_types[env_ids_t].clamp(min=0, max=len(groups_by_column) - 1)

    updated = False
    for buffer in manager.motion_buffers.values():
        if not hasattr(buffer, "set_env_motion_group"):
            continue
        group_ids = torch.tensor(
            [buffer.group_index(groups_by_column[int(c)]) for c in types.tolist()],
            dtype=torch.long,
            device=terrain.terrain_types.device,
        )
        # Environments whose column maps to a group the selection table does not contain stay
        # ``-1`` (unconstrained) instead of erroring out mid-training.
        buffer.set_env_motion_group(env_ids_t, group_ids)
        updated = True

    if updated:
        # Re-sample motion / start time / origin now that the groups are correct. This is the same
        # reset the stock sensor already ran earlier in the sequence, just terrain-conditioned.
        manager.reset(env_ids_t)
    _apply_stair_start(env, env_ids_t, generator_cfg)
    # The column may have changed (terrain curriculum / any future column resampler), so the
    # per-terrain command ranges must follow it -- see ``refresh_command_ranges``.
    refresh_command_ranges(env)


def _apply_stair_start(env, env_ids_t, generator_cfg) -> None:
    """Spawn a fraction of the stair envs already standing on a tread (state-distribution bootstrap).

    Across v2..v10 the down-stairs column was solved (13 treads, alternation 0.76-0.94, no falls) while
    the up-stairs column never gained a centimetre: the policy walks to the riser, lifts the foot
    (swing duration 0.09 -> 0.26 s) and stops. It never *experiences* standing on a tread and continuing,
    so no reward can be collected from that state. This places a fraction of the stair environments
    directly on tread 1 or 2 at the start of the episode, so the climb potential and the step-up events
    can actually be sampled.

    Controlled by ``INSTINCT_STAIR_STAIR_START`` (probability, default 0 = disabled).
    """
    import os

    prob = float(os.environ.get("INSTINCT_STAIR_STAIR_START", "0.0"))
    if prob <= 0.0 or env_ids_t.numel() == 0:
        return
    import torch

    terrain = env.scene.terrain
    names = list(generator_cfg.sub_terrains)
    n_rows = float(terrain.terrain_origins.shape[0])
    types = terrain.terrain_types[env_ids_t].tolist()
    levels = terrain.terrain_levels[env_ids_t].tolist()
    for env_id, column, level in zip(env_ids_t.tolist(), types, levels):
        sub = generator_cfg.sub_terrains[names[int(column)]]
        if not getattr(sub, "inverted", None) and not hasattr(sub, "step_height_range"):
            continue
        if not torch.rand(()) < prob:
            continue
        lo, hi = getattr(sub, "step_height_range", (0.0, 0.0))
        tread = float(getattr(sub, "step_width", 0.0))
        half = float(getattr(sub, "platform_width", 0.0)) / 2.0
        if tread <= 0.0 or half <= 0.0:
            continue
        t = 0.0 if n_rows <= 1 else float(level) / (n_rows - 1.0)
        rise = float(lo) + (float(hi) - float(lo)) * t
        # ``INSTINCT_STAIR_START_AT_RISER=1`` puts the spawn right on the riser line instead of a tread
        # centre, so the first step must go up immediately (state-shaping for the strict "one tread per
        # step" gait the user asked for).
        at_riser = os.environ.get("INSTINCT_STAIR_START_AT_RISER", "0") == "1"
        k = 1 if bool(torch.rand(()) < 0.5) else 2          # which tread to start on
        sign = 1.0 if bool(getattr(sub, "inverted", False)) else -1.0
        origin = terrain.terrain_origins[int(level), int(column)]
        x_off = (half + k * tread) if at_riser else (half + (k - 0.5) * tread)
        env.scene.env_origins[env_id] = torch.stack((
            origin[0] + sign * x_off,
            origin[1],
            origin[2] + sign * k * rise,
        ))


def mirror_leg_start(env, env_ids, probability: float = 0.5, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """With probability ``probability``, swap the left/right leg joint targets at reset (mirror start).

    Play observations: *"the first step is always the left leg -- there is no mirrored stepping"*. The
    default reset pose is identical for every episode, so the policy is free to learn a single
    left-leading gait and never has to control the right leg as the leader. Mirroring the initial leg
    pose for half of the resets forces it to be able to lead with either foot, which is the pre-condition
    for the strict alternating stair gait the user asked for.

    Runs after ``reset_robot_joints`` (so it mirrors the actual default pose) and before physics.
    Controlled by ``INSTINCT_STAIR_MIRROR_START`` (default 0.5).
    """
    import torch

    from instinct_mj.assets.unitree_g1 import (
        G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping as _mapping,
        G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf as _reverse,
    )

    robot = env.scene[asset_cfg.name]
    names = list(robot.joint_names)
    if len(names) != len(_mapping):
        return
    # Audit B07: the first version swapped left/right positions directly but negated *every* swapped
    # velocity, which is not a mirror (hip pitch keeps its sign, hip roll/yaw flip, ...). The asset
    # already carries the correct per-joint mapping (mirror counterpart index) and sign table; using
    # it makes the transformation a single linear map applied identically to positions and velocities.
    mapping = torch.tensor(_mapping, dtype=torch.long, device=env.device)   # (29,) counterpart indices
    signs = torch.tensor(_reverse, dtype=torch.float32, device=env.device)  # (29,) per-joint signs
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    if ids.numel() == 0:
        return
    pick = (torch.rand(ids.numel(), device=env.device) < float(probability)).nonzero(as_tuple=False).squeeze(-1)
    if pick.numel() == 0:
        return
    chosen = ids[pick]
    q = robot.data.joint_pos[chosen]
    v = robot.data.joint_vel[chosen]
    q_new = q[:, mapping] * signs
    v_new = v[:, mapping] * signs
    robot.write_joint_state_to_sim(q_new, v_new, env_ids=chosen)


def record_stair_start_z(env, env_ids, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")):
    """Remember each env's root height at reset (used by the ``climb_progress`` reward).

    Must run *after* the base reset so the recorded height is the actual spawn height.
    """
    import torch

    robot = env.scene[asset_cfg.name]
    z = robot.data.root_link_pos_w[:, 2]
    buf = getattr(env, "_stairs_start_z", None)
    if buf is None or buf.shape != z.shape:
        env._stairs_start_z = torch.zeros_like(z)
        buf = env._stairs_start_z
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=z.device)
    # audit 2026-11-15 §6.3: the per-step gain cache must be reset **only for the envs that reset**.
    # Writing all rows let a respawn (lower->higher root height) manufacture a +0.05 "climb" on the
    # next reward step, and it also changed other envs' state.
    prev = getattr(env, "_stairs_prev_z", None)
    if prev is None or prev.shape != z.shape:
        env._stairs_prev_z = z.clone()
        prev = env._stairs_prev_z
    prev[ids] = z[ids]
    buf[ids] = z[ids]
