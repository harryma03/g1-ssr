"""Curriculum terms of the stairs task.

The parkour task promotes a terrain level from the velocity-tracking exponential alone. On the
stairs this is not a passing criterion: with a 0.2-0.55 m/s stair command range, a robot that stands
still in front of the first step still scores

.. math::

    \\exp\\left(-\\frac{\\lVert v_{\\mathrm{cmd}} \\rVert^2}{0.5^2}\\right)
    = 0.85 \\ (v_{\\mathrm{cmd}} = 0.2\\ \\mathrm{m/s}),\\quad
      0.53 \\ (v_{\\mathrm{cmd}} = 0.4\\ \\mathrm{m/s})

which is above the 0.5 promotion threshold. Velocity tracking therefore cannot distinguish "climbed
the flight" from "stood at the bottom", and a policy that stalls next to a step would still ratchet
the difficulty up.

``terrain_levels_by_travel`` keeps the tracking score as a *necessary* condition (it must still walk
in the commanded direction) and adds an observable, hard-to-fake **travel** requirement: the robot's
horizontal displacement from its spawn origin at the end of the episode. Because the walking target
sits 3.7 m outward on the far landing, crossing the flight necessarily moves the robot several
metres away from the spawn platform, while standing / marching in place stays within the 2.5 m
platform. Standing-command episodes are excluded from both promotion and demotion so they neither
inflate nor deflate the terrain progress (they are reported separately by the command metrics).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv


def terrain_levels_by_travel(
    env: ManagerBasedRlEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_vel_threshold: tuple = (0.25, 0.5),
    ang_vel_threshold: tuple = (0.0, 0.0),
    min_travel_up: float = 2.0,
    min_travel_down: float = 0.5,
    min_climb_up: float = 0.07,
    min_drop_down: float = 0.07,
    min_valid_steps: float = 2.0,
) -> torch.Tensor:
    """Promote/demote the terrain level from velocity tracking **and** actual travel from spawn.

    Args:
      env: The environment.
      env_ids: Environments whose episode just ended.
      asset_cfg: Robot articulation.
      lin_vel_threshold: ``(demote_below, promote_above)`` on the tracking exponential (unchanged
        from the parkour task).
      ang_vel_threshold: Same for yaw tracking.
      min_travel_up: Horizontal distance from the spawn origin (m) required to promote. The spawn
        platform is 2.5 m across, so this cannot be satisfied by pacing around the platform; the
        target is 3.7 m away on the far landing.
      min_travel_down: Below this distance (m) the episode counts as "did not move" and demotes,
        which is what makes falls near the spawn and stalled attempts cost a level.
      min_climb_up: Vertical progress (m) required to promote on the **up** column. Horizontal travel
        alone is not evidence of stair ability: at 5000 iterations the SSR run satisfied ``travel >
        0.8`` by walking into the first riser, the curriculum promoted every robot to level 4, and the
        policy never learned level 0 (measured 0/8 at levels 0 and 4 afterwards).
      min_drop_down: Same for the **down** column (descending lowers the root below the cell origin).
      min_valid_steps: Confirmed new-tread contacts required to promote (see
        ``rewards_ppo.valid_step_bonus``). A failed termination can never promote.

    Returns:
      Mean terrain level of the reset envs (logged as before).
    """
    asset = env.scene[asset_cfg.name]
    terrain = env.scene.terrain
    command = env.command_manager.get_term("base_velocity")
    failed = getattr(env, "_last_failed_termination", None)
    if failed is None:
        terminated_by_failure = torch.zeros(len(env_ids), dtype=torch.bool, device=env.device)
    else:
        terminated_by_failure = failed[env_ids]

    tracking_xy = command.metrics["tracking_exp_vel_xy"][env_ids]
    tracking_yaw = command.metrics["tracking_exp_vel_yaw"][env_ids]

    # Net horizontal displacement from the cell's spawn origin (``env_origins`` is that spawn point
    # and is only rewritten when the level changes).
    displacement = asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2]
    travel = torch.linalg.vector_norm(displacement, dim=-1)

    # Standing-command episodes say nothing about stair ability: leave the level untouched.
    is_standing = getattr(command, "is_standing_env", None)
    if is_standing is not None:
        eligible = ~is_standing[env_ids]
    else:  # pragma: no cover - every parkour/stairs command term defines it
        eligible = torch.ones_like(travel, dtype=torch.bool)

    # Vertical evidence relative to the ROOT height at spawn (audit 2026-11-15 §6.2).
    # ``env_origins[..., 2]`` is the spawn *ground* level, while a standing G1 root sits ~0.7-0.8 m
    # above it: comparing root_z to the origin made ``up_ok`` always true (no gate at all) and made
    # ``down_ok`` unreachable. Use the recorded spawn root height instead.
    start_z = getattr(env, "_stairs_start_z", None)
    root_z = asset.data.root_link_pos_w[env_ids, 2]
    if start_z is None or start_z.shape[0] != asset.data.root_link_pos_w.shape[0]:
        vertical = torch.zeros_like(root_z)
    else:
        vertical = root_z - start_z[env_ids]
    column = terrain.terrain_types[env_ids]
    vertical_ok = (
        (column == 0)
        | ((column == 1) & (vertical >= min_climb_up))
        | ((column == 2) & (vertical <= -min_drop_down))
    )

    # Real new-tread evidence (report §5.1): a promotion needs at least ``min_valid_steps`` confirmed
    # contacts on a *different* tread, and a failed termination must never promote (the old rule
    # promoted on horizontal travel + root height, which lateral motion or a fall+reset could fake).
    # read the *finished* episode's count (snapshotted before the per-episode counter is zeroed)
    # FAIL CLOSED: a missing counter must never promote. The previous ``ones_like`` fallback let the
    # level climb to 5.4 while the policy scored 0/8 at levels 2-4 (the reward-side counter had been
    # removed together with ``valid_step``). ``_tread_gain_last`` is the feet's actual climb from the
    # spawn tread in metres, maintained by ``rl.stairs_ssr.mdp.update_tread_progress`` every step.
    # Two level-0 risers (0.12 m) is the same evidence the evaluation calls "treads >= 2".
    climb = getattr(env, "_tread_gain_last", None)
    if climb is None:
        step_ok = torch.zeros_like(travel, dtype=torch.bool)
    else:
        step_ok = (climb[env_ids].abs() >= 0.12)

    move_up = (
        (tracking_xy > lin_vel_threshold[1])
        & (tracking_yaw > ang_vel_threshold[1])
        & (travel > min_travel_up)
        & vertical_ok
        & step_ok
        & (~terminated_by_failure)
        & eligible
    )
    # Symmetric gate: on a stair column an episode that never climbed >= 0.12 m (two level-0 risers)
    # counts as a failure and demotes. Without this the level decayed at ~0.09 per 50 iterations
    # (measured 20:56, 5.785 -> 5.693) because pacing on the 2.5 m spawn platform satisfies
    # ``travel > 0.5`` and the tracking threshold, so nothing ever demoted -- the mirror image of the
    # old "pacing promotes" bug.
    stalled = (~step_ok) & (column != 0)
    move_down = (
        (tracking_xy < lin_vel_threshold[0]) | (travel < min_travel_down) | stalled
    ) & eligible
    move_down = move_down & ~move_up

    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())


def staged_terrain_quota(
    env,
    env_ids,
    asset_cfg=None,
    stages: tuple[tuple[float, tuple[float, float, float]], ...] = (
        (48_000.0, (1.0, 0.0, 0.0)),   # stage 0: floor warm-up only (first ~1500 iterations)
        (96_000.0, (0.60, 0.20, 0.20)),  # stage 1: introduce the stairs (~3000 iterations)
        (float("inf"), (0.30, 0.35, 0.35)),  # stage 2: the documented 30/35/35 split
    ),
):
    """Migrate the env -> terrain-column allocation across training stages (flat warm-up).

    Why this exists
    ---------------
    The first four training attempts (v2..v5) all failed the 10k behavioural check the same way: the
    *flat* column was solved (level 5.8, ep_len 950, 6% termination) while both stair columns stayed at
    level 0 with 98-100% termination and zero net height gain. The policy was still learning to walk in
    the first ~5000 iterations, and 70% of the environments were burning those samples on a stair they
    could not climb -- the stair shaping terms (foot lift, foothold) only pay *near a riser*, so nothing
    engaged them.

    This curriculum gives the policy a floor-only warm-up and then migrates the population onto the stair
    columns, so the same 10k budget is spent learning to walk first and to step second.

    How
    ---
    Runs as a curriculum term (curriculum runs before the reset events, so the column change also reaches
    ``resample_motion_reference`` / ``refresh_command_ranges`` in the same reset). It only touches the
    environments that are resetting in this call -- greedy: each resetting env is moved to the column that
    is currently furthest below the stage target, so the population converges to the target without ever
    teleporting an episode mid-flight. An env that changes column has its level clamped to
    ``max_init_terrain_level`` so it does not get dropped onto a hard stair.
    """
    import numpy as np
    import torch

    from .events import refresh_command_ranges

    terrain = env.scene.terrain
    if terrain.terrain_origins is None or not getattr(terrain.cfg.terrain_generator, "curriculum", False):
        return
    step = float(getattr(env, "common_step_counter", 0))
    target_shape = None
    for threshold, proportions in stages:
        if step < threshold:
            target_shape = proportions
            break
    if target_shape is None:
        target_shape = stages[-1][1]
    props = np.asarray(target_shape, dtype=float)
    if props.size != len(terrain.cfg.terrain_generator.sub_terrains) or props.sum() <= 0:
        return
    props = props / props.sum()
    target = props * float(env.num_envs)

    counts = torch.bincount(terrain.terrain_types, minlength=props.size).cpu().numpy().astype(float)
    ids = env_ids if env_ids is not None else torch.arange(env.num_envs, device=env.device)
    changed = False
    max_init = int(getattr(terrain.cfg, "max_init_terrain_level", -1))
    for env_id in ids.tolist():
        old = int(terrain.terrain_types[env_id])
        column = int((target - counts).argmax())
        if old != column:
            # Audit B05: the loop used to do ``counts[column] += 1`` without releasing the env's old
            # column, so the running count drifted away from the real population and a bulk reset
            # reshaped any distribution into [34, 33, 33] (reproduced for both [100,0,0] and
            # [30,35,35] starts). Release first, then take the new spot; an env that keeps its column
            # keeps its count unchanged.
            counts[old] -= 1
            terrain.terrain_types[env_id] = column
            if 0 <= max_init:
                terrain.terrain_levels[env_id] = torch.clamp(terrain.terrain_levels[env_id], max=max_init)
            counts[column] += 1
            changed = True
    if not changed:
        return
    env.scene.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    terrain_origins = getattr(terrain, "env_origins", None)
    if terrain_origins is not None and terrain_origins is not env.scene.env_origins:
        terrain_origins[:] = env.scene.env_origins
    refresh_command_ranges(env)
