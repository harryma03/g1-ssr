"""Self-check of the stairs task (no pytest, no GPU required for the config-level sections).

Run::

    MUJOCO_GL=egl .venv/bin/python scripts/stairs/check_stairs_task.py            # config + sampling checks
    MUJOCO_GL=egl .venv/bin/python scripts/stairs/check_stairs_task.py --terrain  # also build the terrain map

Sections
--------
1. AMP selection table -- 30/35/35 budgets, per-file weights, group labels.
2. Terrain config -- exactly three terrains, proportions, curriculum, stair geometry knobs, direction.
3. Env cfg -- terrain/AMP/command wiring, reset-event ordering, parkour task untouched.
4. Agent cfg -- the network is *identical* to the parkour task.
5. Pairing -- the grouped sampler only returns motions of the environment's terrain group.
6. Pairing event -- column -> group mapping, one manager reset, sampled motion == terrain column.
7. (``--amp``) AMP buffer -- build the real buffer (69 npz, task cfg) and reset it per group.
8. Semantics -- column quota, per-terrain command ranges, travel-gated curriculum (mocks).
9. (``--terrain``) Terrain map -- column heights, up/down direction, target patches, flatness.
"""

from __future__ import annotations

import argparse
import collections
import sys
import types

import yaml

REPO_ROOT = "/".join(__file__.split("/")[:-3])
sys.path.insert(0, f"{REPO_ROOT}/src")


FAIL: list[str] = []
OK: list[str] = []


def check(condition: bool, label: str, detail: str = "") -> bool:
    if condition:
        OK.append(label)
        print(f"  PASS  {label}" + (f"   [{detail}]" if detail else ""))
    else:
        FAIL.append(label)
        print(f"  FAIL  {label}" + (f"   [{detail}]" if detail else ""))
    return condition


# ---------------------------------------------------------------------------------------------------
def section_table():
    print("\n[1] AMP selection table (30 / 35 / 35)")
    from instinct_mj.tasks.stairs.config.g1.g1_stairs_env_cfg import STAIRS_AMP_SELECTION_YAML

    data = yaml.safe_load(open(STAIRS_AMP_SELECTION_YAML))
    files, weights, groups = data["selected_files"], data["motion_weights"], data["motion_groups"]
    check(len(files) == len(weights) == len(groups) == 69, "69 motion files / weights / groups", str(len(files)))
    budget = collections.defaultdict(float)
    for w, g in zip(weights, groups, strict=True):
        budget[g] += w
    check(abs(budget["flat"] - 0.30) < 1e-9, "flat budget == 30%", f"{budget['flat']:.4f}")
    check(abs(budget["up"] - 0.35) < 1e-9, "up budget == 35%", f"{budget['up']:.4f}")
    check(abs(budget["down"] - 0.35) < 1e-9, "down budget == 35%", f"{budget['down']:.4f}")
    check(abs(sum(weights) - 1.0) < 1e-9, "weights sum to 1", f"{sum(weights):.6f}")
    counts = collections.Counter(groups)
    check(
        counts == {"down": 44, "up": 24, "flat": 1},
        "group file counts (1 flat / 24 up / 44 down)",
        str(dict(counts)),
    )
    # the whole original parkour clip is one file: it must carry the entire 30%
    flat_files = [f for f, g in zip(files, groups, strict=True) if g == "flat"]
    check(
        flat_files == ["parkour_motion_without_run_retargetted.npz"],
        "flat group is the original parkour clip",
        str(flat_files),
    )


def section_terrain():
    print("\n[2] Terrain config (flat / up-stairs / down-stairs only)")
    from instinct_mj.tasks.stairs.config import stairs_env_cfg as T

    gen = T.STAIRS_TERRAINS_CFG
    names = list(gen.sub_terrains)
    check(names == ["flat", "stairs_up", "stairs_down"], "exactly three sub-terrains", str(names))
    check(gen.curriculum, "curriculum mode (one column per terrain type)")
    check(
        gen.num_cols == len(names),
        "num_cols matches the column count (bounds termination sizing)",
        str(gen.num_cols),
    )
    props = {n: s.proportion for n, s in gen.sub_terrains.items()}
    wanted = {"flat": 0.30, "stairs_up": 0.35, "stairs_down": 0.35}
    check(
        all(abs(props[k] - v) < 1e-9 for k, v in wanted.items()),
        "proportions == AMP mixture (30/35/35)",
        str(props),
    )
    flat = gen.sub_terrains["flat"]
    check(list(flat.noise_scale) == [0.0, 0.0], "flat column is perfectly planar at every level", str(flat.noise_scale))
    up, down = gen.sub_terrains["stairs_up"], gen.sub_terrains["stairs_down"]
    check(
        type(up).__name__ == "PerlinInvertedPyramidStairsTerrainCfg",
        "up-stairs uses the inverted generator",
        type(up).__name__,
    )
    check(
        type(down).__name__ == "PerlinPyramidStairsTerrainCfg",
        "down-stairs uses the normal generator",
        type(down).__name__,
    )
    check(
        up.step_height_range == down.step_height_range,
        "same riser curriculum on both stair columns",
        str(up.step_height_range),
    )
    lo, hi = up.step_height_range
    check(abs(lo - 0.10) < 1e-9, "level 0 riser == 0.10 m (curriculum spec: 10 -> 20 cm)", f"{lo:.3f}")
    check(hi > lo, "top level riser is beyond the AMP data", f"{hi:.3f}")
    check(abs(up.step_width - 0.30) < 1e-9, "tread == 0.30 m (spec; G1 sole is 0.206 m)", f"{up.step_width:.3f}")
    check(
        up.platform_width == down.platform_width == T._PLATFORM_WIDTH,
        "same mid platform on both stair columns",
        f"{up.platform_width}",
    )
    for name, cfg in gen.sub_terrains.items():
        patches = cfg.flat_patch_sampling
        check(patches is not None and "target" in patches, f"{name}: has 'target' flat patches for PoseVelocityCommand")
        check(patches["target"].num_patches == 50, f"{name}: 50 target patches")
    check(
        T.COLUMN_TO_MOTION_GROUP == {"flat": "flat", "stairs_up": "up", "stairs_down": "down"},
        "column -> AMP group mapping",
        str(T.COLUMN_TO_MOTION_GROUP),
    )
    from instinct_mj.tasks.stairs.mdp.events import column_motion_groups

    check(
        column_motion_groups(gen) == ["flat", "up", "down"],
        "column order: flat, up, down",
        str(column_motion_groups(gen)),
    )


def section_env():
    print("\n[3] Environment config wiring")
    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.tasks.registry import load_env_cfg

    cfg = load_env_cfg("Instinct-stairs-Teleop-SuperMimic-G1-V0")
    gen = cfg.scene.terrain.terrain_generator
    check(list(gen.sub_terrains) == ["flat", "stairs_up", "stairs_down"], "training terrain has the three columns")
    check(cfg.scene.terrain.terrain_type == "hacked_generator", "terrain importer still the heightfield generator")
    check(
        cfg.scene.terrain.max_init_terrain_level == 2,
        "curriculum starts on the AMP-matched levels",
        str(cfg.scene.terrain.max_init_terrain_level),
    )

    cmd = cfg.commands["base_velocity"]
    check(
        set(cmd.velocity_ranges) == set(gen.sub_terrains),
        "velocity ranges cover exactly the three terrains",
        str(list(cmd.velocity_ranges)),
    )
    check(cmd.random_velocity_terrain is None, "no random-velocity stand terrain (it was deleted)")
    stair_range = cmd.velocity_ranges["stairs_up"]["lin_vel_x"]
    check(
        stair_range[0] >= 0.15 and stair_range[1] <= 0.6,
        "stair command range is trackable (0.2-0.55 m/s)",
        str(stair_range),
    )
    check(cmd.velocity_ranges["flat"]["lin_vel_x"] == (0.15, 1.0), "flat keeps the parkour command range")

    sensor = next(s for s in cfg.scene.sensors if s.name == "motion_reference")
    mb = sensor.motion_buffers["run_walk"]
    check(
        type(mb).__name__ == "TerrainGroupedAmassMotionCfg",
        "AMP buffer is the terrain-grouped buffer",
        type(mb).__name__,
    )
    check(
        mb.filtered_motion_selection_filepath.endswith("stairs_amp_selection.yaml"),
        "AMP table is the stairs mixture",
        mb.filtered_motion_selection_filepath,
    )
    check(mb.require_motion_groups is True, "grouped sampling cannot silently fall back")

    # --- reference-motion preprocessing must be the parkour one (audit 4.3) ---
    park = load_env_cfg("Instinct-Parkour-Target-Amp-SuperMimic-G1-v0")
    pmb = next(s for s in park.scene.sensors if s.name == "motion_reference").motion_buffers["run_walk"]
    for field in (
        "motion_start_from_middle_range",
        "motion_interpolate_func",
        "motion_target_framerate",
        "ensure_link_below_zero_ground",
        "velocity_estimation_method",
        "retargetting_func",
        "motion_start_height_offset",
        "buffer_device",
    ):
        got, want = getattr(mb, field), getattr(pmb, field)
        check(got == want, f"motion preprocessing '{field}' matches parkour", f"{got!r}")

    # --- reset/startup event wiring ---
    order = list(cfg.events)
    check("resample_motion_reference" in order, "pairing reset event registered")
    check("reset_terrain_type" not in order, "return-based column sampler removed (keeps the 30/35/35 quota)")
    check("assign_terrain_quota" in order, "startup terrain-quota event registered")
    check(
        cfg.events["assign_terrain_quota"].mode == "startup",
        "terrain quota runs at startup",
        cfg.events["assign_terrain_quota"].mode,
    )
    check(
        order.index("resample_motion_reference") < order.index("reset_base"),
        "reset order: resample_motion_reference -> reset_base",
        f"{order.index('resample_motion_reference')}/{order.index('reset_base')}",
    )
    ev = cfg.events["resample_motion_reference"]
    check(ev.func.__name__ == "resample_motion_by_terrain", "event function", ev.func.__name__)
    check(
        ev.params["column_to_group"] == {"flat": "flat", "stairs_up": "up", "stairs_down": "down"},
        "event column -> group mapping",
    )

    # --- root-height termination must not kill the up-stairs spawn (found in the first real run) ---
    root_h = cfg.terminations["root_height"].params["minimum_height"]
    check(
        root_h <= -1.0,
        "root-height termination allows the lowest stair platform (spawn z = -1.17 at level 0)",
        f"minimum_height={root_h}",
    )
    check(
        park.terminations["root_height"].params["minimum_height"] == 0.5,
        "parkour root-height termination unchanged",
        str(park.terminations["root_height"].params["minimum_height"]),
    )

    # --- curriculum must not promote on tracking alone (audit 4.6) ---
    terms = {name: term.func.__name__ for name, term in cfg.curriculum.items()}
    check(
        terms.get("terrain_levels") == "terrain_levels_by_travel",
        "terrain curriculum is travel-gated",
        str(terms),
    )
    check(
        cfg.curriculum["terrain_levels"].params["min_travel_up"] > 1.8,
        "promotion needs more travel than pacing the 2.5 m platform (half diagonal 1.77 m)",
        str(cfg.curriculum["terrain_levels"].params["min_travel_up"]),
    )

    # play cfg
    play = load_env_cfg("Instinct-stairs-Teleop-SuperMimic-G1-Play-v0")
    check(
        play.scene.terrain.terrain_generator.num_rows == cfg.scene.terrain.terrain_generator.num_rows,
        "play and train share the same difficulty rows (a level index means the same geometry)",
        f"play {play.scene.terrain.terrain_generator.num_rows} vs train {cfg.scene.terrain.terrain_generator.num_rows}",
    )
    check(
        list(play.scene.terrain.terrain_generator.sub_terrains) == ["flat", "stairs_up", "stairs_down"],
        "play terrain is the same three columns",
    )

    # the parkour task must be untouched by this refactor
    check(
        len(park.scene.terrain.terrain_generator.sub_terrains) == 10,
        "parkour task still has its 10 terrains",
        str(len(park.scene.terrain.terrain_generator.sub_terrains)),
    )
    check("resample_motion_reference" not in park.events, "parkour task did not receive the stairs event")
    check("assign_terrain_quota" not in park.events, "parkour task did not receive the quota event")
    check(type(pmb).__name__ == "AmassMotionCfg", "parkour AMP buffer unchanged", type(pmb).__name__)
    check(
        park.curriculum["terrain_levels"].func.__name__ == "tracking_exp_vel",
        "parkour curriculum unchanged",
        park.curriculum["terrain_levels"].func.__name__,
    )


def section_agent():
    print("\n[4] Agent cfg: network identical to the parkour task")
    import dataclasses

    from instinct_mj.tasks.registry import load_instinct_rl_cfg

    stairs = load_instinct_rl_cfg("Instinct-stairs-Teleop-SuperMimic-G1-V0")
    park = load_instinct_rl_cfg("Instinct-Parkour-Target-Amp-SuperMimic-G1-v0")
    allowed = {
        "experiment_name", "run_name", "foothold_min_level", "resume",
        # task-level reward tuning (stairs-only analytic terms)
        "style_reward_coef", "swing_clearance_coef", "step_up_bonus_coef", "climb_bonus_coef",
        "swing_clearance_flat_floor", "stand_still_coef", "stagger_coef", "lateral_drift_coef", "arm_symmetry_coef", "arm_amplitude_coef", "leg_symmetry_coef", "hover_coef", "foot_heading_coef", "foot_lateral_coef", "stride_symmetry_coef",
    }
    diffs = {}
    for f in dataclasses.fields(type(stairs)):
        a = getattr(stairs, f.name)
        b = getattr(park, f.name, None)  # stairs-only fields (e.g. step_up_bonus_coef) are allowed
        if a != b:
            diffs[f.name] = (a, b)
    check(set(diffs) <= allowed, "only task-level defaults differ", str(diffs))
    check(
        stairs.foothold_min_level == 0,
        "foothold guidance enabled on all stair levels",
        str(stairs.foothold_min_level),
    )
    check(type(stairs.policy).__name__ == type(park.policy).__name__ == "MoEPolicyCfg", "policy class unchanged")
    check(
        stairs.policy.actor_hidden_dims == park.policy.actor_hidden_dims,
        "actor MLP unchanged",
        str(stairs.policy.actor_hidden_dims),
    )
    check(
        stairs.policy.num_moe_experts == park.policy.num_moe_experts,
        "MoE experts unchanged",
        str(stairs.policy.num_moe_experts),
    )
    check(
        stairs.policy.encoder_configs.depth_encoder == park.policy.encoder_configs.depth_encoder,
        "depth encoder unchanged",
    )
    check(stairs.algorithm is None and park.algorithm is None, "no PPO algorithm in either task (SuperMimic only)")


def _make_buffer(n_envs: int):
    """A real ``TerrainGroupedAmassMotion`` with only the sampling state filled in (no env needed)."""
    import torch

    from instinct_mj.tasks.stairs.config.g1.g1_stairs_env_cfg import STAIRS_AMP_SELECTION_YAML
    from instinct_mj.tasks.stairs.mdp.motion_group import TerrainGroupedAmassMotion

    data = yaml.safe_load(open(STAIRS_AMP_SELECTION_YAML))
    buf = object.__new__(TerrainGroupedAmassMotion)
    buf.assigned_env_slice = slice(0, n_envs)
    buf.buffer_device = "cpu"
    buf.device = "cpu"
    buf._all_motion_files = list(data["selected_files"])
    buf._motion_weights = torch.tensor(data["motion_weights"], dtype=torch.float)
    buf._assigned_env_motion_selection = torch.zeros(n_envs, dtype=torch.long)
    buf.cfg = types.SimpleNamespace(
        motion_groups_key="motion_groups",
        require_motion_groups=True,
        filtered_motion_selection_filepath=STAIRS_AMP_SELECTION_YAML,
    )
    buf._init_motion_groups()
    return buf


def section_pairing(n_envs: int = 400, n_draws: int = 30):
    print(f"\n[5] Reference/terrain pairing ({n_envs} envs x {n_draws} resets)")
    import torch

    buf = _make_buffer(n_envs)
    check(buf.motion_group_names == ["down", "flat", "up"], "group ids are stable/sorted", str(buf.motion_group_names))

    file_groups = buf._motion_group_ids
    n_per = n_envs // 3
    env_ids = torch.arange(n_envs)
    for group in ("flat", "up", "down"):
        gid = buf.group_index(group)
        buf.set_env_motion_group(env_ids, torch.full((n_envs,), gid))
        bad = 0
        for _ in range(n_draws):
            buf._sample_assigned_env_motion_selection(env_ids)
            bad += int((file_groups[buf._assigned_env_motion_selection] != gid).sum())
        check(
            bad == 0,
            f"{group}-constrained envs never sample outside their group",
            f"{bad} violations / {n_envs*n_draws}",
        )
        # distribution inside the group
        buf._sample_assigned_env_motion_selection(env_ids)
        picks = collections.Counter(buf._assigned_env_motion_selection.tolist())
        check(
            len(picks) == int((file_groups == gid).sum()),
            f"{group}: every file of the group is reachable",
            f"{len(picks)} files",
        )

    # mixed allocation 30/35/35 and the unconstrained fallback
    buf.set_env_motion_group(env_ids[:n_per], torch.full((n_per,), buf.group_index("flat")))
    buf.set_env_motion_group(env_ids[n_per : n_per + n_per], torch.full((n_per,), buf.group_index("up")))
    buf.set_env_motion_group(env_ids[n_per + n_per :], torch.full((n_envs - 2 * n_per,), buf.group_index("down")))
    buf._sample_assigned_env_motion_selection(env_ids)
    picked = collections.Counter(file_groups[buf._assigned_env_motion_selection].tolist())
    check(
        picked[buf.group_index("flat")] == n_per and picked[buf.group_index("down")] == n_envs - 2 * n_per,
        "each env stays in its own group",
        str(dict(picked)),
    )
    buf.clear_env_motion_group()
    buf._sample_assigned_env_motion_selection(env_ids)
    free = collections.Counter(file_groups[buf._assigned_env_motion_selection].tolist())
    total = sum(free.values())
    shares = {buf.motion_group_names[k]: v / total for k, v in free.items()}
    check(
        abs(shares.get("flat", 0) - 0.30) < 0.06,
        "unconstrained sampling reproduces the 30/35/35 mixture",
        f"{shares}",
    )


def section_event(n_envs: int = 300):
    """Exercise ``resample_motion_by_terrain`` against a mock scene (no GPU / env needed)."""
    print(f"\n[6] Pairing reset event (mock scene, {n_envs} envs)")
    import torch

    from instinct_mj.tasks.stairs.config.stairs_env_cfg import COLUMN_TO_MOTION_GROUP, STAIRS_TERRAINS_CFG
    from instinct_mj.tasks.stairs.mdp.events import resample_motion_by_terrain

    # terrain importer stand-in carrying the real stairs generator cfg + column allocation
    gen_cfg = STAIRS_TERRAINS_CFG
    per_col = n_envs // 3
    col_allocation = torch.repeat_interleave(torch.arange(3), torch.tensor([per_col, per_col, n_envs - 2 * per_col]))

    class _Terrain:
        class cfg:
            terrain_generator = gen_cfg

        terrain_types = col_allocation
        terrain_origins = torch.zeros(10, 3, 3)

    class _Manager:
        def __init__(self, buffer):
            self.motion_buffers = {"run_walk": buffer}
            self.reset_calls = []

        def reset(self, env_ids=None):
            self.reset_calls.append(None if env_ids is None else len(env_ids))

    buf = _make_buffer(n_envs)
    manager = _Manager(buf)

    class _Scene(dict):
        terrain = _Terrain()

    scene = _Scene({"motion_reference": manager})
    env = types.SimpleNamespace(scene=scene)
    env_ids = torch.arange(n_envs)
    resample_motion_by_terrain(env, env_ids, column_to_group=dict(COLUMN_TO_MOTION_GROUP))

    per_column_group = [
        buf.group_index(COLUMN_TO_MOTION_GROUP["flat"]),
        buf.group_index(COLUMN_TO_MOTION_GROUP["stairs_up"]),
        buf.group_index(COLUMN_TO_MOTION_GROUP["stairs_down"]),
    ]
    expect = torch.repeat_interleave(
        torch.tensor(per_column_group),
        torch.tensor([per_col, per_col, n_envs - 2 * per_col]),
    )
    check(
        torch.equal(buf.env_motion_group, expect),
        "event maps every env's column to its AMP group",
        str(buf.env_motion_group.unique().tolist()),
    )
    check(manager.reset_calls == [n_envs], "event re-resets the motion reference once", str(manager.reset_calls))

    # sampling with the event-assigned groups: every env gets its own terrain's motion group
    buf._sample_assigned_env_motion_selection(env_ids)
    file_groups = buf._motion_group_ids[buf._assigned_env_motion_selection]
    check(
        torch.equal(file_groups, expect),
        "sampled motions match the terrain of every env",
        str(collections.Counter(file_groups.tolist())),
    )

    # unknown column names fall back by name convention instead of raising
    class _Odd(_Terrain):
        class cfg:
            terrain_generator = types.SimpleNamespace(
                curriculum=True, num_cols=2, sub_terrains={"climb_up": None, "walk_down": None}
            )

    from instinct_mj.tasks.stairs.mdp.events import column_motion_groups

    check(
        column_motion_groups(_Odd.cfg.terrain_generator) == ["up", "down"],
        "unknown column names inferred from the name",
        str(column_motion_groups(_Odd.cfg.terrain_generator)),
    )


def section_amp_buffer(n_envs: int = 300):
    """Build the real AMP buffer (69 npz + FK) from the **task's own cfg** and reset it per group.

    The cfg is pulled out of ``load_env_cfg("Instinct-stairs-...")`` -- not constructed by hand -- so
    this section validates the preprocessing that training will actually use (start-time range,
    interpolation, link-below-ground handling). An earlier version hand-built the cfg and could pass
    while the real task ran with different motion preprocessing.
    """
    print(f"\n[7] AMP buffer, real init from the task cfg ({n_envs} envs)")
    import torch

    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.scripts.supermimic.validate_datas_amp import (
        LINK_OF_INTERESTS,
        FakeArticulationView,
        build_fk_func,
    )
    from instinct_mj.tasks.registry import load_env_cfg
    from instinct_mj.tasks.stairs.mdp.motion_group import (
        TerrainGroupedAmassMotion,
        TerrainGroupedAmassMotionCfg,
    )

    env_cfg = load_env_cfg("Instinct-stairs-Teleop-SuperMimic-G1-V0")
    cfg = next(s for s in env_cfg.scene.sensors if s.name == "motion_reference").motion_buffers["run_walk"]
    check(
        isinstance(cfg, TerrainGroupedAmassMotionCfg),
        "task cfg uses the grouped buffer",
        type(cfg).__name__,
    )
    check(cfg.buffer_device == "output_device", "buffer follows output device (cpu here)", cfg.buffer_device)
    check(cfg.class_type is TerrainGroupedAmassMotion, "cfg builds the grouped buffer", cfg.class_type.__name__)
    buf = TerrainGroupedAmassMotion(
        cfg,
        articulation_view=FakeArticulationView(),
        link_of_interests=LINK_OF_INTERESTS,
        forward_kinematics_func=build_fk_func(torch.device("cpu")),
        device=torch.device("cpu"),
    )
    buf.enable_trajectories()
    check(buf.num_trajectories == 69, "69 motion files loaded", str(buf.num_trajectories))
    check(buf.motion_group_names == ["down", "flat", "up"], "groups read from the yaml", str(buf.motion_group_names))
    counts = torch.bincount(buf.motion_group_ids).tolist()
    check(counts == [44, 1, 24], "per-group file counts (down/flat/up)", str(counts))
    sums = [round(float(buf._motion_weights[buf.motion_group_ids == g].sum()), 6) for g in range(3)]
    check(sums == [0.35, 0.3, 0.35], "per-group weight sums from the yaml", str(sums))
    total_s = float(buf._all_motion_sequences.buffer_length.sum()) / float(buf._all_motion_sequences.framerate[0])
    check(abs(total_s - 661.6) < 2.0, "loaded duration matches flat 379.6 s + stairs 282 s", f"{total_s:.1f} s")

    n = n_envs
    buf.set_env_ids_assignments(slice(0, n))
    env_ids = torch.arange(n)
    for group in ("flat", "up", "down"):
        gid = buf.group_index(group)
        buf.set_env_motion_group(env_ids, torch.full((n,), gid))
        buf.reset(env_ids, torch.zeros(n, dtype=torch.bool))
        sel = buf.assigned_env_motion_selection
        check(
            bool((buf.motion_group_ids[sel] == gid).all()),
            f"reset: all {n} envs sample inside {group}",
            f"{len(set(sel.tolist()))} files",
        )
        check(bool(torch.isfinite(buf.motion_buffer_start_time_s).all()), f"reset: {group} start times finite")
    # start times must cover the whole clip, not only its head (audit 4.3)
    flat_gid = buf.group_index("flat")
    buf.set_env_motion_group(env_ids, torch.full((n,), flat_gid))
    buf.reset(env_ids, torch.zeros(n, dtype=torch.bool))
    starts = buf.motion_buffer_start_time_s
    clip_len_s = float(buf._all_motion_sequences.buffer_length.max()) / 50.0
    check(
        float(starts.max()) > 0.5 * clip_len_s,
        "flat clip start times cover the whole 379 s clip (motion_start_from_middle_range)",
        f"max start {float(starts.max()):.0f}s of {clip_len_s:.0f}s clip",
    )

    buf.clear_env_motion_group()
    buf.reset(env_ids, torch.zeros(n, dtype=torch.bool))
    free = collections.Counter(buf.motion_group_ids[buf.assigned_env_motion_selection].tolist())
    shares = {buf.motion_group_names[k]: round(v / n, 3) for k, v in free.items()}
    check(abs(shares.get("flat", 0) - 0.30) < 0.08, "reset without groups -> 30/35/35 mixture", str(shares))


def section_semantics(n_envs: int = 2048):
    """Mock-level checks of the three behavioural fixes (quota, command ranges, travel curriculum)."""
    print(f"\n[8] Training semantics ({n_envs} envs)")
    import torch

    from instinct_mj.tasks.stairs.config.stairs_env_cfg import STAIRS_TERRAINS_CFG
    from instinct_mj.tasks.stairs.mdp.curriculums import terrain_levels_by_travel
    from instinct_mj.tasks.stairs.mdp.events import (
        assign_terrain_quota,
        proportional_counts,
        refresh_command_ranges,
    )

    # ---- 1. column quota (audit 4.1) ----
    props = [s.proportion for s in STAIRS_TERRAINS_CFG.sub_terrains.values()]
    counts = proportional_counts(n_envs, props)
    check(counts == [614, 717, 717], "30/35/35 split of 2048 envs", str(counts))
    check(sum(counts) == n_envs, "quota sums to num_envs", f"{sum(counts)} == {n_envs}")

    class _Terrain:
        cfg = types.SimpleNamespace(terrain_generator=STAIRS_TERRAINS_CFG)
        terrain_types = torch.zeros(n_envs, dtype=torch.long)
        terrain_levels = torch.randint(0, 3, (n_envs,))
        terrain_origins = torch.zeros(10, 3, 3)

    class _Command:
        def __init__(self):
            self.calls = 0

        def assign_velocity_ranges(self):
            self.calls += 1

    class _CmdMgr:
        def __init__(self, term):
            self.term = term

        def get_term(self, name):
            return self.term

    terrain = _Terrain()
    command = _Command()
    scene = types.SimpleNamespace(env_origins=torch.zeros(n_envs, 3), terrain=terrain)
    env = types.SimpleNamespace(num_envs=n_envs, scene=scene, command_manager=_CmdMgr(command))
    assign_terrain_quota(env)
    got = torch.bincount(terrain.terrain_types, minlength=3).tolist()
    check(got == counts, "startup event writes the 30/35/35 allocation", str(got))
    check(command.calls >= 1, "quota event refreshes the per-terrain command ranges", f"{command.calls} call(s)")
    check(
        bool((terrain.terrain_types.diff() >= 0).all()),
        "allocation is contiguous per column (column == group)",
    )

    # ---- 2. velocity ranges follow the terrain column (audit 4.5) ----
    from instinct_mj.tasks.parkour.mdp.commands.pose_velocity_command import PoseVelocityCommand

    n = 6
    stub = types.SimpleNamespace()
    stub.cfg = types.SimpleNamespace(
        velocity_ranges={
            "flat": {"lin_vel_x": (0.15, 1.0), "lin_vel_y": (0, 0), "ang_vel_z": (-1, 1)},
            "stairs_up": {"lin_vel_x": (0.20, 0.55), "lin_vel_y": (0, 0), "ang_vel_z": (-1, 1)},
            "stairs_down": {"lin_vel_x": (0.20, 0.55), "lin_vel_y": (0, 0), "ang_vel_z": (-1, 1)},
        },
        random_velocity_terrain=None,
    )
    stub.terrain = types.SimpleNamespace(
        cfg=types.SimpleNamespace(terrain_generator=STAIRS_TERRAINS_CFG),
        terrain_types=torch.tensor([0, 0, 1, 1, 2, 2]),
    )
    for name in (
        "lin_vel_x_range",
        "lin_vel_y_range",
        "ang_vel_z_range",
        "random_lin_vel_x_range",
        "random_lin_vel_y_range",
        "random_ang_vel_z_range",
    ):
        setattr(stub, name, torch.zeros(n, 2))
    stub.random_velocity_indices = torch.zeros(n, dtype=torch.bool)
    PoseVelocityCommand.assign_velocity_ranges(stub)
    hi = stub.lin_vel_x_range[:, 1].tolist()
    wanted_hi = [1.0, 1.0, 0.55, 0.55, 0.55, 0.55]
    check(
        all(abs(a - b) < 1e-6 for a, b in zip(hi, wanted_hi, strict=True)),
        "command ranges are mapped per column (flat 1.0 / stairs 0.55)",
        str([round(v, 3) for v in hi]),
    )

    class _CmdMgr2:
        def get_term(self, name):
            return types.SimpleNamespace(
                assign_velocity_ranges=lambda: setattr(terrain, "refreshed", True)
            )

    refresh_command_ranges(types.SimpleNamespace(command_manager=_CmdMgr2()))
    check(getattr(terrain, "refreshed", False), "refresh_command_ranges reaches the command term")

    # ---- 3. travel-gated curriculum (audit 4.6) ----
    class _TerrainC:
        def __init__(self, count):
            self.terrain_levels = torch.full((count,), 5, dtype=torch.float)

        def update_env_origins(self, env_ids, move_up, move_down):
            self.terrain_levels[env_ids] += move_up.float() - move_down.float()

    def run_case(travel_m, tracking, standing=False):
        terr = _TerrainC(1)
        cmd = types.SimpleNamespace(
            metrics={
                "tracking_exp_vel_xy": torch.tensor([tracking]),
                "tracking_exp_vel_yaw": torch.tensor([1.0]),
            },
            is_standing_env=torch.tensor([standing]),
        )
        robot = types.SimpleNamespace(
            data=types.SimpleNamespace(root_link_pos_w=torch.tensor([[travel_m, 0.0, 0.8]]))
        )

        class _Scene:
            terrain = terr
            env_origins = torch.zeros(1, 3)

            def __getitem__(self, key):
                return robot

        env_ = types.SimpleNamespace(
            scene=_Scene(),
            command_manager=types.SimpleNamespace(get_term=lambda name: cmd),
        )
        terrain_levels_by_travel(env_, torch.tensor([0]))
        return terr.terrain_levels[0].item()

    base = 5.0
    stalled = run_case(0.2, 0.85)
    check(
        stalled != base + 1,
        "standing in front of the step does NOT promote (audit counter-example)",
        f"0.2 m travel, 0.85 tracking -> level {stalled:.0f}",
    )
    check(stalled == base - 1, "a stalled attempt costs a level", f"{base:.0f} -> {stalled:.0f}")
    check(run_case(3.0, 0.90) == base + 1, "crossing the flight promotes", "3.0 m travel, 0.90 tracking")
    check(run_case(0.2, 0.10) == base - 1, "no travel + poor tracking demotes", "0.2 m travel, 0.10 tracking")
    check(
        run_case(0.2, 0.85, standing=True) == base,
        "standing-command episode leaves the level untouched",
        "is_standing=True",
    )
    check(run_case(3.0, 0.90, standing=True) == base, "standing-command episode cannot promote either")


def section_terrain_map():
    print("\n[9] Terrain map (build the real 10x3 map)")
    import mujoco
    import numpy as np

    from instinct_mj.tasks.registry import load_env_cfg
    from instinct_mj.tasks.stairs.config.stairs_env_cfg import STAIRS_TERRAINS_CFG
    from instinct_mj.terrains.terrain_generator import FiledTerrainGenerator

    gen = FiledTerrainGenerator(STAIRS_TERRAINS_CFG, device="cpu")
    gen.compile(mujoco.MjSpec())
    cols = list(STAIRS_TERRAINS_CFG.sub_terrains)
    rows = STAIRS_TERRAINS_CFG.num_rows
    check(
        gen.terrain_origins.shape == (rows, 3, 3),
        "terrain_origins shape (rows, 3 columns, 3)",
        str(gen.terrain_origins.shape),
    )
    patches = gen.flat_patches["target"]
    check(np.isfinite(patches).all(), "all target flat patches found on all cells", f"{patches.shape}")

    def mesh(r, c):  # generator fills cells column-major
        return gen._terrain_meshes[c * rows + r]

    for level in (0, rows - 1):
        o_up, o_dn = gen.terrain_origins[level, 1], gen.terrain_origins[level, 2]
        # the target lies 3.7 m outward on the outer border; compare heights to the spawn
        dz_up = float(np.nanmedian(patches[level, 1, :, 2])) - o_up[2]
        dz_dn = float(np.nanmedian(patches[level, 2, :, 2])) - o_dn[2]
        check(dz_up > 0.5, f"level {level}: walking to the target climbs (up-stairs)", f"{dz_up:+.2f} m")
        check(dz_dn < -0.5, f"level {level}: walking to the target descends (down-stairs)", f"{dz_dn:+.2f} m")
        v = mesh(level, 0).vertices
        lz = v[:, 2] - gen.terrain_origins[level, 0, 2]
        check(
            float(lz.max() - lz.min()) < 1e-6,
            f"level {level}: flat column is exactly planar",
            f"{lz.max()-lz.min():.2e} m",
        )
        v = mesh(level, 1).vertices
        lx = v[:, 0] - gen.terrain_origins[level, 1, 0]
        lz = v[:, 2] - gen.terrain_origins[level, 1, 2]
        landing = (lx > 3.4) & (lx < 4.0)
        check(float(lz[landing].max() - lz[landing].min()) < 1e-6, f"level {level}: up target landing is flat")
    # the termination threshold must sit below the root height of a robot standing on the LOWEST
    # platform of the map (root ~0.79 m above the local floor), otherwise whole columns are stillborn
    cfg = load_env_cfg("Instinct-stairs-Teleop-SuperMimic-G1-V0")
    min_origin_z = float(np.nanmin(np.asarray(gen.terrain_origins)[..., 2]))
    min_height = float(cfg.terminations["root_height"].params["minimum_height"])
    check(
        min_height <= min_origin_z + 0.79 - 0.2,
        "root-height termination is below the lowest legit root height",
        f"minimum_height {min_height:.2f} vs lowest spawn root {min_origin_z + 0.79:.2f}",
    )
    print("      note: riser = 0.13 m at level 0, 0.20 m at the top; tread 0.20 m both (see docs)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--terrain", action="store_true", help="also build the real terrain map (slower, needs mujoco)")
    ap.add_argument("--amp", action="store_true", help="also load all 69 AMP npz through the real buffer (~1 min)")
    args = ap.parse_args()
    print(f"repo: {REPO_ROOT}")
    section_table()
    section_terrain()
    section_env()
    section_agent()
    section_pairing()
    section_event()
    section_semantics()
    if args.amp:
        section_amp_buffer()
    if args.terrain:
        section_terrain_map()
    print(f"\n{len(OK)} passed, {len(FAIL)} failed")
    if FAIL:
        print("FAILED: " + "; ".join(FAIL))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
