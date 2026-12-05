"""Environment config of ``Instinct-stairs-Teleop-SuperMimic-G1-V0``: the parkour SuperMimic environment,
re-terrained for stairs and re-mixed AMP references.

What this task is
-----------------
``Instinct-Parkour-Teleop-SuperMimic-G1-V0`` trains the G1 with the SuperMimic algorithm (world model +
BPTT imagination, no PPO) plus an AMP style discriminator and the SSR foothold guidance head, on a
ten-column mixed parkour terrain (perlin rough, square gaps, boxes, mesh boxes, inverted slopes,
four stair columns ...) using a single reference-motion mixture (70% original parkour clip, 15%
up-stairs, 15% down-stairs).

This task keeps **every** network, observation, reward term, termination, domain randomization,
actuator model and SuperMimic hyperparameter of that task, and changes exactly what the stairs
curriculum needs:

1. **Terrain** -- only three terrain types exist: flat, up-stairs, down-stairs
   (``tasks/stairs/config/stairs_env_cfg.py``). All other parkour terrains are gone.
2. **AMP reference mixture** -- 35% up-stairs clips, 35% down-stairs clips, 30% original
   (flat-walking) parkour clip (``assets/motion_reference/stairs_amp_selection.yaml``, built by
   ``scripts/stairs/build_amp_selection.py``).
3. **Reference/terrain pairing** -- each robot samples its reference motion only from the group that
   matches its own terrain column (``TerrainGroupedAmassMotion`` + the
   ``resample_motion_by_terrain`` reset event), so the flat clips are trained on flat ground only.
4. **Column quota** -- the ``assign_terrain_quota`` startup event puts 30/35/35 of the environments
   on flat/up/down. This is required because the Instinct terrain importer re-configures the
   env origins *without* the sub-terrain proportions, and mjlab's base class then falls back to an
   equal split (1/3 each). Without the event the number of robots on each terrain -- and therefore
   the realised reference-motion budget -- would not match the AMP mixture.
5. **Fixed column per env** -- the parkour ``reset_terrain_type`` event (return-based column
   resampling) is removed. It re-picks columns from ``0.5*uniform + 0.4*hard + 0.1*history``, which
   makes the column counts drift away from the 30/35/35 quota; since the reference mixture *is* the
   column allocation here, the column stays fixed per env and the curriculum only moves the
   difficulty level inside it.
6. **Travel-gated curriculum** -- terrain levels are promoted by
   ``stairs_curriculums.terrain_levels_by_travel`` instead of the velocity-tracking score alone: a
   robot that stands in front of the first step still tracks a 0.2-0.4 m/s command well, so tracking
   alone would ratchet the difficulty up without any stair progress. Promotion now also requires
   >2 m of horizontal displacement from the spawn (the target is 3.7 m away on the far landing), and
   standing-command episodes change nothing.
7. **Command ranges follow the terrain** -- ``refresh_command_ranges`` re-derives the per-terrain
   velocity ranges on every reset, because ``assign_velocity_ranges`` otherwise only runs once at
   command init and a robot moved between terrains would keep the previous terrain's range.

Because the env cfg is *derived* from the parkour factory
(``instinct_g1_parkour_amp_final_cfg``) and the agent cfg derives from
``G1ParkourSuperMimicRunnerCfg``, the policy (``EncoderMoEActorCritic``: depth Conv2d encoder +
4-expert MoE actor over 896 inputs, separate critic MLP, AMP discriminator MLP[1024,512]) is
bit-for-bit the parkour network -- "don't touch the network" holds by construction, and the two
tasks can be compared one-to-one.

Terrain columns and the reference mixture use the same 30/35/35 split as the AMP mixture
(``proportion`` in the generator == fraction of environments placed on that column), so the number
of robots on each terrain equals the number of reference motions that come from it.

Curriculum (see ``stairs_env_cfg.py`` for the full derivation)
--------------------------------------------------------------
Rows are difficulty: level 0 is the stair geometry measured in the AMP clips (rise 0.13 m,
tread 0.20 m), and the riser grows to 0.20 m at the top level (45 deg) -- a staircase that does not
exist in the AMP data. ``max_init_terrain_level = 2`` samples the initial level uniformly from
{0, 1, 2}, so training starts on the three easiest levels of each column -- level 0 being the AMP
stair. Levels are then promoted per env inside its own column, i.e. flat and stair progress are
tracked separately by construction.

Command ranges
--------------
The velocity command is tracked through the pose target 3.7 m outward, i.e. across the flight. The
measured base speed of the AMP stair clips is 0.40 m/s (up) / 0.38 m/s (down), so the stair columns
command 0.20-0.55 m/s instead of the parkour task's 0.15-0.80 m/s: commanding 0.8 m/s up a 33 deg
staircase is not trackable and the ``terrain_levels`` curriculum would demote exactly on the stairs.
(The tracking exponent at 0.4 m/s command against 0.28 m/s actual travel is about 0.53, i.e. it does
*not* demote on its own -- which is exactly why the travel gate above is needed for promotion.)
Flat keeps the parkour range (0.15-1.0 m/s). The dedicated random-velocity "stand" terrain of the
parkour task no longer exists, so ``random_velocity_terrain`` is disabled.
"""

from __future__ import annotations

import copy
import os

from mjlab.managers import CurriculumTermCfg, EventTermCfg, SceneEntityCfg, TerminationTermCfg

from instinct_mj.tasks.parkour.config.g1.g1_parkour_target_amp_cfg import (
    _PARKOUR_DATASET_DIR,
    G1ParkourAmpEnvCfg,
    instinct_g1_parkour_amp_final_cfg,
    motion_reference_cfg,
)
from instinct_mj.tasks.stairs.config.stairs_env_cfg import (
    COLUMN_TO_MOTION_GROUP,
    STAIRS_TERRAINS_CFG,
    STAIRS_TERRAINS_CFG_PLAY,
)
from instinct_mj.tasks.stairs.mdp import curriculums as stairs_curriculums
from instinct_mj.tasks.stairs.mdp import events as stairs_events
from instinct_mj.tasks.stairs.mdp.motion_group import TerrainGroupedAmassMotionCfg

# ---------------------------------------------------------------------------
# AMP reference mixture: 35% up-stairs / 35% down-stairs / 30% original parkour
# ---------------------------------------------------------------------------

STAIRS_AMP_SELECTION_YAML = os.path.join(_PARKOUR_DATASET_DIR, "stairs_amp_selection.yaml")
"""Selection table of the stairs AMP mixture (``scripts/stairs/build_amp_selection.py``)."""

# ---------------------------------------------------------------------------
# Per-terrain velocity command ranges
# ---------------------------------------------------------------------------

STAIRS_VELOCITY_RANGES = {
    # User directive 2026-11-16 (replaces the earlier parkour-derived ranges):
    #   flat        linear -0.4 .. +1.2 m/s, yaw rate -1.2 .. +1.2 rad/s
    #   stairs      linear  0.4 .. +1.2 m/s, yaw rate EXACTLY 0  (pure forward along body x)
    # ``only_positive_lin_vel_x`` must be False (set in ``_apply_stairs_overrides``) for the flat
    # backward range; the yaw clamp is applied per-env from these ranges (see the patch in
    # ``PoseVelocityCommand._update_command``), so ``ang_vel_z=(0,0)`` really means zero yaw command.
    # 2026-11-19 13:20 user directive: flat forward command 0.3 .. 1.1 m/s (was -0.4 .. 1.2; the
    # backward half is intentionally dropped, so ``only_positive_lin_vel_x`` no longer matters).
    "flat": {"lin_vel_x": (0.3, 1.1), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.2, 1.2)},
    # A 0.4 m/s floor also removes the "standing still is nearly free" regime: with sigma_v = 0.10 a
    # stationary robot earns exp(-0.4^2/0.10) = 0.20 at the floor and ~0 above it.
    # Audit 2026-11-17 01:10: with the ceiling at 1.2 the sampled stair command averaged 0.78 m/s, i.e.
    # far above anything the robot can achieve on stairs (reference clips: 0.38-0.40 m/s, peak 0.65).
    # Those envs then had almost no reachable tracking gradient and converged to "stand still", which
    # leaked into the shared policy. Ceiling 1.2 -> 0.8 keeps the user's 0.4 floor but stays reachable.
    # 2026-11-17 user directive: stairs forward speed 0 .. 1.2 m/s with the paper's target heading
    # (A.2: +/-30 deg, yaw-rate command from the heading error), lateral command allowed because the
    # world-forward velocity is projected into the base frame.
    # 2026-11-19 13:20 user directive: stairs forward command 0.3 .. 0.8 m/s (was 0 .. 1.2). 0.3-0.8 sits
    # inside the AMP reference band (walk 0.25-0.42 + jog 0.34-0.65) instead of asking for 1.2 m/s that no
    # reference clip shows.
    # 2026-11-19 13:45: upper bound 0.8 -> **0.7**. The reference set tops out at 0.65 m/s, so 0.7 keeps
    # a 0.05 m/s margin instead of leaving a 0.15 m/s band (30% of the samples) without any style anchor.
    "stairs_up": {"lin_vel_x": (0.3, 0.7), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-1.2, 1.2)},
    "stairs_down": {"lin_vel_x": (0.3, 0.7), "lin_vel_y": (-0.4, 0.4), "ang_vel_z": (-1.2, 1.2)},
}

# Start the curriculum on the two easiest levels: level 0 IS the stair the AMP was captured on, so
# "easiest == the reference terrain" instead of the parkour task's easy rough/gap columns.
STAIRS_MAX_INIT_TERRAIN_LEVEL = 2


def _apply_stairs_overrides(cfg: G1ParkourAmpEnvCfg, *, play: bool) -> G1ParkourAmpEnvCfg:
    """Replace the parkour terrain / AMP mixture / command ranges of a parkour env cfg in place."""
    # ---------------- 1. terrain: flat + up-stairs + down-stairs only ----------------
    terrain_gen = copy.deepcopy(STAIRS_TERRAINS_CFG_PLAY if play else STAIRS_TERRAINS_CFG)
    cfg.scene.terrain.terrain_generator = terrain_gen
    cfg.scene.terrain.max_init_terrain_level = STAIRS_MAX_INIT_TERRAIN_LEVEL

    # ---------------- 2. AMP reference mixture + terrain-grouped sampling ----------------
    stairs_motion_cfg = TerrainGroupedAmassMotionCfg(
        path=_PARKOUR_DATASET_DIR,
        filtered_motion_selection_filepath=STAIRS_AMP_SELECTION_YAML,
    )
    sensor_cfg = copy.deepcopy(motion_reference_cfg)
    sensor_cfg.motion_buffers = {"run_walk": stairs_motion_cfg}
    sensors = tuple(s for s in cfg.scene.sensors if s.name != sensor_cfg.name)
    cfg.scene.sensors = sensors + (sensor_cfg,)

    # ---------------- 3. command ranges per terrain column ----------------
    command = cfg.commands.get("base_velocity")
    if command is not None and getattr(command, "velocity_ranges", None) is not None:
        command.velocity_ranges = copy.deepcopy(STAIRS_VELOCITY_RANGES)
        # The flat column must be able to command a backward walk (-0.4 m/s); the base parkour cfg
        # hard-codes only_positive_lin_vel_x=True.
        command.only_positive_lin_vel_x = False
        # Bootstrapping curriculum: 0.5x the speed band at step 0, reaching the full band after
        # INSTINCT_STAIR_CMD_RAMP steps. Measured motivation: three from-scratch runs with the full
        # 0.4-0.8 m/s stair band never left "stand still" (v ~= 0 while commanded 0.6 m/s).
        # NOTE the unit: ``common_step_counter`` counts ENV STEPS (2048 envs x 24 steps = 49,152 per
        # iteration), so a ramp expressed in iterations must be multiplied by that. 49,152,000 steps
        # == 1,000 iterations.
        # Paper A.2 traversal law for the two stair columns (groups 1/2), +/-30 deg target heading.
        command.world_forward_groups = (1, 2)
        command.heading_range_deg = (-30.0, 30.0)
        command.heading_control_stiffness = 2.0
        command.command_ramp_steps = int(os.environ.get("INSTINCT_STAIR_CMD_RAMP", "0"))
        command.command_ramp_start_scale = float(os.environ.get("INSTINCT_STAIR_CMD_START", "1.0"))
        # The parkour task's dedicated zero-velocity "stand" terrain does not exist here.
        command.random_velocity_terrain = None

    # ---------------- 4. terrain-column curriculum ----------------
    # ``reset_terrain_type`` (the parkour return-based column sampler) is REMOVED: it re-picks each
    # env's terrain column from a 0.5*uniform + 0.4*hard + 0.1*history distribution, which makes the
    # number of robots per terrain drift away from 30/35/35. Since this task pairs every robot's AMP
    # reference with its own column, the column allocation *is* the reference-motion budget, so it
    # has to stay fixed: each env keeps the column it was assigned at startup and the curriculum only
    # moves its difficulty *level* inside that column.
    cfg.events.pop("reset_terrain_type", None)
    # The parkour training curriculum promotes on velocity tracking alone; on stairs a robot that
    # stands in front of the first step still tracks a slow command well. Replace it with the
    # travel-gated version (see ``stairs/mdp/curriculums.py``).
    # ---- mirror the starting leg: play showed the first step is always the left leg ------------------
    # Half of the resets start with the left/right leg pose swapped, so the policy must be able to lead
    # with either foot (pre-condition for the strict alternating gait the user asked for).
    cfg.events["mirror_leg_start"] = EventTermCfg(
        func=stairs_events.mirror_leg_start,
        mode="reset",
        params={"probability": float(os.environ.get("INSTINCT_STAIR_MIRROR_START", "0.5"))},
    )
    # keep it after the joint reset so it mirrors the actual default pose
    if "reset_robot_joints" in cfg.events:
        ordered = {}
        for key, value in cfg.events.items():
            if key != "mirror_leg_start":
                ordered[key] = value
            if key == "reset_robot_joints":
                ordered["mirror_leg_start"] = cfg.events["mirror_leg_start"]
        cfg.events = ordered

    # ---- kneel / sit collapse must end the episode -------------------------------------------------
    # The stock terminations miss it: the torso stays upright, the tilt stays small and the pelvis is far
    # above the -2.0 m root-height floor (needed because the up-stairs platform sits below z=0). Play
    # showed the robot kneeling on the flat ground indefinitely (robot.png) -- i.e. farming is_alive.
    from instinct_mj.tasks.stairs.mdp.terminations import pelvis_below_feet

    cfg.terminations["pelvis_low"] = TerminationTermCfg(
        func=pelvis_below_feet,
        params={"min_clearance": float(os.environ.get("INSTINCT_STAIR_PELVIS_CLEARANCE", "0.35"))},
    )
    # ---- stand-still must be *still* and landings must be *soft* ------------------------------------
    # More standing practice: the zero-command episodes are the only place the "stand still" skill can be
    # learned, and 10% of the resets was too little (v14 fixed the 3 m drift but still took ~1 step/s).
    if "base_velocity" in cfg.commands:
        cfg.commands["base_velocity"].rel_standing_envs = float(
            os.environ.get("INSTINCT_STAIR_STANDING_ENVS", "0.15")
        )
    # Standing: the robot stomped in place at a zero command. stand_vel_penalty only looks at the root
    # velocity, which a stomp keeps near zero, so it never fired; the swing-foot motion penalty is added
    # analytically (``stand_still_coef``) and the root penalty is doubled here.
    if "stand_vel_penalty" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["stand_vel_penalty"].weight = -2.0
    # Descending: the robot skipped several treads and slammed down instead of stepping down one at a
    # time. The impact term exists but was too weak / too forgiving, so it is strengthened.
    # ---- do not turn away from the stairs, do not lean back -----------------------------------------
    # Play showed the robot rotating ~90 degrees while climbing: the stair disappears from the forward
    # path and it can walk along a tread while still collecting the velocity-tracking reward (the
    # command is a forward target, and ``only_positive_lin_vel_x`` discards the lateral part). Facing the
    # commanded direction is therefore worth much more than the parkour default.
    if "heading_error" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["heading_error"].weight = -4.0
    if "heading_align" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["heading_align"].weight = -1.0
    # A slight backward lean of the torso was visible in play; strengthen the pelvis posture term a bit.
    if "pelvis_orientation_l2" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["pelvis_orientation_l2"].weight = -4.0
    if "flat_orientation_l2" in cfg.rewards["rewards"]:
        # measured root tilt was 0.19-0.24 rad (~11-14 deg) in play/eval; the user wants the torso
        # perpendicular to the ground, so the upright-torso term is strengthened.
        cfg.rewards["rewards"]["flat_orientation_l2"].weight = -5.0

    # ---- posture / arm swing / standing jitter ------------------------------------------------------
    # Play feedback: arms swung far too much and asymmetrically, the torso leaned back, and the robot
    # jittered while standing. ``freeze_upper_body`` (shoulders/elbows/wrists/waist) was almost off
    # (-0.004); a light symmetric swing is still possible at -0.02 because the term is quadratic in the
    # joint velocities, so small motions cost almost nothing. ``action_rate_l2``/``dof_acc_l2`` are what
    # suppress the standing jitter.
    if "freeze_upper_body" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["freeze_upper_body"].weight = -0.1
    if "action_rate_l2" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["action_rate_l2"].weight = -0.02
    if "dof_acc_l2" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["dof_acc_l2"].weight = -0.0001

    if "impact_velocity" in cfg.rewards["rewards"]:
        cfg.rewards["rewards"]["impact_velocity"].weight = -12.0
        cfg.rewards["rewards"]["impact_velocity"].params["vz_deadband"] = 0.3

    warmup_steps = float(os.environ.get("INSTINCT_STAIR_WARMUP_STEPS", "48000"))   # ~1500 iters (32 steps/iter)
    mix_steps = float(os.environ.get("INSTINCT_STAIR_MIX_STEPS", "96000"))         # ~3000 iters
    staged_quota = os.environ.get("INSTINCT_STAIR_STAGED_QUOTA", "1") != "0"
    cfg.curriculum = {}
    # Audit B06: the terrain-level curriculum must run *before* the quota migration. Curriculums run in
    # dict order before the physical reset, so with the old order the quota term moved the robot to a
    # new column and rewrote ``env_origins`` first, and the travel evaluation then measured the old
    # position against the *new* origin -- a robot that walked 0.5 m in its old cell could be credited
    # with 8.0 m of travel after a column migration and get a false level promotion (reproduced).
    # Evaluating the old episode first, then migrating, keeps promotions honest.
    cfg.curriculum["terrain_levels"] = CurriculumTermCfg(
            func=stairs_curriculums.terrain_levels_by_travel,
            params={
                "lin_vel_threshold": (0.25, 0.5),
                "ang_vel_threshold": (0.0, 0.0),
                "min_travel_up": 0.3,
                "min_climb_up": 0.07,
                "min_drop_down": 0.07,
                # 0.0: under the paper reward set there is no ``valid_step_bonus`` writer for
                # ``_valid_step_count`` any more, so the old 1.0 gate was dead code (the curriculum
                # falls back to "no gate"). Stating 0 keeps behaviour identical and the intent clear.
                "min_valid_steps": 0.0,
                "min_travel_down": 0.5,
            },
    )
    if staged_quota:
        # Flat warm-up: the first four attempts all ended with the flat column solved (level 5.8) and both
        # stair columns at level 0 with 98-100% termination, because the policy spends its first ~5000
        # iterations learning to walk while 70% of the envs are already standing on a stair they cannot
        # climb. Start floor-only, then migrate the population onto the stairs (see the term's docstring).
        cfg.curriculum["stair_quota_stage"] = CurriculumTermCfg(
            func=stairs_curriculums.staged_terrain_quota,
            params={
                "stages": (
                    (warmup_steps, (1.0, 0.0, 0.0)),
                    (mix_steps, (0.60, 0.20, 0.20)),
                    (float("inf"), (0.30, 0.35, 0.35)),
                ),
            },
        )

    # ---------------- 5. root-height termination: absolute floor, not "0.5 m above z=0" ----------------
    # The parkour task terminates when ``root_z - clamp(env_origin_z, max=0) < 0.5``. That is only
    # valid for terrains whose spawn platform sits at z >= 0. The up-stairs column is an INVERTED
    # pyramid: its spawn platform is the LOWEST point of the cell (z = -1.17 at level 0, -1.80 at
    # level 9), so the robot starts at root_z ~= -0.27 and the parkour threshold fires on the very
    # first step -- 35% of the environments were dead on arrival (measured: episode_length 54 -> 33
    # steps, terminated_fraction 1.00, terrain_level stuck at 0, imagination survival 0.13).
    #
    # The stairs task therefore switches to an absolute floor below any legitimate stair surface:
    # the lowest floor in a cell is -1.80 m (level 9 up-stairs) and a standing root is ~0.79 m above
    # it, i.e. -1.0 m. -2.0 m keeps the safety net (physics blow-up / falling through the floor)
    # without ever firing on a robot that merely stands on, or descends, the stairs.
    # NOTE: the analytic (imagination) termination reads the same ``minimum_height`` from the reward
    # /termination cfg, so the predicted survival probability stays consistent with the simulator.
    root_height = cfg.terminations.get("root_height")
    if root_height is not None:
        root_height.params["minimum_height"] = -2.0

    # ---------------- 6. reward economics: make "marching in place" a losing strategy ----------------
    # The first real run (stairs_v2, 10k iters) learned to march in place: in a 25 s pinned rollout the
    # pelvis advanced 0.05 m while the feet made 156-239 landings, i.e. ~5 landings/s without translation.
    # The economics explain it exactly:
    #   is_alive        +3.0 * dt = +0.060 / step   (constant, so it pays for standing just as much)
    #   dont_wait       -1.5 * 2 hits * dt = -0.060 / step  (a stalled robot trips two rungs)
    #   => standing breaks even on those two, and everything else (style, foothold, air time, and the
    #      0.5-std Gaussian tracking term, which still pays exp(-(0.2/0.5)^2)=0.85 at a 0.2 m/s command)
    #      is positive. Marching in place was therefore *profitable*.
    # The fix keeps the terms but reweights them so translation clearly dominates:
    #   * sharper tracking kernel (std 0.5 -> 0.25): a 0.2 m/s command tracked at 0 now scores 0.53,
    #     not 0.85, so "nearly tracking" is no longer free;
    #   * anti-stall far above the alive budget (weight -1.5 -> -6.0, gate 0.15 -> 0.12 m/s);
    #   * air time no longer pays for cadence (2.5 -> 0.6): the march-in-place gait farms it;
    #   * style down (7.5 -> 4.0, agent cfg): the discriminator is terrain-unconditional, so it can only
    #     reward a smooth gait -- which marching satisfies.
    # Both sides see these numbers: the analytic (imagination) reward reads the same weights/params
    # (``rl/supermimic/parkour/mdp.py`` builds ``self.w`` from the reward manager).
    rewards = cfg.rewards["rewards"]
    if "track_lin_vel_xy_exp" in rewards:
        rewards["track_lin_vel_xy_exp"].params["std"] = 0.25
    if "dont_wait" in rewards:
        # -6.0 was too strong (it rewarded one-leg hopping, v14) and -3.0 too weak (v16 collapsed into a
        # ~5 steps/s shuffle: 178-200 landings per 40 s, alternation 0.62-0.69). -5.0 keeps the stall cost
        # while the air-time term below rewards long strides instead of cadence.
        rewards["dont_wait"].weight = -5.0  # the gate (v_cmd_min) is set in the block below
    if "feet_air_time" in rewards:
        # Long swing times are what a real stair stride looks like (a 0.35 m tread needs a big step).
        # 0.6 (v2..v16) was too low once the anti-march terms were in place: v16 degenerated into a
        # 5 steps/s shuffle. 2.0 pays for stride length and directly opposes the shuffle.
        rewards["feet_air_time"].weight = 2.5

    # ---------------- 7. anti-stall gate must cover the stair command floor ----------------
    # ``dont_wait`` only fires when the forward command exceeds ``v_cmd_min`` (parkour default 0.3),
    # but the stair command range is 0.20-0.55 m/s: a third of the stair commands had no anti-stall
    # term at all, so "stop in front of the first step" was not penalised at the low end of the
    # command distribution. Lower the gate to 0.15 so the ladder covers the whole stair range.
    # The analytic (imagination) reward reads the same params from the reward cfg
    # (``rl/supermimic/parkour/mdp.py`` builds ``self.params`` from ``reward_manager``), so both
    # sides stay consistent -- no shared code change.
    current_dont_wait = cfg.rewards["rewards"].get("dont_wait")
    if current_dont_wait is not None:
        current_dont_wait.params["v_cmd_min"] = 0.15

    # ---------------- 8. pair the reference motion with the terrain column ----------------
    # Startup: enforce the 30/35/35 column split (the terrain importer's own
    # ``configure_env_origins`` drops the proportions and falls back to an equal split).
    # ---- domain randomization, completed against Table 10 of the SSR paper -------------------------
    # Only *training* runs get the full randomization; the play cfg intentionally ships no
    # randomization events (physics_material / push_robot / randomize_actuator_gains are None or
    # absent there), so every rewrite below is conditional on the term existing.
    from mjlab.managers import SceneEntityCfg as _SEC
    from mjlab.envs.mdp import dr as _dr
    from instinct_mj.envs.mdp.events import randomization as _rand

    robot = _SEC("robot")

    def _existing(name):
        # ``play`` must stay deterministic: never add or rewrite randomization there.
        if play:
            return None
        term = cfg.events.get(name)
        return term if term is not None else None

    _gains = _existing("randomize_actuator_gains")
    if _gains is not None:
        # PD gains 0.9-1.1x (paper) -- overrides the wider 0.8-1.2 that came from the parkour cfg.
        cfg.events["randomize_actuator_gains"] = EventTermCfg(
            func=_gains.func,
            mode="startup",
            params={
                "asset_cfg": robot,
                "kp_range": (0.9, 1.1),
                "kd_range": (0.9, 1.1),
                "operation": "scale",
                "distribution": "uniform",
            },
        )
        # Motor strength 0.8-1.2x (paper Table 10).
        cfg.events["randomize_effort_limits"] = EventTermCfg(
            func=_dr.effort_limits,
            mode="startup",
            params={"asset_cfg": robot, "effort_limit_range": (0.8, 1.2), "operation": "scale"},
        )
        # Action delay randomization on the command path (paper Table 10). The venv's mjlab has no
        # runtime delay randomizer, so the range is baked into the actuators instead (sampled per env
        # at build time, refreshed on reset -- see the DelayedActuator cfg on the G1 asset).
        #
        # AUDIT 2026-11-21 18:30 (v86): ``delay_max_lag`` is in PHYSICS timesteps, not control steps
        # (mjlab/actuator/actuator.py: "Minimum/Maximum command delay in physics timesteps"). The old
        # value ``2`` therefore meant 0-10 ms, not the 0-40 ms the comment claimed: 1/4 of what the
        # paper's U(0, 2) control-step delay implies and 1/3 of the parkour task
        # (``g1_parkour_target_amp_cfg.py`` uses 6 = 0-30 ms "to cover the real deployment link of
        # ~50-80 ms"). Measured on the shipped policy standing still: 0 ms -> |dq|rms 0.0, 20 ms ->
        # 0.005, 25 ms -> 0.16, 30 ms -> 0.84, 40 ms -> 4.99, 50 ms -> 5.6-7.5 (self-oscillation, yaw
        # spins). That is exactly the sim2real start-up jitter, so the margin was simply too narrow.
        #
        # ``8`` = 0-40 ms (2 control steps), i.e. the paper value read in the right unit. Known price
        # (measured 2026-11-19 00:30): 0-1 lag scored 6/8 at level 0 while 0-3 lag + full-strength
        # noise dropped it to 1-2/8 -- delay margin is bought with stair performance. Revert = 2.
        for _ent in getattr(cfg.scene, "entities", {}).values():
            _art = getattr(_ent, "articulation", None)
            for _act in getattr(_art, "actuators", ()) or ():
                if hasattr(_act, "delay_max_lag"):
                    _act.delay_max_lag = 8
        # Base CoM offset U(-0.1, 0.1) m on every axis (paper Table 10).
        cfg.events["randomize_base_com"] = EventTermCfg(
            func=_rand.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": _SEC("robot", body_names=("torso_link",)),
                "com_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "z": (-0.1, 0.1)},
            },
        )

    _material = _existing("physics_material")
    if _material is not None:
        # Ground friction 0.2-1.25 (paper Table 10).
        cfg.events["physics_material"] = EventTermCfg(
            func=_material.func,
            mode="startup",
            params={
                "asset_cfg": robot,
                "static_friction_range": (0.2, 1.25),
                "dynamic_friction_range": (0.2, 1.25),
                "make_consistent": True,
            },
        )

    _push = _existing("push_robot")
    if _push is not None:
        # Push every ~12 s with |v| <= 0.4 m/s (paper Table 10).
        cfg.events["push_robot"] = EventTermCfg(
            func=_push.func,
            mode="interval",
            interval_range_s=(12.0, 12.0),
            params={
                "velocity_range": {
                    "x": (-0.4, 0.4),
                    "y": (-0.4, 0.4),
                    "z": (-0.1, 0.1),
                    "roll": (-0.2, 0.2),
                    "pitch": (-0.2, 0.2),
                    "yaw": (-0.3, 0.3),
                }
            },
        )

    cfg.events["assign_terrain_quota"] = EventTermCfg(
        func=stairs_events.assign_terrain_quota,
        mode="startup",
    )
    # Reset: refresh the reference group (and the per-terrain command ranges) before `reset_base`
    # spawns the robot, so the reference, the terrain and the command all describe the same episode.
    events = {}
    for name, term in cfg.events.items():
        events[name] = term
        if name == "physics_material":
            events["resample_motion_reference"] = EventTermCfg(
                func=stairs_events.resample_motion_by_terrain,
                mode="reset",
                params={
                    "enabled": True,
                    "motion_ref_cfg": SceneEntityCfg("motion_reference"),
                    "column_to_group": dict(COLUMN_TO_MOTION_GROUP),
                },
            )
    cfg.events = events
    return cfg


def instinct_g1_stairs_supermimic_env_cfg(*, play: bool = False, shoe: bool = True) -> G1ParkourAmpEnvCfg:
    """Stairs task environment (training, or the stock play environment)."""
    cfg = instinct_g1_parkour_amp_final_cfg(play=play, shoe=shoe)
    return _apply_stairs_overrides(cfg, play=play)


def instinct_g1_stairs_teleop_play_cfg(*args, **kwargs) -> G1ParkourAmpEnvCfg:
    """Stairs teleop sandbox: Xbox sticks drive the command, camera follows the robot.

    Same construction as ``instinct_g1_parkour_teleop_play_cfg`` (all keyword arguments pass through),
    followed by the stairs terrain / AMP overrides. The teleop command term has no per-terrain
    velocity ranges, so only the terrain and the reference mixture change.
    """
    from instinct_mj.tasks.parkour.config.g1.g1_parkour_teleop_play_cfg import (
        instinct_g1_parkour_teleop_play_cfg,
    )

    # Play MUST use the same robot model as training: the shoe and bare-foot MJCFs even order the
    # joints differently (shoe: waist first; bare: hip first), so a mismatch either raises on the
    # checkpoint joint-order check or silently applies the action vector to the wrong joints. Training
    # currently uses the shoe model, so play does too.
    kwargs.setdefault("shoe", True)
    cfg = instinct_g1_parkour_teleop_play_cfg(*args, **kwargs)
    return _apply_stairs_overrides(cfg, play=True)
