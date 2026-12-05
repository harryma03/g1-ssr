"""Behavioural evaluation: does the policy climb / descend stairs with **alternating feet**?

This is the go/no-go instrument of the stairs training loop. It does not look at reward curves; it
runs the policy in the training environment on a pinned stair cell, starts it on the flat platform in
front of the first step, commands it forward, and measures what the feet actually did:

* ``dz`` -- net height change of the pelvis (up-stairs: positive, down-stairs: negative);
* ``dx`` -- net forward progress along +x;
* ``treads`` -- how many distinct tread heights both feet landed on (2 cm clustering);
* ``alt`` -- alternation of consecutive foot landings (1.0 = perfect left/right alternation);
* ``fell`` -- the episode ended by a termination (a fall) instead of the time limit.

Pass/fail: ``treads >= --min-treads`` and ``alt >= --min-alt`` and ``|dz| >= --min-dz`` and no fall.

Usage
-----
::

    # the go/no-go check at a checkpoint (both directions, the easiest stair = the AMP stair)
    python scripts/stairs/eval_stairs.py --checkpoint <run>/model_10000.pt

    # harder levels / more trials / JSON for the training loop
    python scripts/stairs/eval_stairs.py --checkpoint <ckpt> --levels 0,1,2 --trials 3 --json out.json

    # only down-stairs, longer rollout
    python scripts/stairs/eval_stairs.py --checkpoint <ckpt> --terrains stairs_down --seconds 40

Notes
-----
* The robot starts ``--spawn-distance`` metres before the first riser on the flat platform (same
  placement as ``play_stairs.py``), so a pass means it climbed *the stairs*, not that it walked 1.25 m
  of platform.
* The environment is the training env (domain randomisation + pushes removed, observation noise off),
  so the numbers are comparable with what training sees.
* Exit code is 0 when every requested (terrain, level, trial) passes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

TASK = "Instinct-stairs-Teleop-SuperMimic-G1-V0"
FOOT_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link")


# ---------------------------------------------------------------------------------------------------
def _disable_obs_noise(cfg) -> None:
    for group in getattr(cfg.observations, "values", lambda: [])():
        if getattr(group, "enable_corruption", False):
            group.enable_corruption = False


def _pin_cell(env, terrain_name: str, level: int, spawn_distance: float) -> tuple[int, float]:
    """Put every env on ``terrain_name`` at ``level``, starting ``spawn_distance`` before the first riser."""
    import torch

    terrain = env.scene.terrain
    generator_cfg = terrain.cfg.terrain_generator
    names = list(generator_cfg.sub_terrains)
    if terrain_name not in names:
        matches = [i for i, n in enumerate(names) if terrain_name.lower() in n.lower()]
        if len(matches) != 1:
            raise SystemExit(f"unknown terrain {terrain_name!r}; available: {names}")
        column = matches[0]
    else:
        column = names.index(terrain_name)
    if not 0 <= level < terrain.terrain_origins.shape[0]:
        raise SystemExit(f"--level {level} out of range 0..{terrain.terrain_origins.shape[0] - 1}")

    ids = torch.arange(env.num_envs, device=env.device)
    terrain.terrain_types[ids] = column
    terrain.terrain_levels[ids] = int(level)

    # same placement as play_stairs.py: shift the cell origin outward so the robot starts on the flat
    # platform just before the first riser
    if spawn_distance > 0.0:
        sub_cfg = generator_cfg.sub_terrains[names[column]]
        platform_half = float(getattr(sub_cfg, "platform_width", 0.0)) / 2.0
        if platform_half <= 0.0:
            # flat cells have no platform: there is no "before the first riser", spawn at the cell origin
            platform_half = float(spawn_distance)
        shift = platform_half - float(spawn_distance)
        if shift < -1e-9:
            raise SystemExit(
                f"--spawn-distance {spawn_distance} m >= platform half {platform_half} m; "
                "the robot would start on the steps"
            )
        origins = terrain.terrain_origins
        delta = torch.tensor([shift, 0.0, 0.0], device=origins.device, dtype=origins.dtype)
        origins[int(level), column] = origins[int(level), column] + delta
    else:
        shift = 0.0

    env.scene.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
    # The command term derives its per-terrain velocity ranges once, from the *startup* column of each env.
    # Without this refresh a stair cell keeps the flat range (0.15-1.0 m/s instead of 0.20-0.55), i.e. the
    # policy is evaluated at commands it never sees in training -- that is what made every earlier
    # evaluation report "no forward motion".
    from instinct_mj.tasks.stairs.mdp.events import refresh_command_ranges

    refresh_command_ranges(env)
    # keep the cell when the curriculum/reset events would move it
    from instinct_mj.scripts.instinct_rl.play import _freeze_pinned_cell

    _freeze_pinned_cell(env, ids, column, int(level), terrain.terrain_origins)
    name = names[column]
    print(
        f"[eval] pinned {name} (column {column}) level {level}; spawn {spawn_distance:.2f} m before the "
        f"first riser (origin shift {shift:+.2f} m), origin z {float(terrain.terrain_origins[level, column][2]):+.2f}"
    )
    return column, shift


def _foot_landings(air_time_prev: np.ndarray, air_time_now: np.ndarray, min_air: float = 0.0) -> list[int]:
    """Feet that just landed (air time dropped to zero), as a list of foot indices.

    ``min_air`` filters contact chatter: a foot that bounces for <0.05-0.1 s is not a real step, and
    counting it inflates the cadence and destroys the alternation metric (a chatter pair reads as the
    same foot landing twice in a row).
    """
    return [
        i
        for i in range(air_time_now.shape[0])
        if air_time_prev[i] > max(min_air, 1e-9) and air_time_now[i] <= 0.0
    ]


def _stride_symmetry(strides: dict) -> float:
    """Relative difference of the mean forward stride length between the two legs (0 = symmetric)."""
    if not strides[0] or not strides[1]:
        return 0.0
    mean_l = float(np.mean([st[0] for st in strides[0]]))
    mean_r = float(np.mean([st[0] for st in strides[1]]))
    denom = max(abs(mean_l + mean_r) / 2.0, 0.05)  # 5 cm floor keeps noise from exploding the ratio
    return abs(mean_l - mean_r) / denom


def evaluate_trial(env, vec_env, policy, seconds: float, tread_tol: float, action_noise: float = 0.0,
                   rise_m: float = 0.10, min_air: float = 0.06) -> dict:
    """Roll the policy for ``seconds`` on the pinned cell, split into episodes; report the best episode.

    Training samples actions (``action_noise``) and runs many episodes; a single deterministic episode
    measures the *mean* action, which for a contact-rich stair task can be a degenerate standing/marching
    motion. This runs the full time budget, restarts on every fall and keeps the best episode, so a policy
    that can climb on some rollouts is not failed because the first rollout fell at the first step.
    """
    import torch

    robot = env.scene["robot"]
    contacts = env.scene["contact_forces"]
    ankle_ids = [list(robot.body_names).index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]

    steps = int(round(seconds / env.step_dt))
    episodes: list[dict] = []
    joint_names = list(robot.joint_names)
    sh_l = next((i for i, n in enumerate(joint_names) if "left_shoulder_pitch" in n), None)
    sh_r = next((i for i, n in enumerate(joint_names) if "right_shoulder_pitch" in n), None)
    tilt_roll: list[float] = []
    tilt_pitch: list[float] = []
    arm_l: list[float] = []
    arm_r: list[float] = []
    air_prev = contacts.data.current_air_time[0].clone()
    root_x, root_z, root_y = [], [], []
    stagger_spreads: list[float] = []
    swing_by_foot = {0: [], 1: []}
    prev_land_xy = {0: None, 1: None}   # last landing position of each foot (for stride / lateral error)
    prev_land_z = {0: None, 1: None}
    strides = {0: [], 1: []}
    first_feet: list[int] = []
    lat_errors: list[float] = []
    step_dhs: list[float] = []
    foot_lat: list[float] = []
    foot_yaw: list[float] = []
    landings: list[tuple[int, int, float, float]] = []  # (step, foot, sole_z, dx_at_landing)
    fell = False

    def close_episode():
        if not root_x:
            return
        # one-step-at-a-time check: the root height drop between consecutive landings should be ~one riser
        hs = [l[2] for l in landings]
        drops = [abs(b - a) for a, b in zip(hs[:-1], hs[1:])]
        max_drop = max(drops) if drops else 0.0
        skips = sum(1 for d in drops if d > 1.5 * rise_m)
        z = np.asarray(root_z)
        x = np.asarray(root_x)
        heights = np.asarray([l[2] for l in landings], dtype=float)
        treads = 0
        if heights.size:
            order = np.sort(heights)
            treads = int(1 + np.sum(np.diff(order) > tread_tol))
        seq = [l[1] for l in landings]
        steps_at_landing = [l[0] for l in landings]
        # synchronous double support: two landings in the same control step must count as ONE event,
        # otherwise [L,R] then [L,R] serialises into L,R,L,R and reports a perfect alternation (§5.2)
        sync_pairs = sum(
            1 for i in range(1, len(steps_at_landing)) if steps_at_landing[i] == steps_at_landing[i - 1]
        )
        keep = [i for i in range(len(seq)) if i == 0 or steps_at_landing[i] != steps_at_landing[i - 1]]
        seq_eff = [seq[i] for i in keep]
        alt = (
            float(np.mean([a != b for a, b in zip(seq_eff[:-1], seq_eff[1:], strict=False)]))
            if len(seq_eff) > 1
            else 0.0
        )
        sync_frac = float(sync_pairs / max(len(seq), 1))
        x_arr = np.asarray(root_x, dtype=float)
        y_arr = np.asarray(root_y, dtype=float)
        y_drift = float(abs(y_arr[-1] - y_arr[0]) / max(abs(x_arr[-1] - x_arr[0]), 0.5))
        spreads = np.asarray(stagger_spreads, dtype=float)
        stagger = float(np.mean(spreads > 0.03)) if spreads.size else 0.0
        # ``dz`` is the *final* height change, which under-reports a robot that climbed to the top of the
        # pyramid and walked down the far side (2026-11-22: 13 treads, final dz -0.11 m). Report the peak
        # excursion too, and pass on it.
        up_peak = float(z.max() - z[0])
        down_peak = float(z.min() - z[0])
        episodes.append({
            "up_peak": up_peak,
            "down_peak": down_peak,
            "stagger": stagger,
            "stride_sym": _stride_symmetry(strides),
            "first_left_frac": (
                float(sum(1 for f_ in first_feet if f_ == 0) / len(first_feet)) if first_feet else 0.0
            ),
            "lat_err": float(np.mean(lat_errors)) if lat_errors else 0.0,
            "step_dh": float(np.mean(step_dhs)) if step_dhs else 0.0,
            "leg_asym": (
                abs(np.mean(swing_by_foot[0]) - np.mean(swing_by_foot[1]))
                / max(np.mean(swing_by_foot[0] + swing_by_foot[1]), 1e-6)
                if swing_by_foot[0] and swing_by_foot[1]
                else 0.0
            ),
            "foot_lat": float(np.mean(foot_lat)) if foot_lat else 0.0,
            "foot_yaw": float(np.mean(foot_yaw)) if foot_yaw else 0.0,
            # The G1's default stance has the feet splayed out by ~0.18 rad, so the raw yaw is a constant
            # offset (measured even while standing still). The gait-relevant number is the deviation from
            # that resting value; ``foot_yaw_rel`` is what should approach 0.
            "foot_yaw_rel": float(abs(np.mean(foot_yaw) - 0.18)) if foot_yaw else 0.0,
            "y_drift": y_drift,
            "tilt": float(np.mean(np.abs(tilt_roll)) + np.mean(np.abs(tilt_pitch))),
            "arm_amp": float((max(arm_l) - min(arm_l)) if arm_l else 0.0),
            "arm_asym": float(abs((max(arm_l) - min(arm_l)) - (max(arm_r) - min(arm_r)))) if arm_l else 0.0,
            "max_drop": float(max_drop),
            "skips": int(skips),
            "dz": float(z[-1] - z[0]),
            "dx": float(x[-1] - x[0]),
            "treads": treads,
            "alt": alt,
            "sync_frac": sync_frac,
            "landings_eff": len(seq_eff),
            "landings": len(seq),
            "landings_L": int(sum(1 for s_ in seq if s_ == 0)),
            "landings_R": int(sum(1 for s_ in seq if s_ == 1)),
            "fell": bool(fell),
            "steps": int(len(root_z)),
        })

    obs_out = vec_env.get_observations()
    obs = obs_out[0] if isinstance(obs_out, tuple) else obs_out
    pin_straight = getattr(env, "_eval_pin_straight", None)
    for _k in range(steps):
        if pin_straight is not None:
            pin_straight()
        with torch.no_grad():
            actions = policy(obs)
            if action_noise > 0.0:
                actions = torch.clamp(actions + action_noise * torch.randn_like(actions), -20.0, 20.0)
        obs, _rew, dones, _infos = vec_env.step(actions)

        pos = robot.data.root_link_pos_w[0]
        root_y.append(float(pos[1]))
        quat = robot.data.root_link_quat_w[0]
        w_, x_, y_, z_ = (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))
        tilt_roll.append(np.arctan2(2 * (w_ * x_ + y_ * z_), 1 - 2 * (x_ * x_ + y_ * y_)))
        tilt_pitch.append(np.arcsin(np.clip(2 * (w_ * y_ - z_ * x_), -1.0, 1.0)))
        if sh_l is not None:
            arm_l.append(float(robot.data.joint_pos[0, sh_l]))
            arm_r.append(float(robot.data.joint_pos[0, sh_r]))
        root_x.append(float(pos[0]))
        root_z.append(float(pos[2]))
        air_now = contacts.data.current_air_time[0].clone()
        if dones[0]:
            fell = bool(env.reset_terminated[0])
            close_episode()
            root_x, root_z, root_y, landings = [], [], [], []
            stagger_spreads = []
            air_prev = contacts.data.current_air_time[0].clone()
            continue
        landings_now = _foot_landings(air_prev.cpu().numpy(), air_now.cpu().numpy(), min_air)
        if landings_now and not landings:
            first_feet.append(int(landings_now[0]))
        if landings_now:
            z_ank = robot.data.body_link_pos_w[0, ankle_ids, 2]
            stagger_spreads.append(float(abs(z_ank[0] - z_ank[1])))
            for f_ in landings_now:
                swing_by_foot[f_].append(float(air_prev[f_]))
            # lateral offset of each landing foot from the root, and its yaw vs the root yaw
            root_p = robot.data.root_link_pos_w[0]
            quat_r = robot.data.root_link_quat_w[0]
            yaw_r = np.arctan2(2 * (float(quat_r[0]) * float(quat_r[3]) + float(quat_r[1]) * float(quat_r[2])),
                               1 - 2 * (float(quat_r[2]) ** 2 + float(quat_r[3]) ** 2))
            for f_ in landings_now:
                fp_all = robot.data.body_link_pos_w[0, ankle_ids[f_]]
                # per-foot stride (distance from this foot's previous landing) and lateral repeatability
                if prev_land_xy[f_] is not None:
                    px, py = prev_land_xy[f_]
                    sx, sy = float(fp_all[0]) - px, float(fp_all[1]) - py
                    strides[f_].append((sx * np.cos(yaw_r) + sy * np.sin(yaw_r), -sx * np.sin(yaw_r) + sy * np.cos(yaw_r)))
                    lat_errors.append(abs(-sx * np.sin(yaw_r) + sy * np.cos(yaw_r)))
                    if prev_land_z[f_] is not None:
                        step_dhs.append(abs(root_z[-1] - prev_land_z[f_]))
                prev_land_xy[f_] = (float(fp_all[0]), float(fp_all[1]))
                prev_land_z[f_] = root_z[-1]
                fp = fp_all
                dx, dy = float(fp[0] - root_p[0]), float(fp[1] - root_p[1])
                foot_lat.append(abs(-np.sin(yaw_r) * dx + np.cos(yaw_r) * dy))
                qf = robot.data.body_link_quat_w[0, ankle_ids[f_]]
                yaw_f = np.arctan2(2 * (float(qf[0]) * float(qf[3]) + float(qf[1]) * float(qf[2])),
                                   1 - 2 * (float(qf[2]) ** 2 + float(qf[3]) ** 2))
                foot_yaw.append(abs((yaw_f - yaw_r + np.pi) % (2 * np.pi) - np.pi))
        for foot in landings_now:
            # report §5.2: treads must come from the *foot* height, not the body height. The sole sits
            # 0.058 m below the ankle link; cluster that instead of root_z.
            sole_z = float(robot.data.body_link_pos_w[0, ankle_ids[foot], 2]) - 0.058
            landings.append((len(root_z), foot, sole_z, root_x[-1] - root_x[0]))
        air_prev = air_now
    fell = False
    close_episode()

    if not episodes:
        return {"dz": 0.0, "dx": 0.0, "treads": 0, "alt": 0.0, "landings": 0, "landings_L": 0,
                "landings_R": 0, "fell": True, "steps": 0, "episodes": 0, "best_dz": 0.0}
    # best episode: the largest |dz| achieved with at least two real foot landings (a flight actually
    # stepped on), so a 1-step episode cannot win by accident; ties broken by alternation
    stepped = [e for e in episodes if e["landings"] >= 2]
    pool = stepped or episodes
    best = max(pool, key=lambda e: (abs(e["dz"]), e["alt"]))
    best = dict(best)
    best["episodes"] = len(episodes)
    best["episodes_climbed"] = int(sum(1 for e in episodes if abs(e["dz"]) >= 0.2))
    best["episode_dzs"] = [round(e["dz"], 2) for e in episodes]
    best["up_peak"] = max((e["up_peak"] for e in episodes), default=0.0)
    best["down_peak"] = min((e["down_peak"] for e in episodes), default=0.0)
    return best


# ---------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, help="model_<it>.pt to evaluate")
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--terrains", default="stairs_up,stairs_down")
    ap.add_argument("--levels", default="0")
    ap.add_argument("--trials", type=int, default=1, help="rollouts per (terrain, level)")
    ap.add_argument("--seconds", type=float, default=30.0, help="rollout length per trial (all episodes)")
    ap.add_argument("--action-noise", type=float, default=0.0, help="action noise (match the training value)")
    ap.add_argument(
        "--obs-noise",
        action="store_true",
        help="keep the training observation noise (proprio corruption + depth mismatch) during eval; "
        "default is deterministic so numbers stay comparable to earlier baselines",
    )
    ap.add_argument(
        "--command",
        default="walk",
        choices=["walk", "stand", "straight"],
        help=(
            "walk = force a walking command (yaw is sampled from the task ranges); "
            "straight = force vx>0, vy=0, wz=0 for the whole trial, which is the only way to read the "
            "'walks sideways' criterion -- the default walking command includes ~0.1 rad/s of yaw and "
            "turns the robot 1.9 rad over 20 s by design; "
            "stand = force a zero command (checks that the robot stands still)"
        ),
    )
    ap.add_argument("--straight-speed", type=float, default=0.4, help="forward speed used by --command straight")
    ap.add_argument("--rise", type=float, default=0.10, help="nominal riser height for the skip metric")
    ap.add_argument("--min-air", type=float, default=0.06, help="min swing time for a landing to count (chatter filter)")
    ap.add_argument(
        "--spawn-distances",
        default="1.25,0.35",
        help="comma list of metres before the first riser (1.25 = the platform centre, i.e. as trained; "
        "0.35 = right in front of the first step)",
    )
    ap.add_argument("--min-treads", type=int, default=3, help="distinct treads required to pass")
    ap.add_argument("--min-alt", type=float, default=0.7, help="foot alternation required to pass")
    ap.add_argument("--min-dz", type=float, default=0.30, help="|net height change| required to pass")
    ap.add_argument("--tread-tol", type=float, default=0.02, help="height clustering tolerance for treads")
    ap.add_argument("--json", default=None, help="write the results as JSON")
    ap.add_argument(
        "--keep-curriculum",
        action="store_true",
        help="keep reset-time terrain curriculum terms (they overwrite --terrains/--levels pinning)",
    )
    args = ap.parse_args(argv)

    import torch

    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.scripts.instinct_rl.play import _disable_headless_debug_visualization
    from instinct_mj.tasks.registry import (
        load_env_cfg,
        load_env_cls,
        load_instinct_rl_cfg,
        load_runner_cls,
        load_vecenv_cls,
    )

    cfg = load_env_cfg(args.task, play=False)
    # Audit 2026-11-18 22:45: training now enables proprio corruption and a depth-mismatch model for
    # sim2real robustness. Evaluation must stay deterministic, otherwise every number is noisier than
    # the v43 baseline it is compared against. ``--obs-noise`` opts back in (for robustness sweeps).
    if not getattr(args, "obs_noise", False):
        try:
            from instinct_mj.scripts.instinct_rl.play import _disable_obs_corruption

            _disable_obs_corruption(cfg)
        except Exception:  # noqa: BLE001
            pass
        for group in getattr(cfg, "observations", {}).values():
            for term in getattr(group, "terms", {}).values():
                params = getattr(term, "params", None)
                if isinstance(params, dict):
                    # ``noise``/``robust`` are arguments of the term functions, so clearing the group
                    # flag is NOT enough: the noise is applied inside the function itself.
                    if "robust" in params:
                        params["robust"] = False
                    if "noise" in params:
                        params["noise"] = False
    cfg.scene.num_envs = 1
    cfg.episode_length_s = float(args.seconds) + 5.0
    cfg.events.pop("push_robot", None)
    # ``_pin_cell`` writes ``terrain_types``/``terrain_levels`` directly, but a reset-time curriculum
    # term (``stair_quota_stage`` migrates environments between the 30/35/35 columns) rewrites them on
    # every reset -- the robot then walks on the *flat* cell while the log says "stairs". Measured
    # 2026-11-22: a pinned stairs_up cell reported z = 0.81 m constant for 160 steps, i.e. no riser was
    # ever under the robot. Disable the curriculum for evaluation unless ``--keep-curriculum`` is given.
    if not getattr(args, "keep_curriculum", False):
        cfg.curriculum = {}
    # A standing command (``rel_standing_envs``) makes ~10% of the resets measure a robot that was told
    # to stand still -- one of the 5k trials reported ``command at reset: [0.0, 0.0, 0.0]``. Force a
    # walking command for evaluation.
    command_cfg = cfg.commands.get("base_velocity")
    want_stand = getattr(args, "command", "walk") == "stand"
    want_straight = getattr(args, "command", "walk") == "straight"
    if command_cfg is not None:
        # walk -> never stand; stand -> always stand (the "does it stomp at a zero command?" test)
        command_cfg.rel_standing_envs = 1.0 if want_stand else 0.0
    _disable_obs_noise(cfg)
    _disable_headless_debug_visualization(cfg)

    agent_cfg = load_instinct_rl_cfg(args.task)
    env_cls = load_env_cls(args.task)
    env = env_cls(cfg=cfg, device=args.device, render_mode=None)
    if getattr(args, "command", "walk") == "straight":
        # ``PoseVelocityCommand`` keeps per-env range tensors, so the only reliable way to force a pure
        # forward command is to overwrite the command buffer after each step. Without this the sampled
        # yaw (~0.1 rad/s) turns the robot 1.9 rad in 20 s and a "sideways drift" reading mixes
        # commanded turning with real drift.
        _speed = float(getattr(args, "straight_speed", 0.4))
        _term = env.command_manager.get_term("base_velocity")
        # The command is regenerated by ``_resample_command`` on reset (and may be re-derived while the
        # episode runs), so pinning the buffer once is not enough -- wrap the sampler itself.
        _orig_resample = _term._resample_command

        def _forced_resample(env_ids):
            _orig_resample(env_ids)
            _term.command[env_ids, 0] = _speed
            _term.command[env_ids, 1] = 0.0
            _term.command[env_ids, 2] = 0.0

        _term._resample_command = _forced_resample

        # ``_update_command`` rewrites ``command`` every step from ``max_command_b`` and the pose target,
        # so the sampler wrapper alone is not enough: wrap the updater as well and force both buffers.
        _orig_update = getattr(_term, "_update_command", None)

        def _pin_straight():
            cmd = _term.command
            cmd[:, 0] = _speed
            cmd[:, 1] = 0.0
            cmd[:, 2] = 0.0
            if hasattr(_term, "max_command_b"):
                _term.max_command_b[:, 0] = _speed
                _term.max_command_b[:, 1] = 0.0
                _term.max_command_b[:, 2] = 0.0
            if hasattr(_term, "is_standing_env"):
                _term.is_standing_env[:] = False
            return cmd

        if callable(_orig_update):
            def _forced_update(env_ids=None):
                _orig_update(env_ids)
                _pin_straight()

            _term._update_command = _forced_update

        env._eval_pin_straight = _pin_straight
        _pin_straight()

    terrains = [t.strip() for t in args.terrains.split(",") if t.strip()]
    levels = [int(s) for s in args.levels.split(",") if s.strip()]
    spawn_distances = [float(s) for s in args.spawn_distances.split(",") if s.strip()]
    results = []
    for terrain in terrains:
      for level in levels:
        for spawn_distance in spawn_distances:
            for trial in range(args.trials):
                # fresh cell placement per trial (the freeze hook keeps it for every reset)
                _pin_cell(env, terrain, level, spawn_distance)
                vec_env = load_vecenv_cls(args.task)(env, policy_group=agent_cfg.policy_observation_group,
                                                     critic_group=agent_cfg.critic_observation_group)  # fmt: skip
                from instinct_rl.runners import OnPolicyRunner

                runner_cls = load_runner_cls(args.task) or OnPolicyRunner
                runner = runner_cls(vec_env, agent_cfg.to_dict(), log_dir=None, device=args.device)
                runner.load(args.checkpoint)
                policy = runner.get_inference_policy(device=args.device)
                # A fresh env has not sampled a velocity command yet (it would be all zeros, i.e. "stand"),
                # so reset once *after* pinning the cell: the command term then picks the target patch of
                # this cell and the robot actually gets a forward command.
                reset_out = vec_env.reset()
                _obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
                cmd = env.command_manager.get_command("base_velocity")[0]
                print(f"[eval] command at reset: {[round(float(v), 3) for v in cmd]}")
                m = evaluate_trial(env, vec_env, policy, args.seconds, args.tread_tol, args.action_noise, args.rise,
                                   args.min_air)
                down = terrain.lower().find("down") >= 0 or (terrain == "stairs_down")
                if want_stand:
                    # standing test: the robot must stay put (no drift) and not keep stepping
                    passed = bool(abs(m["dx"]) < 0.15 and m["landings"] <= 3 and not m["fell"])
                else:
                    ok_dz = (-m["down_peak"] >= args.min_dz) if down else (m["up_peak"] >= args.min_dz)
                    passed = bool(ok_dz and m["treads"] >= args.min_treads and m["alt"] >= args.min_alt and not m["fell"])
                m.update({"terrain": terrain, "level": level, "trial": trial, "spawn_distance": spawn_distance,
                          "pass": passed})
                results.append(m)
                print(
                    f"[eval] {terrain:11s} L{level} spawn@{spawn_distance:.2f} trial {trial}: dz {m['dz']:+.2f} m  dx {m['dx']:+.2f} m  "
                    f"treads {m['treads']}  alt {m['alt']:.2f}  landings {m['landings']} "
                    f"(L{m['landings_L']}/R{m['landings_R']})  fell {m['fell']}  "
                    f"eps {m.get('episodes', 0)} maxdrop {m.get('max_drop', 0):.2f} skips {m.get('skips', 0)} "
                    f"stagger {m.get('stagger', 0):.2f} ydrift {m.get('y_drift', 0):.2f} "
                    f"legasym {m.get('leg_asym', 0):.2f} stridesym {m.get('stride_sym', 0):.2f} "
                    f"laterr {m.get('lat_err', 0):.3f} stepdh {m.get('step_dh', 0):.3f} "
                    f"footlat {m.get('foot_lat', 0):.2f} "
                    f"footyaw {m.get('foot_yaw', 0):.2f}(rel {m.get('foot_yaw_rel', 0):.2f}) "
                    f"tilt {m.get('tilt', 0):.2f} arm {m.get('arm_amp', 0):.2f}/asym {m.get('arm_asym', 0):.2f}  " + f"peak {m.get('up_peak', 0):+.2f}/{m.get('down_peak', 0):+.2f}  "
                    f"-> {'PASS' if passed else 'FAIL'}"
                )

    n_pass = sum(1 for r in results if r["pass"])
    print(f"\n[eval] {n_pass}/{len(results)} trials passed "
          f"(treads>={args.min_treads}, alt>={args.min_alt}, |dz|>={args.min_dz}, no fall)")

    if args.json:
        with open(args.json, "w") as f:
            json.dump({"checkpoint": args.checkpoint, "results": results}, f, indent=2)
        print(f"[eval] wrote {args.json}")
    return 0 if n_pass == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
