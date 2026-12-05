"""Why does the policy march in place at the first riser instead of mounting it?

One pinned ``stairs_up`` cell, one policy, one question: which of the three plausible causes stops the
robot -- (a) the 0.10 m riser itself is too tall for this gait, (b) mounting from the flat platform is
hard but climbing a *tread-to-tread* riser works, (c) the command/gait is wrong (too fast, too slow)?

The three variants answer them one at a time:

``--rise``
    Override the up-stair riser (default: whatever ``STAIRS_TERRAINS_CFG`` says, 0.10 m at level 0).
    A pass at ``--rise 0.04`` but not at 0.10 says the geometry is the blocker.

``--start-offset``
    Teleport the robot ``offset`` metres along +x *after* the reset, so a positive value drops it onto
    the first/second tread. A pass here but not from the platform says mounting is the blocker, and the
    fix is a spawn distribution on the stairs rather than a reward tweak.

``--command``
    Force a (vx, 0, 0) command instead of the sampled one.

Reported: net ``dz``/``dx``, distinct treads landed on, the tread of every landing (so "lifted the foot
but put it back" is visible), and the maximum swing lift.
"""

from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

import torch

SPEC = importlib.util.spec_from_file_location(
    "eval_stairs", Path(__file__).with_name("eval_stairs.py")
)
EVAL = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EVAL)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--task", default="Instinct-Parkour-Target-Amp-Stairs-G1-v0")
    ap.add_argument("--terrain", default="stairs_up")
    ap.add_argument("--level", type=int, default=0)
    ap.add_argument("--rise", type=float, default=None)
    ap.add_argument("--start-offset", type=float, default=0.0)
    ap.add_argument("--command", type=float, default=None)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--envs", type=int, default=8)
    args = ap.parse_args()

    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.tasks.registry import (
        load_env_cfg,
        load_env_cls,
        load_instinct_rl_cfg,
        load_vecenv_cls,
    )
    from instinct_rl.runners import OnPolicyRunner
    from mjlab.managers import SceneEntityCfg

    from instinct_mj.tasks.stairs.mdp.rewards_ppo import _sole_ground_heights

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = args.envs
    cfg.curriculum = {}
    cfg.commands["base_velocity"].rel_standing_envs = 0.0
    if args.rise is not None:
        sub = cfg.scene.terrain.terrain_generator.sub_terrains[args.terrain]
        sub.step_height_range = (args.rise, args.rise)

    env = load_env_cls(args.task)(cfg, device="cuda:0")
    EVAL._pin_cell(env, args.terrain, args.level, 1.25)
    env.reset()

    robot = env.scene["robot"]
    if args.start_offset:
        pose = robot.data.root_link_pose_w.clone()
        pose[:, 0] += args.start_offset
        pose[:, 2] = 0.0  # re-place on the surface below: reset_to_terrain_height recomputes z
        robot.write_root_link_pose_to_sim(pose)
        env.scene.terrain.update_env_origins()

    agent = load_instinct_rl_cfg(args.task)
    vec = load_vecenv_cls(args.task)(
        env,
        policy_group=agent.policy_observation_group,
        critic_group=agent.critic_observation_group,
    )
    runner = OnPolicyRunner(vec, agent.to_dict(), log_dir=None, device="cuda:0")
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device="cuda:0")

    if args.command is not None:
        cfg.commands["base_velocity"].resampling_time_range = (1e9, 1e9)
    obs = vec.reset()[0]

    names = list(robot.body_names) if hasattr(robot, "body_names") else list(env.scene["robot"].body_names)
    feet_ids = [names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")]
    feet_cfg = SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))
    sensor = env.scene["contact_forces"]

    z0 = float(robot.data.root_link_pos_w[:, 2].mean())
    x0 = float(robot.data.root_link_pos_w[:, 0].mean())
    steps = int(args.seconds / 0.02)
    prev_contact = None
    swing_max = torch.zeros(args.envs, 2, device="cuda:0")
    lifts: list[float] = []
    landings: list[list[float]] = []
    for _ in range(steps):
        if args.command is not None:
            cmd = env.command_manager.get_command("base_velocity")
            cmd[:, 0] = args.command
            cmd[:, 1] = 0.0
            cmd[:, 2] = 0.0
        with torch.no_grad():
            action = policy(obs)
        obs = vec.step(action)[0]
        feet = robot.data.body_link_pos_w[:, feet_ids, :]
        tread = _sole_ground_heights(env, feet_cfg, feet[..., :2], centre=True)
        # sole-relative clearance: the ankle frame sits 0.058 m above the sole
        clearance = torch.clamp(feet[..., 2] - 0.058 - tread, min=0.0)
        contact = torch.max(torch.linalg.vector_norm(sensor.data.force_history, dim=-1), dim=2)[0] > 1.0
        swing_max = torch.where(contact, torch.zeros_like(swing_max), torch.maximum(swing_max, clearance))
        if prev_contact is not None:
            new = contact & ~prev_contact
            if new.any():
                lifts.append(float(swing_max.max()))
                landings.append([round(float(v), 3) for v in tread[0].tolist()])
                swing_max = torch.where(new, torch.zeros_like(swing_max), swing_max)
        prev_contact = contact

    dz = float(robot.data.root_link_pos_w[:, 2].mean()) - z0
    dx = float(robot.data.root_link_pos_w[:, 0].mean()) - x0
    treads = sorted({round(v, 2) for pair in landings for v in pair})
    print(
        f"[climb] rise={args.rise} offset={args.start_offset} cmd={args.command} "
        f"dz={dz:+.3f} dx={dx:+.3f} landings={len(landings)} treads={treads} "
        f"maxlift={max(lifts) if lifts else 0.0:.3f} "
        f"lifted>0.05={sum(1 for v in lifts if v > 0.05)}"
    )
    print(f"[climb] landing treads (first 12): {landings[:12]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
