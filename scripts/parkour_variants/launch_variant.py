"""Launch ONE of the four from-scratch coefficient variants of the parkour task.

Additive helper -- it does not modify any project code: every knob is either an ``--agent.*`` field
(CLI-overridable by design) or an ``env.rewards[...]`` weight mutated on the freshly built cfg.

    # four runs, one per GPU (see run_all.sh)
    CUDA_VISIBLE_DEVICES=0 python scripts/parkour_variants/launch_variant.py --group G0

Groups (all trained FROM SCRATCH, 2048 envs, 300k iters, save every 7500):

    G0  control   -- stock coefficients.  Run this on the LOCAL machine: it is the reference the four
                     server treatments are compared against.  Not part of run_all.sh by default.
    G1  clearance -- swing_clearance_coef 2.0 -> 5.0                      (more pay for trying)
    G2  unpunish  -- volume_points_penetration -4.0 -> -1.0, dont_wait -1.5 -> -0.8   (less hidden tax)
    G3  foothold  -- foothold_rise_coef 2.0 -> 3.5, swing var 0.03 -> 0.035
    G4  riskoff   -- is_alive 3.0 -> 2.0, swing_clearance_coef 2.0 -> 3.0  (cheaper falls)

The tread-width knob stays at the wide setting (``INSTINCT_STAIR_WIDTH=0.45``, exported by
``run_all.sh``) so that all four groups differ only in the coefficients listed above.
"""

from __future__ import annotations

import argparse
import dataclasses
import os

import instinct_mj.tasks  # noqa: F401  (register the tasks)
from instinct_mj.scripts.instinct_rl.train import TrainConfig, launch_training

TASK = "Instinct-Parkour-Target-Amp-SuperMimic-G1-v0"


def build(group: str, num_envs: int, iters: int, save_interval: int, device: str) -> TrainConfig:
    """Build the :class:`TrainConfig` for one group (pure function: also used by ``--dry-run``)."""
    cfg = TrainConfig.from_task(TASK)
    agent, rewards = cfg.agent, cfg.env.rewards["rewards"]

    # ---- common: from scratch ----
    agent.resume = False
    agent.load_run = None
    agent.load_checkpoint = None
    agent.max_iterations = iters
    agent.save_interval = save_interval
    agent.run_name = f"v11_{group}"
    agent.foothold_enabled = True
    agent.heightmap_resolution = 0.025
    agent.action_smoothness_coef = 0.06

    # ---- per-group coefficients (G0 = stock, nothing touched) ----
    if group == "G1":
        agent.swing_clearance_coef = 5.0
    elif group == "G2":
        rewards["volume_points_penetration"].weight = -1.0
        rewards["dont_wait"].weight = -0.8
    elif group == "G3":
        agent.foothold_rise_coef = 3.5
        agent.foothold_reward_variance_swing = 0.035   # 0.02 was too strict (G0 dropped safe_landing at 0.03)
        # NOTE: feet_air_time is deliberately left at the new default (1.0). Raising it again would
        # push the swing longer and fight the 32-step (0.64 s) imagination window.
    elif group == "G4":
        rewards["is_alive"].weight = 2.0
        agent.swing_clearance_coef = 3.0
    elif group != "G0":
        raise ValueError(f"unknown group {group}")

    return dataclasses.replace(cfg, agent=agent, num_envs=num_envs, device=device)


def describe(group: str, cfg: TrainConfig) -> str:
    a, r = cfg.agent, cfg.env.rewards["rewards"]
    return (
        f"[{group}] envs={cfg.num_envs} iters={a.max_iterations} save={a.save_interval} resume={a.resume} "
        f"| clearance={a.swing_clearance_coef} rise={a.foothold_rise_coef} "
        f"var_sw={a.foothold_reward_variance_swing} | is_alive={r['is_alive'].weight} "
        f"vp={r['volume_points_penetration'].weight} air={r['feet_air_time'].weight} "
        f"dont_wait={r['dont_wait'].weight} | stair_width={os.environ.get('INSTINCT_STAIR_WIDTH', '0.30')}"
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--group", required=True, choices=["G0", "G1", "G2", "G3", "G4"])
    p.add_argument("--num-envs", type=int, default=2048)
    p.add_argument("--iters", type=int, default=300_000)
    p.add_argument("--save-interval", type=int, default=7_500)
    p.add_argument("--device", default=None, help="default: cuda:0 inside this process (map real GPUs with CUDA_VISIBLE_DEVICES)")
    p.add_argument("--dry-run", action="store_true", help="print the effective config and exit (no training)")
    args = p.parse_args()

    cfg = build(args.group, args.num_envs, args.iters, args.save_interval, args.device or "cuda:0")
    print(describe(args.group, cfg), flush=True)
    if args.dry_run:
        return
    launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
