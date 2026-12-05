"""Train the stairs task with SuperMimic (``Instinct-stairs-Teleop-SuperMimic-G1-V0``).

Identical training path to ``train_parkour`` (same ``launch_training`` + the same non-tyro agent
override mechanism), but defaulting to the stairs task, whose env defines the three-terrain
curriculum (flat / up-stairs / down-stairs) and the 30/35/35 reference-motion mixture.

    python -m instinct_mj.scripts.supermimic.train_stairs [--num-envs N] [--device cuda:0] [--agent.<field> <value> ...]

Examples
--------
::

    # fresh run, 1024 envs, checkpoint every 5000 iterations
    MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_stairs \
        --num-envs 1024 --device cuda:0 \
        --agent.max-iterations 300000 --agent.save-interval 5000 \
        --agent.run-name stairs_v1 --agent.foothold-enabled True --agent.heightmap-resolution 0.025

    # resume (a reward/terrain change invalidates the critic scale -> warm the world model first)
    MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_stairs \
        --num-envs 1024 --device cuda:0 \
        --agent.load-run /abs/path/logs/instinct_rl/g1_stairs_supermimic/<run> \
        --agent.load-checkpoint model_50000.pt --agent.wm-only-iters 50500
"""

from __future__ import annotations

import argparse
import dataclasses

import instinct_mj.tasks  # noqa: F401  (register the tasks)
from instinct_mj.scripts.instinct_rl.train import TrainConfig, launch_training
from instinct_mj.scripts.supermimic.train_parkour import _cast

DEFAULT_TASK = "Instinct-stairs-Teleop-SuperMimic-G1-V0"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--device", default=None)
    args, rest = parser.parse_known_args()
    cfg = TrainConfig.from_task(args.task)
    agent = cfg.agent
    if len(rest) % 2 != 0:
        raise ValueError(f"agent overrides must be '--agent.<field> <value>' pairs, got {rest}")
    for flag, text in zip(rest[::2], rest[1::2]):
        if not flag.startswith("--agent."):
            raise ValueError(f"unknown argument {flag}")
        name = flag[len("--agent.") :].replace("-", "_")
        if not hasattr(agent, name):
            raise ValueError(f"the agent cfg has no field {name}")
        setattr(agent, name, _cast(text, getattr(agent, name)))
    agent.resume = agent.load_run is not None
    launch_training(args.task, dataclasses.replace(cfg, agent=agent, num_envs=args.num_envs, device=args.device))


if __name__ == "__main__":
    main()
