"""Register the G1 stairs tasks."""

# Copyright (c) 2022-2025, The Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from instinct_mj.tasks.registry import register_instinct_task

# Same runner as the parkour task: SuperMimic (world model + BPTT imagination, no PPO) with the
# adversarial AMP style reward. The runner only consumes the task's env cfg + agent cfg, so reusing
# it keeps the training algorithm and the network identical to the parkour task.
STAIRS_SUPERMIMIC_RUNNER_ENTRY_POINT = "instinct_mj.rl.supermimic.parkour.runner:ParkourSuperMimicRunner"


def _stairs_train_env_cfg():
    from .g1_stairs_env_cfg import instinct_g1_stairs_supermimic_env_cfg

    # 2026-11-18: the shoe variant was a training crutch (2.3 cm sole lift with the blue collision
    # geoms). The user wants the bare foot, so the geometry AND the two constants it was tuned with are
    # reverted together: see terrain.sole_offset (-0.058 -> -0.035) and base_height target (0.74 ->
    # 0.717). Architecture (networks / observation dims / reward formulas) is unchanged.
    return instinct_g1_stairs_supermimic_env_cfg(play=False, shoe=False)


def _stairs_play_env_cfg():
    from .g1_stairs_env_cfg import instinct_g1_stairs_teleop_play_cfg

    return instinct_g1_stairs_teleop_play_cfg()


def _stairs_rl_cfg():
    from .rl_cfg import g1_stairs_supermimic_instinct_rl_cfg

    return g1_stairs_supermimic_instinct_rl_cfg()


register_instinct_task(
    task_id="Instinct-stairs-Teleop-SuperMimic-G1-V0",
    env_cfg_factory=_stairs_train_env_cfg,
    play_env_cfg_factory=_stairs_play_env_cfg,
    instinct_rl_cfg_factory=_stairs_rl_cfg,
    runner_entry_point=STAIRS_SUPERMIMIC_RUNNER_ENTRY_POINT,
)


# ---------------------------------------------------------------------------------------------
# PPO variant: SSR recurrent perception, terrain-conditioned AMP and imagined foothold guidance.
# Terrain geometry / motion assets are shared; observations and training are task-specific.
# ---------------------------------------------------------------------------------------------
def _stairs_ppo_env_cfg():
    from .ssr_cfg import env_cfg
    return env_cfg()


def _stairs_ppo_play_env_cfg():
    from .ssr_cfg import play_env_cfg
    return play_env_cfg()


def _stairs_ppo_rl_cfg():
    from .ssr_cfg import agent_cfg
    return agent_cfg()


# SSR uses recurrent equivariant perception and four disjoint optimizers.
STAIRS_PPO_RUNNER_ENTRY_POINT = "instinct_mj.rl.stairs_ssr.runner:StairsSSRRunner"
STAIRS_PPO_ENV_ENTRY_POINT = "instinct_mj.rl.stairs_ssr.env:StairsSSREnv"

register_instinct_task(
    task_id="Instinct-stairs-Teleop-PPO-G1-V0",
    env_cfg_factory=_stairs_ppo_env_cfg,
    play_env_cfg_factory=_stairs_ppo_play_env_cfg,
    instinct_rl_cfg_factory=_stairs_ppo_rl_cfg,
    env_entry_point=STAIRS_PPO_ENV_ENTRY_POINT,
    runner_entry_point=STAIRS_PPO_RUNNER_ENTRY_POINT,
)

register_instinct_task(
    task_id="Instinct-stairs-Teleop-PPO-G1-Play-v0",
    env_cfg_factory=_stairs_ppo_play_env_cfg,
    play_env_cfg_factory=_stairs_ppo_play_env_cfg,
    instinct_rl_cfg_factory=_stairs_ppo_rl_cfg,
    env_entry_point=STAIRS_PPO_ENV_ENTRY_POINT,
    runner_entry_point=STAIRS_PPO_RUNNER_ENTRY_POINT,
)


register_instinct_task(
    task_id="Instinct-stairs-Teleop-SuperMimic-G1-Play-v0",
    env_cfg_factory=_stairs_play_env_cfg,
    play_env_cfg_factory=_stairs_play_env_cfg,
    instinct_rl_cfg_factory=_stairs_rl_cfg,
    runner_entry_point=STAIRS_SUPERMIMIC_RUNNER_ENTRY_POINT,
)


# ---------------------------------------------------------------------------------------------
# Parkour PPO/AMP checkpoint continued on the SSR stairs terrain (user directive 2026-11-21).
# Same network, same algorithm, same observation groups as Instinct-Parkour-Target-Amp-G1-v0; the
# terrain, the AMP reference (parkour clip only) and two foot-placement rewards differ.
# ---------------------------------------------------------------------------------------------
def _parkour_stairs_train_env_cfg():
    from .g1_parkour_stairs_cfg import instinct_g1_parkour_stairs_amp_env_cfg

    return instinct_g1_parkour_stairs_amp_env_cfg(play=False, shoe=True)


def _parkour_stairs_play_env_cfg():
    from .g1_parkour_stairs_cfg import instinct_g1_parkour_stairs_teleop_play_cfg

    return instinct_g1_parkour_stairs_teleop_play_cfg()


def _parkour_stairs_rl_cfg():
    from .g1_parkour_stairs_cfg import g1_parkour_stairs_instinct_rl_cfg

    return g1_parkour_stairs_instinct_rl_cfg()


register_instinct_task(
    task_id="Instinct-Parkour-Target-Amp-Stairs-G1-v0",
    env_cfg_factory=_parkour_stairs_train_env_cfg,
    play_env_cfg_factory=_parkour_stairs_play_env_cfg,
    instinct_rl_cfg_factory=_parkour_stairs_rl_cfg,
)


def _bidirectional_env_cfg():
    from .bidirectional_ssr_cfg import env_cfg

    return env_cfg()


def _bidirectional_play_env_cfg():
    from .bidirectional_ssr_cfg import play_env_cfg

    return play_env_cfg()


def _bidirectional_agent_cfg():
    from .bidirectional_ssr_cfg import agent_cfg

    return agent_cfg()


for task_id, factory in (
    ("Instinct-stairs-Bidirectional-SSR-G1-v0", _bidirectional_env_cfg),
    ("Instinct-stairs-Bidirectional-SSR-G1-Play-v0", _bidirectional_play_env_cfg),
):
    register_instinct_task(
        task_id=task_id,
        env_cfg_factory=factory,
        play_env_cfg_factory=_bidirectional_play_env_cfg,
        instinct_rl_cfg_factory=_bidirectional_agent_cfg,
        env_entry_point="instinct_mj.rl.stairs_ssr.env:BidirectionalStairsSSREnv",
        runner_entry_point="instinct_mj.rl.stairs_ssr.bidirectional:BidirectionalSSRRunner",
    )
