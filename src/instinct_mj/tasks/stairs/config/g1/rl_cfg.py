"""Instinct-RL / SuperMimic agent configuration of the stairs task.

The policy, the encoder, the discriminator and the SuperMimic hyperparameters are inherited
**unchanged** from the parkour task (``MoEPolicyCfg``: depth Conv2d encoder + 4-expert MoE actor;
``ParkourSuperMimicRunnerCfg``: world model / imagination / style reward). Only three task-level
defaults differ, all of them environment-facing rather than network-facing:

* ``experiment_name`` -- stairs runs log under ``logs/instinct_rl/g1_stairs_supermimic`` instead of
  mixing with the parkour runs;
* ``run_name`` -- prefixed with ``stairs_supermimic`` for the same reason;
* ``foothold_min_level`` -- ``0`` instead of ``3``.

The last one is the only behavioural change and it follows the new terrain: the parkour task used
levels 0-2 for easy rough/gap columns where foot placement is trivial, so the SSR foothold guidance
only kicked in from level 3. In the stairs task *every* column is a step surface -- level 0 is the
stair the AMP was captured on -- so gating the guidance off below level 3 would disable it exactly
on the terrain the reference motions describe. Flat ground is harmless: the foothold reward's
stance baseline (``foothold_reward_baseline = 1.0``) makes a perfectly supported foot score exactly
zero there.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from instinct_mj.tasks.parkour.config.g1.rl_cfg import (  # noqa: F401  (the inherited network)
    G1ParkourSuperMimicRunnerCfg,
    MoEPolicyCfg,
)


@dataclass(kw_only=True)
class G1StairsSuperMimicRunnerCfg(G1ParkourSuperMimicRunnerCfg):
    """Parkour SuperMimic agent cfg with stairs defaults (identical network)."""

    experiment_name: str = "g1_stairs_supermimic"
    foothold_min_level: int = 0
    style_reward_coef: float = 4.0
    swing_clearance_coef: float = 6.0
    swing_clearance_flat_floor: float = 0.25
    """Fraction of the foot-lift reward that also applies on flat ground (parkour: 0).

    Without it the lift term is exactly zero except inside the 0.12 m lookahead window in front of a
    riser; eight attempts measured 1.7e-11 of the budget because the policy dies long before it gets
    there. 0.25 pays for lifting the foot by ~4 cm while walking normally, which is the sub-skill a
    0.10 m riser needs, and reaches full weight (1.0) at a >= 0.10 m step ahead.
    """
    step_up_bonus_coef: float = 8.0
    stagger_coef: float = 8.0
    lateral_drift_coef: float = 2.0
    arm_symmetry_coef: float = 0.5
    arm_amplitude_coef: float = 4.0
    leg_symmetry_coef: float = 2.0
    stride_symmetry_coef: float = 1.5
    """Penalise |air_time_L - air_time_R| while one foot is in swing (play: the left and right gaits
    differed, and the right leg tended not to place the foot on the tread)."""
    hover_coef: float = 1.5
    """Penalise a swing foot held more than ``hover_deadband`` (0.12 m) above the local ground -- i.e.
    the foot hanging in the air instead of being placed on the tread."""
    foot_heading_coef: float = 1.0
    """Penalise the foot yaw deviating from the body heading (play: the foot landed at an angle to the
    direction of travel)."""
    foot_lateral_coef: float = 2.0
    """Penalise the foot landing off the hip line (play: the left leg swung out to the left before
    landing). Deadband ``foot_lateral_deadband`` = 0.12 m."""
    stand_still_coef: float = 8.0
    climb_bonus_coef: float = 0.0
    """DISABLED (0.0): kept for reference only.

    This *potential* term pays while the two feet stand on different treads, and v12 showed that it is
    reward-hackable: the policy learned to hop up the stairs on one leg (148 right-foot landings vs 9
    left-foot ones, alternation 0.08-0.10) because keeping one foot up on a tread was enough to collect
    it -- exactly the opposite of the "alternate both feet" requirement. The alternation is enforced
    instead by ``step_up_bonus``: it only pays when a foot *lands* on a tread higher than the other
    foot's support, so the other foot has to be brought up too before the bonus can fire again.

    Original docstring: dense potential reward for standing on a tread above the cell's spawn platform
    (parkour: 0).

    Across v2..v9 the down-stairs column was solved (13 treads, alternation 0.76-0.85, no falls) while the
    up-stairs column never gained a single centimetre: the policy walks to the riser, lifts the foot
    (swing duration 0.09 -> 0.24 s, lift reward 0.037) and stops. The event bonus (``step_up_bonus``) only
    fires *on* the landing and measured 7e-05, so this potential term pays every step while a foot is up
    on a tread -- ``clamp((h_support - z_platform) / 0.10, 0, 1)``.
    """
    """Magnitude of the stand-still penalty: penalise swing-foot speed while the command is ~0.

    Play showed the robot *stomping in place* at a zero command instead of standing still: the env's
    ``stand_vel_penalty`` only looks at the root velocity, which a stomp keeps near zero, so nothing
    penalised the motion. The term is analytic-only (``stand_still_penalty``) and applies only when the
    command is ~0, so it cannot slow the robot down while walking.
    """

    stand_still_coef: float = 8.0
    """Outcome bonus for landing a foot on a higher tread (analytic, imagination-side only).

    Six attempts (v2..v6) all failed the same way: flat walking solved (level 5.8, 94% of episodes
    timeout), stair columns stuck at level 0-1 with 98-100% termination and a net height gain of zero,
    while both the foot-lift process reward (~7e-06 of the budget) and the footing predictor stayed
    healthy. The missing signal is the *event* "this foot is now one step higher", so it is paid directly.
    """
    """Weight of the (analytic, imagination-side) foot-lift term. The parkour default is 2.0 with a
    sigmoid that is numerically dead at a low foot (~5e-6 gradient/m); the stairs task uses the bounded
    ramp of ``ParkourMDP.swing_clearance`` and needs it to be a real share of the budget, because
    clearing the riser is the capability the policy was missing (flat solved at level 5.8, stair columns
    98-100% termination at level 0)."""
    """AMP style weight (parkour default 7.5). The discriminator is terrain-unconditional, so on stairs
    it can only reward "a smooth gait" -- which a march-in-place gait already satisfies. It consumed
    36% of the reward budget while the stair-relevant terms were starved; 4.0 keeps the imitation
    prior without dominating the translation/stepping signal.

    Do **not** go lower: v7 used 2.0 and the gait collapsed (flat terrain level 0 at 5k iterations vs
    3.3 for the same code at 4.0; the down-stairs skill that v6 had at 5k was gone as well). The style
    term is the only "how to walk" prior available -- the AMP clips contain no stair motion."""

    def __post_init__(self):
        # Keep the parkour defaults (``resume`` from ``load_run``, ``max_iterations``,
        # ``save_interval``, ``log_interval``, ``policy`` = ``MoEPolicyCfg``); only the naming differs.
        super().__post_init__()
        gpu = f"_GPU{os.environ.get('CUDA_VISIBLE_DEVICES')}" if "CUDA_VISIBLE_DEVICES" in os.environ else ""
        self.run_name = f"stairs_supermimic{gpu}"


def g1_stairs_supermimic_instinct_rl_cfg() -> G1StairsSuperMimicRunnerCfg:
    return G1StairsSuperMimicRunnerCfg()
