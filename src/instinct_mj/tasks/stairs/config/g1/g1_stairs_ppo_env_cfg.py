"""Environment config of ``Instinct-stairs-Teleop-PPO-G1-V0``: the SuperMimic stairs environment plus
two SSR/START-inspired *env-side* foothold rewards.

Everything the environment contains is inherited unchanged from
``Instinct-stairs-Teleop-SuperMimic-G1-V0`` (``instinct_g1_stairs_supermimic_env_cfg``): the same
three terrain columns (flat / up-stairs / down-stairs, 30/35/35), the same stair geometry knobs
(riser 0.10 -> 0.20 m, 35 cm tread by default), the same AMP reference mixture
(``assets/motion_reference/stairs_amp_selection.yaml``, 69 clips, 30/35/35), the same observation
groups (``policy`` with the 8-frame depth stack, ``critic`` privileged, ``amp_policy`` /
``amp_reference``), the same domain randomisation, actuator model and terminations.

Only two reward terms are appended, both motivated by the references:

``foot_edge_penalty``  (weight ``-1.0``)
    START eq. (6): penalise a contacting foot that straddles a step edge (the per-foot ray grid sees
    two different surface heights). Bounded to ``[-1, 0]`` per step.

``foothold_support``  (weight ``+0.5``)
    SSR "imagined foothold guidance" as a dense reward: pay for a contacting foot whose support patch
    is flat, i.e. for landing *well inside* a tread instead of on its lip.

Both are ordinary env-side rewards, so PPO consumes them exactly like any other task reward; they do
not exist in the SuperMimic task (which instead gets the equivalent signal from its analytic
foothold head), which is why they are added here rather than to the shared stairs env cfg.
"""

from __future__ import annotations

import os

from mjlab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import GridPatternCfg, ObjRef, RayCastSensorCfg

from instinct_mj.tasks.stairs import mdp as stairs_mdp
from instinct_mj.tasks.stairs.config.g1.g1_stairs_env_cfg import (
    instinct_g1_stairs_supermimic_env_cfg,
    instinct_g1_stairs_teleop_play_cfg,
)


def _add_foothold_rewards(cfg) -> None:
    """Append the SSR/START foothold terms to the task's reward group (idempotent).

    ``cfg.rewards`` is a ``MultiRewardCfg`` mapping group name -> {term name: ``RewardTermCfg``}; the
    task terms live in the group named ``"rewards"``. We insert next to ``feet_at_plane`` when it is
    available so the new terms stay with the foot-placement rewards.
    """
    group = cfg.rewards["rewards"]
    if "foot_edge_penalty" in group:
        return
    group["foot_edge_penalty"] = RewardTermCfg(
        func=stairs_mdp.foot_edge_penalty,
        weight=-1.0,
        params={
            "contact_sensor_name": "contact_forces",
            "left_height_scanner_name": "left_height_scanner",
            "right_height_scanner_name": "right_height_scanner",
            "edge_height": 0.020,
            "edge_scale": 0.100,
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
        },
    )
    # audit (2000 it): climb_progress stayed flat at +0.01 for 2000 iterations -> weight 3 -> 8
    # Audit (2000 it, 2026-11-14): the flat gait was one-leg dominant (52 left / 2 right landings,
    # ``stridesym`` 1.33-1.83); nothing env-side discouraged it.
    # Play feedback: the robot hops instead of striding. Penalise both-feet-off-ground phases.
    # Bounded reward for a confirmed new-tread contact (+ alternation bonus); see rewards_ppo.valid_step_bonus
    group["valid_step"] = RewardTermCfg(
        func=stairs_mdp.valid_step_bonus,
        weight=8.0,
        params={"tread_tol": 0.03, "alternation_scale": 0.5, "asset_cfg": SceneEntityCfg(
            "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))},
    )
    group["feet_clearance"] = RewardTermCfg(
        func=stairs_mdp.feet_clearance_bonus,
        weight=2.0,  # report §4.2: was 8.0 and paid every step for a hovering foot; now a small
                      # command-gated bootstrap term (see the budget comment above)
        params={"target_lift": 0.10, "asset_cfg": SceneEntityCfg(
            "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))},
    )
    group["feet_stride"] = RewardTermCfg(
        func=stairs_mdp.feet_stride_bonus,
        weight=2.0,  # report §4.2: was 10.0 and a forward+back swing collected it twice
        params={"target_speed": 1.2, "asset_cfg": SceneEntityCfg(
            "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))},
    )
    group["arm_swing"] = RewardTermCfg(
        func=stairs_mdp.arm_swing_penalty,
        weight=-12.0,
        params={"max_amplitude": 0.25, "asset_cfg": SceneEntityCfg("robot")},
    )
    group["stand_hop"] = RewardTermCfg(
        func=stairs_mdp.stand_hop_penalty,
        weight=-15.0,
        params={"command_name": "base_velocity", "command_eps": 0.10, "include_yaw": True},
    )
    group["flight_penalty"] = RewardTermCfg(
        func=stairs_mdp.flight_penalty,
        weight=-12.0,
        params={"sensor_name": "contact_forces", "contact_threshold": 1.0},
    )
    group["leg_symmetry_penalty"] = RewardTermCfg(
        func=stairs_mdp.leg_symmetry_penalty,
        weight=-5.0,  # -2.0 left the gait one-leg dominant (v13@1000: L2/R12, stridesym 1.55)
        params={"sensor_name": "contact_forces"},
    )
    # Audit B09: the reward is now the per-step root-height *increment* (max 0.05 m), not the
    # cumulative gain, so the weight must be larger for a comparable per-step magnitude.
    group["climb_progress"] = RewardTermCfg(
        func=stairs_mdp.climb_progress,
        weight=0.0,  # superseded by `valid_step` (report §4.2: in-place bobbing earned this term)
        params={
            "max_gain": 0.05,
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )
    group["foot_center_lateral"] = RewardTermCfg(
        func=stairs_mdp.foot_center_lateral,
        weight=-5.0,   # hold -2.0 left footlat at 0.18-0.24 (deadband is 0.12)
        params={
            "hip_half_width": 0.12,
            "lateral_scale": 0.20,
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
        },
    )
    group["foothold_support"] = RewardTermCfg(
        func=stairs_mdp.foothold_support,
        weight=0.5,
        params={
            "contact_sensor_name": "contact_forces",
            "left_height_scanner_name": "left_height_scanner",
            "right_height_scanner_name": "right_height_scanner",
            "flat_std": 0.015,
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
        },
    )


def _add_trnet_heightmap_sensor(cfg) -> None:
    # Deprecated after the 2026-11-14 audit (B01/B02): the GT is sampled analytically from the cached
    # terrain heightfield (``instinct_mj.rl.terrain_sampler``), so the ray grid is no longer needed.
    return
    """Add the privileged overhead ray grid that supervises TR-Net (START's ground-truth heightmap).

    A single ``GridPatternCfg`` of 0.05 m resolution over 1.6 m x 0.8 m centred on the torso, yaw
    aligned and cast downward: 33 x 17 = 561 rays, i.e. the size of TR-Net's output. It is *not* an
    observation -- only the training hook in ``rl/stairs_trnet_runner.py`` reads it.
    """
    if any(getattr(s, "name", "") == "heightmap_scanner" for s in cfg.scene.sensors):
        return
    cfg.scene.sensors = (
        *cfg.scene.sensors,
        RayCastSensorCfg(
            name="heightmap_scanner",
            frame=ObjRef(type="body", name="torso_link", entity="robot"),
            pattern=GridPatternCfg(resolution=0.05, size=(1.6, 0.8)),
            ray_alignment="yaw",
            max_distance=10.0,
            debug_vis=False,
        ),
    )


#: Reward weights that must differ from the SuperMimic task. The env-side set was tuned for the
#: SuperMimic analytic mirror; fed to PPO directly, ``dof_acc_l2`` alone contributed -0.713 of the
#: -0.854 total per step (83%) and the policy converged to "do not actuate" (episode length collapsed
#: from 11.8 to 2.6 steps, ``base_contact`` 815 terminations). PPO instead needs task reward to
#: dominate the regularisers.
_PPO_REWARD_WEIGHTS: dict[str, float] = {
    # Consolidated reward budget (2026-11-15, after the SSR training review):
    #  * user directive: ``is_alive`` 20 -> 12, and no single term may dominate the budget
    #  * the review measured v6 at is_alive 51.2% / track_lin 23.5% of the absolute budget
    #    (|sum| = 0.7803), with climb_progress at 0.067% -- i.e. survival + tracking crowded out
    #    every task-specific signal. Lowering the two giants and giving the stride/step and climb
    #    terms real weight spreads the budget over the behaviours we actually need.
    #  * the per-step total must stay positive (a negative total teaches "die fast").
    # is_alive: the user asked for 12 and for "no term above 30% of the total". Those two are
    # arithmetically incompatible here: is_alive contributes 0.02 per unit weight per step while
    # everything else sums to ~0.36, so share(w) = 0.02w / (0.02w + 0.36); it is <=30% only for
    # w <= 7.7, and w=12 measures 39.8%. The 30% cap is the functional constraint (one term must not
    # starve the others), so it wins; set 8 and note the trade-off.
    "is_alive": 7.0,
    # 8 -> 12: the 1000-iteration audit found the policy still mostly standing (flat: 4-6 landings and
    # dx 0.40-0.87 m per 20 s, vs 60-80 landings when it actually walks). Changing ONE variable.
    "track_lin_vel_xy_exp": 12.0,
    "track_ang_vel_z_exp": 4.0,
    "feet_air_time": 2.0,          # small: pay for swing, but see the flight penalty below -- 12.0
                                   # made the policy hop (play feedback 2026-11-15)
    # extra positive budget for the behaviours the user actually asked for (stride + foot lift), which
    # also keeps ``is_alive`` below 30% of the total budget
    # REPORT 2026-11-15 §4.2 (P0): continuous "looks like climbing" positives were farmable -- a foot
    # hanging in the air collected `feet_clearance` every step, a forward-then-back swing collected
    # `feet_stride` twice. Both are replaced by the bounded new-tread event below.
    # Bootstrap shaping ONLY (audit 2026-11-16): with the two swing positives at exactly 0 the policy
    # has no attainable positive task signal before it can climb (valid_step is 0 until the first real
    # tread), so its only gradient was `is_alive` against a full penalty stack -> net -0.27/step and a
    # policy that fell every ~1.7 s. A small, command-gated shaping term (max 2 x 0.02 = 0.04/step,
    # vs 0.16 before) restores the "prefer stepping over standing" preference without re-opening the
    # hover/oscillation loophole that the failure analysis identified.
    "feet_clearance": 2.0,
    "feet_stride": 2.0,
    # 25 -> 8: once the fine (0.015 m) terrain field made the new-tread event actually fire, a step
    # paid up to 25*(1+0.5)*0.02 = 0.75/step, which spiked the value targets and produced
    # "Non-finite prediction loss" at iteration ~2470 (v19 crash). 8 bounds it at 0.24/step.
    "valid_step": 8.0,
    # stand-still: no marching/hoping in place (user criterion 2.6). Both new terms are gated on the
    # movement command, this one charges airborne feet + vertical base speed only while standing.
    "stand_hop": -15.0,
    # user criteria 1.3 / 2.4: arms may swing lightly and symmetrically, not like pendulums
    # (measured 1.4-2.06 rad at 2000 iterations vs ~0.3 rad in the reference video)
    "arm_swing": -12.0,
    "dont_wait": -7.0,             # stall cost under a walk command
    "undesired_contacts": -0.2,
    "dof_acc_l2": -3e-7,
    "action_rate_l2": -0.005,
    # posture (raised at the 2000-iteration audit: tilt cost <0.013/step at the old weights)
    "flat_orientation_l2": -20.0,
    "pelvis_orientation_l2": -10.0,
    "heading_align": -3.0,
}


def _rebalance_rewards_for_ppo(cfg) -> None:
    """Apply :data:`_PPO_REWARD_WEIGHTS` and the PPO foothold reward weights."""
    group = cfg.rewards["rewards"]
    # ``dont_wait`` must not punish a robot that is climbing: replace the term with the climb-aware
    # variant (the weight is unchanged, the ramp inside the function fades the penalty).
    if "dont_wait" in group:
        group["dont_wait"].func = stairs_mdp.dont_wait_climb_aware
    # Audit (2000 it): under a zero command the robot still walked 1.7 m in 20 s; make standing pay
    # less and train it more often.
    if "stand_vel_penalty" in group:
        group["stand_vel_penalty"].weight = -6.0  # was -2.0
    command_cfg = cfg.commands.get("base_velocity")
    if command_cfg is not None:
        # 0.25 -> 0.10 (audit 2026-11-17 00:00). Measured on v26/model_1000: 34% of all samples carry
        # a zero command, and on those the tracking reward is 0.80 while on active samples it is
        # 0.01-0.24 -- so the 25% standing envs alone contributed ~0.20 of the 0.335 mean tracking
        # reward, i.e. ~60% of that signal was payment for standing. Cutting it to 10% removes most of
        # the free reward while still teaching the zero-command behaviour.
        # 2026-11-19 14:00 user directive: 0.10 -> 0.15. At 0.10 only 10.9% of the sampled steps carried a
        # zero command, i.e. ~2 standing windows per 20 s episode; the stillness terms need more samples.
        command_cfg.rel_standing_envs = 0.15
    for name, weight in _PPO_REWARD_WEIGHTS.items():
        if name in group:
            group[name].weight = weight


def instinct_g1_stairs_ppo_env_cfg(*, play: bool = False, shoe: bool = True):
    """Stairs environment for PPO training (or its play variant)."""
    cfg = instinct_g1_stairs_supermimic_env_cfg(play=play, shoe=shoe)
    # record the spawn height for ``climb_progress`` (must run after the base reset)
    cfg.events["record_stair_start_z"] = EventTermCfg(
        func=stairs_mdp.record_stair_start_z,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    # ``INSTINCT_STAIR_PPO_STOCK_REWARD=1`` keeps the SuperMimic reward set untouched (A/B ablation:
    # is the collapse caused by the PPO rebalance or by the stairs env itself?)
    if os.environ.get("INSTINCT_STAIR_PPO_STOCK_REWARD", "0") != "1":
        _rebalance_rewards_for_ppo(cfg)
        _add_foothold_rewards(cfg)
    _add_trnet_heightmap_sensor(cfg)
    return cfg


def instinct_g1_stairs_ppo_play_env_cfg(*args, **kwargs):
    """Play sandbox for the PPO stairs task (same as the SuperMimic teleop sandbox + foothold rewards)."""
    cfg = instinct_g1_stairs_teleop_play_cfg(*args, **kwargs)
    _rebalance_rewards_for_ppo(cfg)
    _add_foothold_rewards(cfg)
    # Audit B10: the training factory recorded the spawn height but the play factory did not, so
    # ``climb_progress`` silently returned 0 and ``dont_wait_climb_aware`` fell back to the raw penalty
    # in play. Add the same reset event for train/play parity.
    cfg.events["record_stair_start_z"] = EventTermCfg(
        func=stairs_mdp.record_stair_start_z,
        mode="reset",
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    _add_trnet_heightmap_sensor(cfg)
    return cfg
