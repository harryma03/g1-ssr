"""``Instinct-Parkour-Target-Amp-Stairs-G1-v0``: the parkour PPO/AMP task on the SSR stairs terrain.

Why this task exists
--------------------
User directive (2026-11-21): continue training ``Instinct-Parkour-Target-Amp-G1-v0`` (PPO + Wasabi
AMP, ``model_20000.pt``) but

1. put the robot on the SSR stairs terrain (flat / up-stairs / down-stairs columns),
2. use only ``parkour_motion_without_run_retargetted.npz`` as the AMP style reference,
3. add the two foot-placement rewards from the SSR / START references: a ~25 cm stance width and a
   low-impact landing on a stair tread,
4. keep the network untouched (same ``MoEPolicyCfg``: depth Conv2d encoder + 4-expert MoE actor and the
   same critic), so the checkpoint transfers index-for-index.

What is inherited unchanged
---------------------------
* the robot spec (``shoe=True`` -- the checkpoint was trained with ``_parkour_g1_with_shoe_spec``),
  actuator model, domain randomisation, observation groups (``policy`` 8-frame depth stack,
  ``critic`` privileged, ``amp_policy`` / ``amp_reference``), terminations of the parkour task;
* the agent cfg of the parkour task (``G1ParkourPPORunnerCfg``: ``MoEPolicyCfg`` + ``AmpAlgoCfg``,
  24 steps/env, adaptive LR with ``desired_kl`` 0.01) -- only the experiment name, the save interval
  (the user evaluates every 500 iterations) and the iteration budget differ.

What changes
------------
* **terrain** -- ``STAIRS_TERRAINS_CFG`` (three columns, riser 0.10-0.20 m, 35 cm tread) instead of
  the parkour rough/gap columns, with the stairs startup quota and the travel-gated curriculum
  (``_apply_stairs_overrides``);
* **AMP reference** -- ``parkour_only.yaml`` (one clip) instead of the 69-clip stairs mixture and
  instead of the parkour mixture (which also contains the 68 stairs clips);
* **rewards** -- the stairs PPO foothold set (``foot_edge_penalty``, ``foothold_support``,
  ``valid_step``, ``feet_clearance``, ``feet_stride``, ``stand_hop``, ``flight_penalty``,
  ``leg_symmetry_penalty``, ``foot_center_lateral``) plus the user's two new terms
  :func:`~instinct_mj.tasks.stairs.mdp.rewards_ppo.feet_spacing` (25 cm stance) and
  :func:`~instinct_mj.tasks.stairs.mdp.rewards_ppo.soft_landing_stairs` (low-speed touchdown on a
  tread), plus the *analytic gait-quality* set ported from the SuperMimic run that passed 8/8
  (``model_140000.pt``, ``stairs_v37``): ``stagger_bonus``, ``foot_heading_penalty``,
  ``hover_penalty``, ``stride_symmetry_penalty``, ``arm_symmetry_penalty``,
  ``arm_amplitude_penalty``, ``stand_still_penalty``, ``lateral_velocity_penalty``
  (:func:`_add_gait_quality_rewards`).

Reward budget notes
-------------------
``_rebalance_rewards_for_ppo`` is reused, then ``_add_gait_quality_rewards`` re-tunes the weights with
``scripts/stairs/reward_budget_probe.py``, which measures every term on the real env. Measured under
``model_20000.pt`` on the new terrain (48 envs, 120 steps, ``dt`` 0.02): the first assembled stack
paid **-0.093/step** (a negative total is the "die fast" gradient that killed an earlier PPO run at
-0.854/step) with ``is_alive`` +0.139, ``dont_wait`` -0.086 and ``arm_swing`` -0.206/step -- the last
one because ``arm_swing_penalty`` charges ``|q|`` while the default pose already has 0.6 rad elbows;
it is replaced by ``arm_amplitude_penalty`` (deviation from the default pose, 0.30 rad deadband).
After the rebalance the total is **-0.008/step** with a 0.98 positive/negative ratio, ``is_alive``
28% of the absolute budget. Two probe-measured bugs are documented at their fix sites: the missing
``min=0`` clamp in ``foot_heading_penalty`` (it paid a positive reward of +0.015/step) and the 0.18 rad
default foot splay that must be subtracted before charging foot yaw.
"""

from __future__ import annotations

import copy
import os
from dataclasses import dataclass, field

from instinct_mj.tasks.parkour.config.g1.g1_parkour_target_amp_cfg import (
    _PARKOUR_DATASET_DIR,
    _parkour_g1_with_shoe_spec,  # noqa: F401  (kept importable: env.yaml records the spec fn by name)
    instinct_g1_parkour_amp_final_cfg,
    motion_reference_cfg,
)
from instinct_mj.tasks.stairs.config.g1.g1_stairs_env_cfg import (
    _apply_stairs_overrides,
    instinct_g1_stairs_teleop_play_cfg,
)
from instinct_mj.tasks.parkour.config.g1.rl_cfg import G1ParkourPPORunnerCfg
from instinct_mj.tasks.stairs.config.g1.g1_stairs_ppo_env_cfg import (
    _add_foothold_rewards,
    _rebalance_rewards_for_ppo,
)
from instinct_mj.tasks.stairs.mdp import TerrainGroupedAmassMotionCfg

PARKOUR_ONLY_AMP_YAML = os.path.join(_PARKOUR_DATASET_DIR, "parkour_only.yaml")
"""AMP selection table with a single entry: ``parkour_motion_without_run_retargetted.npz``."""


def _parkour_only_motion_reference_cfg():
    """The parkour motion-reference manager with the buffer restricted to the parkour clip.

    ``TerrainGroupedAmassMotionCfg`` is used (not the plain ``AmassMotionCfg``) so the buffer keeps the
    ``set_env_motion_group`` hook that ``resample_motion_by_terrain`` calls. The selection yaml carries
    no ``motion_groups``, so ``require_motion_groups=False`` degrades every environment to the
    unconstrained global distribution -- which here is exactly the one and only clip.
    """
    motion_cfg = TerrainGroupedAmassMotionCfg(
        path=_PARKOUR_DATASET_DIR,
        filtered_motion_selection_filepath=PARKOUR_ONLY_AMP_YAML,
        require_motion_groups=False,
    )
    sensor_cfg = copy.deepcopy(motion_reference_cfg)
    sensor_cfg.motion_buffers = {"run_walk": motion_cfg}
    return sensor_cfg


def _replace_motion_reference(cfg) -> None:
    sensor_cfg = _parkour_only_motion_reference_cfg()
    sensors = tuple(s for s in cfg.scene.sensors if s.name != sensor_cfg.name)
    cfg.scene.sensors = sensors + (sensor_cfg,)


def _add_stairs_foothold_rewards(cfg) -> None:
    """The stairs foothold set plus the two SSR/START-inspired user terms."""
    _add_foothold_rewards(cfg)

    from mjlab.managers import RewardTermCfg, SceneEntityCfg

    from instinct_mj.tasks.stairs import mdp as stairs_mdp

    group = cfg.rewards["rewards"]
    feet_cfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    )
    # User directive 2026-11-21: stance width ~25 cm. SSR's ``feet_lateral_distance`` uses min 0.22 /
    # target 0.28 m; 0.25 m sits inside that band and inside the AMP reference stance, and sigma 0.05
    # leaves 20-30 cm at >= 0.37 of the peak instead of a knife-edge requirement.
    group["feet_spacing"] = RewardTermCfg(
        func=stairs_mdp.feet_spacing,
        weight=0.8,
        params={
            "target_spacing": 0.25,
            "sigma": 0.05,
            "require_double_support": True,
            "contact_sensor_name": "contact_forces",
            "asset_cfg": feet_cfg,
        },
    )
    # User directive 2026-11-21: land on the up/down-stairs treads with low vertical speed. SSR's
    # ``foot_landing_soft`` uses vz_ref 0.5 m/s at weight 2.5 with a dense mask; the event-based form
    # here is worth at most 1.0 per landing, so 1.0 keeps it comparable to one tread step (valid_step
    # is 8.0 * 0.02 = 0.16/step at a 50 Hz control rate).
    group["soft_landing_stairs"] = RewardTermCfg(
        func=stairs_mdp.soft_landing_stairs,
        weight=1.0,
        params={
            "vz_ref": 0.8,
            "tread_tol": 0.03,
            "contact_sensor_name": "contact_forces",
            "asset_cfg": feet_cfg,
        },
    )


def _add_gait_quality_rewards(cfg) -> None:
    """The SuperMimic analytic gait terms that the PPO reward group lacks.

    Rationale (see ``rewards_ppo.py``): the only configuration in this repository with a verified stair
    gait (``logs/instinct_rl/g1_stairs_supermimic/2026-11-13_02-37-39_stairs_v37/model_140000.pt``,
    8/8 acceptance) earned it from analytic terms that the SuperMimic MDP owns and the env-side PPO
    reward group does not have. Each weight below is the coefficient from that run, scaled by the
    per-step magnitude difference between the two reward pipelines (both run at ``dt = 0.02 s``):

    * ``stagger`` 8.0 -- criterion 1.1 (foot A on tread 1, foot B on tread 2), max +0.16/step;
    * ``stand_still`` -8.0 -- criterion 2.6 (no stomping when standing), only on zero-command samples;
    * ``foot_heading`` -3.0 / ``hover`` -4.0 / ``stride_symmetry`` -10.0 / ``arm_symmetry`` -2.0 --
      criteria 1.2 / 2.5 / 1.3+2.4 (skewed walk, hanging leg, left-right stride mismatch, arm asynchrony);
    * ``lateral_velocity`` -20.0 -- criterion 2.1 (no sideways drift under a forward-only command).

    All are cheap privileged-state terms: contacts, ankle poses and the analytic terrain field.
    """
    from mjlab.managers import RewardTermCfg, SceneEntityCfg

    from instinct_mj.tasks.stairs import mdp as stairs_mdp

    group = cfg.rewards["rewards"]
    feet_cfg = SceneEntityCfg(
        "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link")
    )
    sensor_params = {"contact_sensor_name": "contact_forces", "asset_cfg": feet_cfg}

    # Dense stepping signal (2026-11-22 audit). ``feet_clearance_bonus`` pays for lifting against the
    # terrain *under* the foot, so it is satisfied by a hop in place and carries no information about the
    # ledge ahead. Measured on the up-stairs column with ``model_22000.pt`` (64 envs, 200 steps):
    # 0.0008 m/step of foot lift while the terrain 12 cm ahead is 0.074 m higher -- the robot shuffles
    # into the riser and only 22% of contact transitions end on a higher tread. ``swing_clearance``
    # (ramp toward the step ahead, ``swing_clearance_coef 6.0`` in the 8/8 SuperMimic run) pays the first
    # centimetre of lift and scales with the height of the ledge, so it is the term that can produce the
    # missing up-stairs gradient. ``feet_clearance`` stays as the flat-ground baseline at 0.5.
    if "swing_clearance" not in group:
        group["swing_clearance"] = RewardTermCfg(
            func=stairs_mdp.swing_clearance,
            weight=6.0,
            params={"lookahead": 0.12, "delta": 0.03, "ref": 0.10, "floor": 0.25, **sensor_params},
        )
    if "feet_clearance" in group:
        group["feet_clearance"].weight = 0.5

    if "stagger_bonus" not in group:
        group["stagger_bonus"] = RewardTermCfg(
            func=stairs_mdp.stagger_bonus,
            weight=8.0,
            params={"tread_step": 0.10, **sensor_params},
        )
    # Alternation guard (user criterion 1.1). Measured 2026-11-22: ``model_25000`` passed 12/12 with
    # ``alt`` 0.84-0.99, but 25500/26000 dropped to 0.43-0.80 with the climb peaks *unchanged*
    # (+0.55 up / -0.70 down) -- the policy slid into a step-together gait where one foot lands twice in
    # a row and the other foot merely follows onto the same tread. ``stagger_bonus`` cannot see that
    # (both feet still end on different treads) and ``valid_step``'s alternation bonus (0.5) is too small
    # against the per-landing 1.0, so charge the repeated landing directly and raise the alternation
    # bonus to 1.5 so "left, right, left" is worth 2.5 against 1.0 for a doubled step.
    if "alternation_penalty" not in group:
        # DISABLED (weight 0) on purpose. The form shipped in this file was measured against the two
        # checkpoints that bracket the drift: ``model_25000`` (12/12, eval ``alt`` 0.84-0.99) charged
        # -0.00142/step on 58 of 150 steps and ``model_26000`` (5/12, ``alt`` 0.50-0.80) charged
        # -0.00197/step on 77 of 150 steps. A 1.4x separation is not a usable discriminator -- the
        # detector disagrees with ``eval_stairs.py``'s own landing definition, so shipping it would
        # mostly charge normal gait. Kept in the file (and exported) for the next audit; the
        # alternation pressure comes from ``valid_step`` (weight 10, ``alternation_scale`` 1.5) instead.
        group["alternation_penalty"] = RewardTermCfg(
            func=stairs_mdp.alternation_penalty,
            weight=0.0,
            params={**sensor_params},
        )
    if "foot_alternation_bonus" not in group:
        # DISABLED (weight 0): measured 0.00000/step even though landings exist. ``current_air_time`` is
        # filled by the contact sensor's update, which runs *after* the reward manager in
        # ``ManagerBasedRlEnv.step`` -- inside a reward term the buffer still reads the pre-step value, so
        # the air>0.06 -> 0 crossing is never observed (a manual call after ``vec.step`` does see it, which
        # is why this was written). Use ``valid_step`` (force-based, sees transitions) for the same event.
        group["foot_alternation_bonus"] = RewardTermCfg(
            func=stairs_mdp.foot_alternation_bonus,
            weight=0.0,
            params={"contact_sensor_name": "contact_forces", "min_air_time": 0.06, "asset_cfg": feet_cfg},
        )
    if "valid_step" in group:
        # Measured on the training distribution (64 envs, 150 steps, force-based landing detection with a
        # 3-step flight guard): ``model_25000`` 759 landings / 88 repeats (alt 0.884) and the drifted
        # ``model_26000`` 790 / 78 (0.901) -- so on the mixed 30/35/35 columns alternation is already
        # ~0.88 and the pinned-stair evaluation's 0.57-0.85 is the *stairs-only* figure. The event signal
        # therefore has to be sharp on stairs, not dense everywhere: an alternating new-tread landing is
        # now worth 1 + 3.0 against 1.0 for a doubled step.
        # Alternation surcharge. 3.0 produced the best checkpoint of the day (``model_26500``: 11/12,
        # alt 0.72-0.89), and both 3.0 and 2.0 then drifted within 500-1000 iterations (27000 9/12 at 3.0,
        # 5/12 at 2.0; 27500 3/12 at 3.0) -- so the drift is not the surcharge, it is PPO taking 1e-3
        # steps on a near-plateau policy. The stabiliser is the halved learning rate in
        # ``_tune_finetune_lr``; keep the surcharge at the value the checkpoint was trained with.
        group["valid_step"].weight = 12.0
        group["valid_step"].params["alternation_scale"] = 3.0
    if "foot_heading_penalty" not in group:
        group["foot_heading_penalty"] = RewardTermCfg(
            func=stairs_mdp.foot_heading_penalty,
            weight=-3.0,
            params={"splay": 0.18, "deadband": 0.06, "max_error": 0.35, "asset_cfg": feet_cfg},
        )
    if "hover_penalty" not in group:
        group["hover_penalty"] = RewardTermCfg(
            func=stairs_mdp.hover_penalty,
            weight=-4.0,
            params={"deadband": 0.12, "sole_offset": 0.058, **sensor_params},
        )
    if "stride_symmetry_penalty" not in group:
        group["stride_symmetry_penalty"] = RewardTermCfg(
            func=stairs_mdp.stride_symmetry_penalty,
            weight=-10.0,
            params={"sensor_name": "contact_forces", "asset_cfg": feet_cfg},
        )
    if "arm_symmetry_penalty" not in group:
        group["arm_symmetry_penalty"] = RewardTermCfg(
            func=stairs_mdp.arm_symmetry_penalty,
            weight=-1.0,
            params={"asset_cfg": SceneEntityCfg("robot")},
        )
    if "arm_amplitude_penalty" not in group:
        group["arm_amplitude_penalty"] = RewardTermCfg(
            func=stairs_mdp.arm_amplitude_penalty,
            weight=-4.0,
            params={"deadband": 0.30, "asset_cfg": SceneEntityCfg("robot")},
        )
    # ``arm_swing`` charges ``|q|`` instead of the deviation from the default pose, so the 0.6 rad elbow
    # default was paying -0.17/step with the arms still (measured 2026-11-22). ``arm_amplitude_penalty``
    # replaces it; keeping the term registered (weight 0) preserves the reward dict's order/shape.
    if "arm_swing" in group:
        group["arm_swing"].weight = 0.0
    if "foot_center_lateral" in group:
        group["foot_center_lateral"].weight = -2.5
    # ---- budget rebalance measured with ``scripts/stairs/reward_budget_probe.py`` (2026-11-22) ----
    # Under ``model_20000`` on the new terrain the per-step total was **-0.093**, and a negative total is
    # the classic "die fast" gradient (the earlier PPO collapse ran at -0.854/step). The probe's top
    # terms were: is_alive +0.139, dont_wait -0.086, track_ang +0.056, track_lin +0.043,
    # impact_velocity -0.041, stand_hop -0.037, flight -0.025, lateral -0.027, stride_sym -0.027,
    # arm_sym -0.020. Raising survival and trimming the four largest avoidable penalties puts the total
    # slightly positive while keeping is_alive near 20-25% of the absolute budget.
    for name, weight in (
        ("is_alive", 10.0),
        ("dont_wait", -5.0),
        ("stand_hop", -10.0),
        ("flight_penalty", -8.0),
        ("lateral_velocity_penalty", -6.0),
        ("stride_symmetry_penalty", -6.0),
    ):
        if name in group:
            group[name].weight = weight

    if "stand_still_penalty" not in group:
        group["stand_still_penalty"] = RewardTermCfg(
            func=stairs_mdp.stand_still_penalty,
            weight=-8.0,
            params={"command_name": "base_velocity", "command_eps": 0.05, **sensor_params},
        )
    if "lateral_velocity_penalty" not in group:
        group["lateral_velocity_penalty"] = RewardTermCfg(
            func=stairs_mdp.lateral_velocity_penalty,
            weight=-10.0,
            params={
                "command_name": "base_velocity",
                "deadband": 0.02,
                "lateral_cmd_eps": 0.05,
                "asset_cfg": SceneEntityCfg("robot"),
            },
        )


def _start_at_full_quota(cfg) -> None:
    """Drop the floor-only warm-up: this task *resumes* a policy that already walks.

    ``_apply_stairs_overrides`` installs ``staged_terrain_quota`` with a floor-only stage for the first
    ``INSTINCT_STAIR_WARMUP_STEPS`` (48 000 control steps). That budget was designed for training from
    scratch (v2..v5 all burned their first ~2000 iterations learning to walk while 70% of the envs were
    standing on a stair they could not climb). Here the checkpoint already walks, so the warm-up is pure
    waste and actively harmful: ``staged_terrain_quota`` migrates every *resetting* env to the column
    furthest below the target, so under stage 0 it drags the whole population onto the flat column within
    a few hundred iterations.

    Two units make the bug easy to miss, so both are stated here:

    * ``env.common_step_counter`` counts *control steps* (``mjlab/envs/manager_based_rl_env.py``:447),
      i.e. 24 per iteration -- 48 000 steps is 2 000 iterations, not the 1 500 the old comment claimed;
    * a resumed run restarts the counter at 0, so the warm-up repeats even though the policy is trained.

    Measured on ``logs/instinct_rl/g1_parkour_stairs/2026-11-22_00-23-51`` at iteration 21 559
    (1 559 iterations in, counter 37 416 < 48 000): every environment was still on the flat column, which
    is exactly why the four stair-event rewards (``valid_step``/``stagger_bonus``/
    ``soft_landing_stairs``/``foot_edge_penalty``) logged 0.0000 -- there was no staircase in the batch at
    all, while the same terms do fire once the population is on the 30/35/35 split (64 envs, policy
    ``model_21500``: ``valid_step`` +0.0475, ``stagger_bonus`` +0.0731, ``foot_edge_penalty`` -0.0281 per
    env over 120 steps).

    The quota term is kept as a single stage rather than removed because it still polices the split: an
    env that resets while some column is below its 30/35/35 target is moved there.
    """
    term = cfg.curriculum.get("stair_quota_stage")
    if term is None:  # staged quota disabled by INSTINCT_STAIR_STAGED_QUOTA=0
        return
    term.params["stages"] = ((0.0, (0.30, 0.35, 0.35)),)


def instinct_g1_parkour_stairs_amp_env_cfg(*, play: bool = False, shoe: bool = True):
    """Parkour PPO/AMP task on the SSR stairs terrain (training factory)."""
    cfg = instinct_g1_parkour_amp_final_cfg(play=play, shoe=shoe)
    cfg = _apply_stairs_overrides(cfg, play=play)
    _start_at_full_quota(cfg)
    _replace_motion_reference(cfg)
    _rebalance_rewards_for_ppo(cfg)
    _add_stairs_foothold_rewards(cfg)
    _add_gait_quality_rewards(cfg)
    return cfg


def instinct_g1_parkour_stairs_teleop_play_cfg(*args, **kwargs):
    """Play sandbox: same terrain / reference / rewards as training, Xbox sticks drive the command."""
    kwargs.setdefault("shoe", True)  # play MUST use the training robot model (joint order!)
    cfg = instinct_g1_stairs_teleop_play_cfg(*args, **kwargs)
    _start_at_full_quota(cfg)
    _replace_motion_reference(cfg)
    _rebalance_rewards_for_ppo(cfg)
    _add_stairs_foothold_rewards(cfg)
    _add_gait_quality_rewards(cfg)
    return cfg


def _tune_finetune_lr(cfg) -> None:
    """Halve the PPO learning rate and widen ``desired_kl`` for the fine-tuning phase.

    2026-11-22 11:50: ``model_26500`` was the best of the day (11/12, alt 0.72-0.89) and *both* reward
    settings tried after it drifted away -- 3.0 collapsed to 3/12 by 27500, 2.0 fell to 5/12 by 27000 --
    which is the classic post-plateau oscillation of PPO on a 1e-3 step. The parkour task keeps 1e-3
    because it trains from scratch for 30k iterations; this run only has a few thousand iterations left,
    so cut it to 2e-4 (a fifth of parkour's) and widen ``desired_kl`` to 0.02 (the SSR task's value, after
    measuring that 0.01 pins the adaptive LR to its 1e-5 floor). 5e-4 was tried first and still lost the
    alternation within 500 iterations (27000: 2/12, alt 0.31-0.78 against 26500's 9-11/12, alt 0.52-0.89),
    so this is the polish phase: keep the checkpoint's behaviour, do not explore. Applied on the *instance*
    because a dataclass field override of ``algorithm`` breaks the runner-cfg metaclass.
    """
    cfg.algorithm.learning_rate = 2.0e-4
    cfg.algorithm.desired_kl = 0.02


@dataclass(kw_only=True)
class G1ParkourStairsPPORunnerCfg(G1ParkourPPORunnerCfg):
    """Agent cfg of ``Instinct-Parkour-Target-Amp-Stairs-G1-v0``.

    Everything (policy, algorithm, 24 steps/env, gamma/lambda, adaptive LR) is the parkour task's, so a
    ``model_20000.pt`` checkpoint loads without any shape or hyperparameter mismatch. Only the logging
    destination and the checkpoint cadence differ: the user evaluates every 500 iterations.
    """

    save_interval: int = 500
    """Save every 500 iterations (the parkour task used 5000)."""

    experiment_name: str = "g1_parkour_stairs"
    """Own directory, so the parkour run's checkpoints are never overwritten."""

    max_iterations: int = 30000
    """``runner.learn`` runs this many iterations *in addition to* the resumed iteration count."""



def g1_parkour_stairs_instinct_rl_cfg() -> G1ParkourStairsPPORunnerCfg:
    """Stairs agent cfg: the parkour agent at half the learning rate (see :func:`_tune_finetune_lr`)."""
    cfg = G1ParkourStairsPPORunnerCfg()
    _tune_finetune_lr(cfg)
    return cfg
