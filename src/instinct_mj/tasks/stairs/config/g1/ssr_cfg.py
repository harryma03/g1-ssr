"""SSR adaptation for the existing three-terrain, 29-action G1 PPO task."""

import os

from mjlab.managers import ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from mjlab.sensor import PinholeCameraPatternCfg

from instinct_mj.rl.stairs_ssr import mdp
from instinct_mj.tasks.stairs.mdp.rewards_ppo import lateral_velocity_penalty
from instinct_mj.tasks.stairs.mdp import rewards_ppo as Q
from instinct_mj.rl.stairs_ssr.camera import Sparse640DepthCamera, Sparse640Pattern
from instinct_mj.rl.stairs_ssr.config import G1StairsSSRRunnerCfg
from instinct_mj.tasks.parkour.mdp.rewards import dont_wait
from instinct_mj.tasks.stairs.mdp.rewards_ppo import dont_wait_climb_aware
from instinct_mj.utils.noise import CropAndResizeCfg

from .g1_stairs_ppo_env_cfg import (
    instinct_g1_stairs_ppo_env_cfg,
    instinct_g1_stairs_ppo_play_env_cfg,
)


def agent_cfg():
    return G1StairsSSRRunnerCfg()


def _apply_barefoot(cfg) -> None:
    """Switch the robot to the bare sole while keeping the shoe model's joint order.

    2026-11-18: the stock bare asset orders the joints hip-first instead of waist-first, so checkpoints
    cannot be transferred. Deriving the bare foot from the *same* shoe MJCF (only the 14 foot collision
    geoms move from -0.048 to -0.025) keeps the joint order identical (verified: matches the v43/v52
    checkpoints) and the sole 2.3 cm higher, i.e. the real robot's foot.
    """
    from instinct_mj.tasks.parkour.config.g1.g1_parkour_target_amp_cfg import (
        _parkour_g1_barefoot_spec,
    )

    robot = cfg.scene.entities["robot"]
    robot.spec_fn = _parkour_g1_barefoot_spec
    robot.collisions = tuple()          # same handling as the shoe path
    # leg volume points follow the sole
    for sensor in cfg.scene.sensors:
        if sensor.name == "leg_volume_points":
            sensor.points_generator.z_min = -0.040
            sensor.points_generator.z_max = 0.0


def env_cfg(play=False):
    cfg = (
        instinct_g1_stairs_ppo_play_env_cfg()
        if play
        else instinct_g1_stairs_ppo_env_cfg()
    )
    _apply_barefoot(cfg)
    cfg.scene.num_envs = 1 if play else 4096
    # ------------------------------------------------------------------------------------------
    # SSR (arXiv 2605.30770v1) Table 6 reward set, coefficients as printed.
    # The previous hand-tuned stack (is_alive / lateral_drift / stand_hop / arm_swing / valid_step /
    # feet_clearance / feet_stride / flight_penalty / dont_wait / heading_* / foot_center_lateral ...)
    # is discarded per the user's instruction: only the paper's terms remain. Group advantage weights
    # w_l = 1.0 / w_f = 0.25 / w_s = 0.2 live in the SSR algorithm, not here.
    # ------------------------------------------------------------------------------------------
    from mjlab.managers import RewardTermCfg
    from instinct_mj.tasks.stairs.mdp import rewards_ssr as P

    feet = SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))
    keys = [
        "track_lin_vel_xy", "track_ang_vel_z", "orientation", "ang_vel_xy", "base_height",
        "action_rate", "action_smoothness", "dof_velocity", "dof_torque", "dof_deviation",
        "dof_pos_limits", "dof_vel_limits", "dof_torque_limits", "stand_still",
        "single_support", "impact_velocity", "contact_slippage", "feet_air_time",
        "feet_stumble", "feet_lateral_distance",
    ]
    group = {k: cfg.rewards["rewards"][k] for k in keys if k in cfg.rewards["rewards"]}
    cfg.rewards["rewards"] = group

    def put(name, func, weight, params):
        group[name] = RewardTermCfg(func=func, weight=weight, params=params)

    put("track_lin_vel_xy", P.track_lin_vel_xy, 1.0, {"command_name": "base_velocity"})
    # 2026-11-19 20:20 (user request): SIGMA_V 0.25 -> 0.10 (rewards_ssr.py:36) plus this linear
    # companion. The Gaussian alone, with a 1/e tolerance of 0.32 m/s, has no usable gradient at the
    # measured error (0.245-0.275 m/s flat, more on stairs) -- and 0.10 alone was tried on
    # 2026-11-17 and made three from-scratch runs collapse to "stand still". The relative shortfall
    # term has a constant positive slope w/cmd_x below the command and exactly 0 above it, so it
    # cannot reward overspeed, and it is NaN-safe (denominator floored at command_eps, gated above).
    put("track_lin_shortfall", P.track_lin_shortfall, -0.5, {"command_name": "base_velocity", "command_eps": 0.10})
    put("track_ang_vel_z", P.track_ang_vel_z, 0.8, {"command_name": "base_velocity"})
    put("orientation", P.orientation, 0.5, {})
    put("ang_vel_xy", P.ang_vel_xy, 0.25, {})
    # P6 (2026-11-20 14:45): 0.710 -> 0.800. The 0.710 value was circular: it was back-solved from the
    # height the *crouched* policy happened to reach, so the term ended up asking for the crouch it had
    # already produced. Forward kinematics on the training MJCF (g1_29dof_torsoBase_popsicle_with_shoe,
    # default joint pose) puts the pelvis 0.872 m above the sole; measured in training the policy walked
    # at 0.756 m with the knee at 62 deg (default 38.3 deg). With sigma_h = 0.01 the kernel at h = 0.756
    # was worth 0.79 of its max for target 0.710 and only 0.07 for the natural 0.872, i.e. every cm of
    # extra height cost 0.029 raw/frame while the only counter-pressure (dof_deviation) charges ~1/6 of
    # that -- a net 6:1 incentive to squat, which is what bowed the legs.
    # 0.800 leaves a 7.2 cm margin below the natural stance (knee ~66 deg), so "standing taller" is paid
    # instead of punished while keeping a normal flexion budget for landings. See docs/STAIRS_PPO.md
    # "base_height 把机器人压成蹲姿 (14:39)".
    put("base_height", P.base_height, 0.4, {"target_height": 0.800})
    put("action_rate", P.action_rate, -0.12, {})
    put("action_smoothness", P.action_smoothness, -0.06, {})
    put("dof_velocity", P.dof_velocity, -0.96, {})
    put("dof_torque", P.dof_torque, -0.6, {})
    put("dof_deviation", P.dof_deviation, -1.8, {})
    put("dof_pos_limits", P.dof_pos_limits, -1.5, {})
    put("dof_vel_limits", P.dof_vel_limits, -6.0, {})
    put("dof_torque_limits", P.dof_torque_limits, -6.0, {})
    put("stand_still", P.stand_still, -0.12, {"command_name": "base_velocity"})
    # P1 (2026-11-19 14:15): stairs_scale=0 removes the paper term from the stair columns, where
    # ``single_support_stairs`` (0.8) already pays for the same behaviour. Double payment reached 1.0 raw
    # (~57% of task) and taught "march in place"; at zero command the paper term was also a gradient-free
    # +0.004/step. Flat behaviour is unchanged.
    put("single_support", P.single_support, 0.2, {"command_name": "base_velocity", "stairs_scale": 0.0})
    # S3 (2026-11-19 14:45): -1.3 -> -0.6 together with TARGET_AIR_TIME 0.35 -> 0.45. Both terms were
    # actively shortening the step (a long low step is what a 26 cm tread needs); the vertical-impact
    # penalty is now a gentle preference instead of a prohibition.
    put("impact_velocity", P.impact_velocity, -0.6, {"asset_cfg": feet})
    put("contact_slippage", P.contact_slippage, -0.2, {"asset_cfg": feet})
    # 2026-11-19 11:50 balance (user request): the three terms now form a consistent triple.
    #   feet_air_time  -1.0  charged EVERY step while a foot exceeds 0.35 s air (the old form charged only
    #                         on landing, so a permanently dangling foot paid nothing).
    #   single_support  0.8  paid only while exactly one foot is in contact AND the airborne foot is inside
    #                         the 0.35 s window -> hanging a leg earns 0 instead of the full bonus.
    #   impact_velocity -1.3 unchanged: hard landings still penalised, and shorter swings lower the impact.
    # Magnitudes at the measured state (task ~0.035): a 0.5 s hang costs 1.0*(0.5-0.35)=0.15 raw =
    # 0.003/step (8.6% of task); normal single support earns 0.8*0.02 = 0.016/step when it fires.
    put("feet_air_time", P.feet_air_time_penalty, -1.0, {})
    put("feet_stumble", P.feet_stumble, -2.0, {})
    # RESTORED 2026-11-20 12:05 (user directive: "补充回昨天的双脚间距奖励函数并且优化为躯干系y
    # 双脚间距设置为28"). Paper term, 0.08 * exp(min(d_y - 0.28, 0) / 0.03), now measuring ``d_y`` in the
    # TORSO frame (the deleted version compared world-frame y, so yaw mixed the fore-aft stride into the
    # lateral distance) and gated on a forward command (the deleted version paid at cmd = 0). Target
    # raised 0.22 -> 0.28 m and the ``single_support_stairs`` lateral gate needs the swing foot to land on
    # the opposite side of the stance foot: together they rule out the tightrope gait measured on
    # v79/model_12500 (51 % of single-support frames with the swing foot INSIDE, median -0.082 m).
    # 2026-11-21 22:30: kernel swapped from exp(min(d-0.28,0)/0.03) to a linear ramp 0.18->0.28 m and the
    # weight raised 0.08 -> 0.3 (see the term docstring / docs/STAIRS_PPO.md "走钢丝审计"): the exp kernel
    # paid 0.0017/step at the 14-16 cm stance the policy actually walks and had a dead gradient there.
    put(
        "feet_lateral_distance",
        P.feet_lateral_distance,
        0.3,
        {"min_distance": 0.28, "near_distance": 0.18, "asset_cfg": feet},
    )
    # NOT in the paper (2026-11-19 22:30, user request "补充swingback奖励函数"): penalise the airborne
    # foot drifting backwards. Measured on v76/model_8500: 34 % of airborne time at -0.60..-0.78 m/s,
    # and the phase-split accounting says the trailing phase earned 2.51 raw/step vs 2.67 leading --
    # every body-level term pays regardless of where the foot is, and ``stride_length`` only settles the
    # NET displacement at touchdown, so "back 5 cm then forward 30 cm" scored full marks.
    put("swing_back_penalty", P.swing_back_penalty, -0.3, {"asset_cfg": feet})
    # NOT in the paper (2026-11-19 22:30, user request "奖励落脚 z 向速度较小 + 必须是落在台面上"): pay a
    # soft touchdown instead of a stomp. Event-based (contact rising edge), sampled one frame BEFORE the
    # contact so the solver has not already zeroed the vertical speed; only counts when the swing was a
    # real step (air >= 0.12 s, travel >= 0.06 m, scaled by travel / 0.16 m) so 碎步/微步 cannot farm it,
    # and only when the sole actually sits within 5 cm of the ground/tread height under it.
    put("foot_landing_soft", P.foot_landing_soft, 2.5, {"command_name": "base_velocity", "vz_ref": 0.50, "asset_cfg": feet})
    # NOT in the paper (see docs/STAIRS_PPO.md, 2026-11-17): a linear forward-progress term to break the
    # "stand still" attractor that the Gaussian velocity kernel could not escape in six from-scratch runs.
    put("forward_progress", P.forward_progress, 0.5, {"command_name": "base_velocity"})
    # NOT in the paper: bounded reward for a *confirmed new-tread contact* plus an alternation bonus.
    # Audit 2026-11-17 11:00 (v33/model_1000): the robot descends 8 treads and walks 1.8-2.2 m on flat
    # but cannot climb a single 6 cm riser (up dx 0.92 then stops at the riser). A per-term split by
    # terrain shows no penalty is disproportionately large on stairs (every term is within 10% of the
    # flat value), so this is a *missing positive signal*, not an over-penalty: the paper's foothold
    # channel is saturated (rho ~= 0.025 -> rf ~= 0.998) so it cannot teach "aim at the NEXT tread",
    # and `single_support` is actually lowest on up-stairs (0.088 vs 0.116 flat) because the robot
    # shuffles on both feet. This term is the user's rubric 1.1 (foot1->step1, foot2->step2, ...)
    # expressed as an event reward; 8.0 is the value that bounded it at 0.24/step in the PPO runs.
    # upward_only=True (2026-11-17): the symmetric version let the policy farm the easy direction
    # (v34@2000: down 10 treads, up 1 tread), so only stepping UP onto a higher tread pays now.
    # NOT in the paper: linear tilt penalty (see rewards_ssr.tilt_linear). The paper's Gaussian
    # orientation kernel saturates to ~0 beyond 15 deg, and the measured policy parks at -15.7 deg.
    put("tilt_linear", P.tilt_linear, -1.0, {"asset_cfg": SceneEntityCfg("robot")})
    # 8.0 -> 12.0 (2026-11-17 22:45): v42@2000 finally reaches 5 treads on the up column but `alt` is
    # only 0.29-0.31, i.e. both feet stamp the same tread instead of alternating. Raising the price of
    # a confirmed upward tread change (with the alternation bonus already inside the term) is the
    # single-variable next step toward rubric 1.1.
    # valid_step (event) replaced by the continuous cross_step term on 2026-11-18: the event form only
    # paid when a foot landed a full tread above the other foot, i.e. exactly the behaviour it was meant
    # to teach, so it stayed silent (4.1% of landings) and the policy learned a both-feet-per-tread hop.
    # Mode-B gait (user directive 2026-11-18: "I need mode B, not mode A"):
    #   cross_step      -- pays |h_L - h_R| / riser, maxed by one foot per tread
    #   same_tread      -- punishes both feet on the same tread while moving (the mode-A signature)
    # Zero-command stillness (user directive 2026-11-18): linear joint velocity / acceleration
    # penalties that only act when ||cmd|| <= 0.05. Measured standing jitter costs the paper's
    # dof_velocity only -6e-6/step (normalised by 32 rad/s), so a dedicated linear pair is needed.
    # Zero-command base creep (2026-11-18): the Gaussian track_lin_vel_xy is flat near zero, so a 5 cm/s
    # creep cost 2e-4/step and the 2 s drift stayed at 9.2 cm. A linear penalty keeps a gradient at the
    # origin. alpha = 4 gives -0.004/step at 5 cm/s and -0.008/step at the measured 9 cm/s creep.
    # Zero-command creep, DEVIATION form (user's "方案 A", re-added 2026-11-18 22:20 after the 19:20
    # attribution run). The raw-speed form at a 0.05 gate cost the stairs 5/8 -> 0/8 because the stairs
    # command law samples v_fwd ~ U(0, 1.2) and the term punished slow-but-legitimate climbing.
    # Now: -2 * ||v_b,xy - v_cmd_xy|| (+ yaw) only when ||cmd|| <= 0.02, so a commanded 0.03 m/s is free
    # to track and only uncommanded motion at a true zero command is charged.
    # Foot-order alternation (rubric 1.1). The staircase rewards could not express this: v65 climbs 9-14
    # treads but `alt` stays at 0.45-0.67 because the robot lands the same foot twice in a row.
    # REMOVED 2026-11-19 06:15. At 0.5 the term carried 1.6% of the task reward and did nothing; at 4.0 the
    # policy found an exploit instead of alternating: one trial logged **48 right-foot landings vs 2 left**
    # (alt 0.06), i.e. it hopped on one leg while the reward's "both feet land together" case was scored as
    # ambiguous. Alternation must come from the TERRAIN (tread depth), not from a landing-order reward.
    # put("alternating_step", P.alternating_step, 4.0, {"sensor_name": "contact_forces", "contact_threshold": 1.0})
    # Single-support state (rubric 1.1, 2026-11-19 07:30): the robot climbs 9-14 treads but spends long
    # double-support stretches on the same tread. Event-based terms were exploited twice (park one foot
    # higher / hop on one leg), so this is a per-step state that a hop cannot satisfy either.
    # Weight 0.3 -> 0.8 (2026-11-19 09:45): at 0.3 the term measured 0.00195/step (4.9% of task) and the
    # evaluation alternation moved from 0.42-0.62 to a mixed 0.23-0.93 -- direction is right but noisy, so
    # the pressure is raised. It stays a state term, so hopping/standing still cannot satisfy it.
    # 2026-11-19 20:20 (user request): clearance gate on the airborne foot (min_lift 0.06 m, measured
    # against the foot's own last ground position). v75/model_8000 was collecting 0.70 raw/step here
    # while skimming 3.2 cm above the tread; real swings lift 12.6-16.8 cm. ``asset_cfg`` must be passed
    # explicitly (see the stride_length note below).
    # 2026-11-20 12:05 (user request "补充两个门 抑制走钢丝步 及其滞空"): air-time bell (A) + lateral
    # ownership (B). A: payment peaks at a normal swing duration (flat 0.28 s, stairs 0.40 s, sigma
    # 0.10 s) instead of being a flat per-frame rate up to a 0.45 s cliff -- the flat rate is what made
    # 45.7 % of the flat swings exceed 0.35 s. B: the two feet must straddle the body midline
    # (order-independent: opposite sides + >= 4 cm apart), which forbids the swing foot from passing
    # inside the stance foot (measured median -0.082 m on v79/model_12500). WALKING ON STAIRS ONLY
    # means both gates are inactive on flat ground, where ``single_support`` covers the same state.
    put("single_support_stairs", P.single_support_stairs, 0.8, {"sensor_name": "contact_forces", "contact_threshold": 1.0, "command_name": "base_velocity", "min_lift": 0.06, "air_target_flat": 0.28, "air_target_stairs": 0.40, "air_sigma": 0.10, "min_lateral": 0.04, "asset_cfg": SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))})
    # P4 (2026-11-19 14:15): flat_only -> False. The term is the DEVIATION form with a continuous 0.08 gate,
    # so it only charges motion that departs from the command: zero command on a stair landing is now
    # shaped too (previously the stair columns had no base-velocity stillness term at all), while climbing
    # at 0.3-0.7 m/s is untouched (gate = 0).
    # S1 (2026-11-19 14:45): fore-aft step length, gated by (cmd>0.05, v_x>0.10, single support with
    # air<=0.45). Measured stride was 1.2 cm vs 15-25 cm in the AMP clips; nothing in the reward set
    # covered fore-aft stride, while every joint-amplitude term penalised long steps.
    # 2026-11-19 20:20 (user request): static separation |x_L - x_R| -> SWING-FOOT TRAVEL
    # (x_land - x_liftoff, body frame). The static form was satisfied by holding a 21.5 cm stance while
    # dragging the swing foot 3.2 cm above the ground; target (0.25), weight (0.5) and the ramp are
    # unchanged, and a 4 cm clearance gate is added so a dragged foot cannot pay.
    # NOTE: ``asset_cfg`` must be passed explicitly. A ``SceneEntityCfg`` that only lives in the function
    # signature is never resolved by the manager, so ``body_ids`` stays ``slice(None)`` and the term then
    # measures the distance between two arbitrary bodies (audit 2026-11-19 15:00: the reward was 0.0 even
    # with every gate satisfied).
    put("stride_length", P.stride_length, 0.5, {"command_name": "base_velocity", "target": 0.25, "stairs_target": 0.20, "down_target": 0.25, "max_air": 0.45, "min_lift": 0.04, "asset_cfg": SceneEntityCfg("robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))})
    # 2026-11-20 17:30 (user request "把断崖改成斜坡"): the SSR foothold channel scores
    # exp(-(sum_f rho_f)^2/0.0625), which is 0.53 at 80 % sole support and 0.018 at 50 % -- measured on
    # v81/model_14500, 25 % of the level-0 stair landings sit in that dead zone (rho > 0.4) where the
    # kernel carries no gradient. This term pays the support fraction LINEARLY instead: 25/50 points ->
    # 0.5, 40/50 -> 0.8. Same 50-point/2.5 cm geometry (``TerrainGeometry.deficiency``), contact-masked,
    # stairs-only, forward-command-gated. Weight 0.25 -> up to 0.25 raw/step = 0.005/step, i.e. 10 % of
    # the task budget: a shaping ramp, not a hard constraint (the channel still owns "clean landing").
    # v2 (2026-11-20 19:45): paid once per landing instead of every contact frame, weight 0.25 -> 0.5.
    # The per-frame form made contact frames an income stream (chatter + double support both paid) and
    # the 16-trial stairs eval dropped 13/16 -> 9/16 in 500 iterations, with ``alt`` collapsing on the
    # level-1 column (0.63-0.79 -> 0.14-0.51) even though the landing support itself improved. A landing
    # event pays 0.5 raw once, i.e. ~0.02 raw/frame amortised -- the same order as the old per-frame
    # 0.08-0.11 raw, but only for real touchdowns (air >= 0.08 s).
    put("support_fraction", P.support_fraction, 0.5, {"command_name": "base_velocity", "tolerance": 0.025, "min_air": 0.08, "stairs_only": True})
    put("hold_velocity", P.hold_velocity, -2.0, {"command_name": "base_velocity", "fade": 0.08, "yaw_weight": 0.5, "flat_only": False})
    # Analysis section 5 point 3: the reward had no position term at all, so the measured 10 cm / 2 s
    # creep was invisible. Reference follows the robot while it is commanded to move and freezes when the
    # command drops to zero, so this charges "wandering after being asked to stop" (0.10 m -> -0.003/step,
    # saturating at 0.30 m). Inactive above 0.08 m/s -> stairs/flat walking carry no cost.
    put("still_displacement", P.still_displacement, -1.5, {"command_name": "base_velocity", "fade": 0.08, "max_disp": 0.30})
    # 2026-11-19 12:10 (analysis section 5): the hard ``eps`` gate is replaced by the continuous
    # ``fade`` gate and the velocities/accelerations are low-pass filtered; weights unchanged.
    put("dof_vel_still", P.dof_vel_still, -0.6, {"command_name": "base_velocity", "fade": 0.08, "ref": 1.0})
    put("dof_acc_still", P.dof_acc_still, -0.3, {"command_name": "base_velocity", "fade": 0.08, "ref": 20.0})
    # ROLLED BACK 2026-11-18 15:40: the B-mode pair destroyed the stair gait. With cross_step 1.0 +
    # same_tread -0.5 (v48) the stairs dropped 7/8 -> 5/8, and with cross_step 1.5 + riser 0.096 (v49)
    # they collapsed to 0/8 with legasym 0.45-1.03 (the robot parked one foot on a higher tread instead
    # of alternating). The B-mode route must therefore come from the TERRAIN (tread depth 0.30 -> 0.24 m)
    # rather than from a stance reward, so both terms are disabled.
    # put("cross_step", P.cross_step, 0.0, {"command_name": "base_velocity", "riser": 0.096})
    # put("same_tread", P.same_tread_penalty, 0.0, {"command_name": "base_velocity", "rise": 0.096})

    # keep ``record_stair_start_z``: the curriculum's vertical gate and ``climb_progress`` both need
    # the root height recorded at spawn (audit 2026-11-15 §6.2/§6.3). It now resets only the envs
    # that actually reset.
    # Keep ``mirror_leg_start``: the 1500-iteration evaluation showed a right-leg-dominant gait
    # (flat: landings L16/R36 and L12/R42, ``alt`` 0.42-0.49) under the paper reward set, which has no
    # explicit leg-symmetry term. Half of the resets now start from the mirrored leg pose so the policy
    # must be able to lead with either foot. This does NOT change any paper coefficient -- it only
    # randomises the initial state.
    if "mirror_leg_start" not in cfg.events:
        from mjlab.managers import EventTermCfg
        from instinct_mj.tasks.stairs.mdp import events as stairs_events
        cfg.events["mirror_leg_start"] = EventTermCfg(
            func=stairs_events.mirror_leg_start,
            mode="reset",
            params={"probability": 0.5},
        )
    # SSR single-stage mixture, three independent terrain difficulty curricula.
    cfg.curriculum.pop("stair_quota_stage", None)
    cfg.scene.sensors = tuple(
        s for s in cfg.scene.sensors if s.name != "heightmap_scanner"
    )
    camera = next(s for s in cfg.scene.sensors if s.name == "camera")
    old_noise = {
        k: v for k, v in camera.noise_pipeline.items() if k != "crop_and_resize"
    }
    if os.environ.get("INSTINCT_SSR_FULL_DEPTH", "0") == "1":
        camera.pattern = PinholeCameraPatternCfg(width=640, height=360, fovy=58.29)
        preprocessing = {
            "downsample": CropAndResizeCfg(resize_shape=(36, 64)),
            "center_crop": CropAndResizeCfg(crop_region=(0, 0, 14, 14)),
        }
    else:
        camera.class_type = Sparse640DepthCamera
        camera.pattern = Sparse640Pattern(width=640, height=360, fovy=58.29)
        preprocessing = {
            "raw_bilinear_reduction": CropAndResizeCfg(resize_shape=(36, 36))
        }
    camera.noise_pipeline = {**preprocessing, **old_noise}
    camera.data_histories = {}  # recurrent memory replaces the old eight-image stack
    camera.ray_alignment = "base"
    camera.offset.pos = (camera.offset.pos[0], 0.0, camera.offset.pos[2])
    camera.offset.rot = (0.91354546, 0.0, 0.40673664, 0.0)
    camera.mesh_prim_paths = []  # vision includes the robot; privileged maps use terrain only
    cfg.observations = {
        "policy": ObservationGroupCfg(
            terms={
                "proprio_history": ObservationTermCfg(
                    func=mdp.proprio, params={"noise": not play}, history_length=8
                ),
                # AUDIT FIX (2026-11-19 12:25): the camera-mismatch model must apply in TRAINING only. It used to be
                # unconditional, so ``play_ssr.py`` (which never sets ``_ssr_dr_scale``) ran with the full
                # depth scale/bias/shift, adding noise to exactly the deployment check the play script exists
                # for. Eval was already clean via eval_stairs.py; play now is too.
                "depth": ObservationTermCfg(func=mdp.depth, params={"robust": not play}),
            },
            concatenate_terms=False,
            # P0 sim2real (2026-11-18): without this the actor never sees encoder / IMU noise or the
            # joint-velocity estimation lag, and the policy is brittle on the real robot. The term's own
            # ``noise`` flag must also be set (both are needed: the flag scales, corruption gates it).
            enable_corruption=not play,
        ),
        "critic": ObservationGroupCfg(
            terms={"state": ObservationTermCfg(func=mdp.privileged)},
            concatenate_terms=False,
        ),
        # AMP feature = AMP_mjlab-style body state, stacked over TWO frames == the (s_t, s_t+1) pair.
        "amp_policy": ObservationGroupCfg(
            terms={"motion": ObservationTermCfg(func=mdp.amp_body_frame, history_length=2)},
            concatenate_terms=False,
        ),
        "amp_reference": ObservationGroupCfg(
            terms={
                "motion": ObservationTermCfg(
                    func=mdp.amp_body_frame, params={"reference": True}, history_length=2
                )
            },
            concatenate_terms=False,
        ),
        "amp_valid": ObservationGroupCfg(
            terms={"valid": ObservationTermCfg(func=mdp.amp_history_valid)},
            concatenate_terms=False,
        ),
    }
    return cfg


def play_env_cfg():
    return env_cfg(play=True)
