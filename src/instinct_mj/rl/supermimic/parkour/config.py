"""Runner config of SuperMimic for the parkour task: the SuperMimic hyperparameters plus the adversarial style reward."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..config import SuperMimicRunnerCfg


@dataclass(kw_only=True)
class ParkourSuperMimicRunnerCfg(SuperMimicRunnerCfg):
    """Hyperparameters of :class:`ParkourSuperMimicRunner`, mixed into the task's agent cfg (flat ``--agent.<field>``).
    The ``style_*`` fields are the ``discriminator_*`` arguments of the task's PPO ``WasabiPPO`` config."""

    buffer_steps: int = 800
    """Replay buffer length in vectorized env steps (default 800; the depth stacks dominate the memory)."""
    command_margin_steps: int = 2
    """Imagination starts need the command (target) to stay for ``horizon + command_margin_steps`` more steps (default 2)."""

    # SSR-inspired training-only contact prediction; existing runs remain unchanged unless enabled.
    foothold_enabled: bool = False
    foothold_batch: int = 2048
    foothold_future_steps: int = 50
    foothold_contact_steps: int = 2
    foothold_lr: float = 7e-4
    # ssr的权重
    foothold_reward_coef: float = 6.0
    foothold_warmup_updates: int = 1000
    foothold_ramp_updates: int = 2000
    foothold_min_level: int = 3
    foothold_max_error_m: float = 0.05
    foothold_sigma_min: float = 0.015
    foothold_sigma_max: float = 0.10
    foothold_height_tolerance: float = 0.025
    foothold_softness: float = 0.005
    foothold_reward_variance: float = 0.0625
    foothold_reward_variance_swing: float = 0.03
    """Kernel variance of the SWING (predicted-landing) branch, ``exp(-rho^2/var)``.

    Sharper than ``foothold_reward_variance`` (0.03 vs 0.0625): with the foot 0.206 m long and a
    0.30 m tread the feasible placement window is only ~9 cm, so a 5 cm placement error must cost
    real reward (rho=0.25 -> q 0.12 instead of 0.37). The stance branch keeps the old variance so
    standing near an edge does not become more expensive."""
    foothold_patch_length: float = 0.20
    foothold_patch_width: float = 0.07
    foothold_patch_resolution: float = 0.025
    foothold_center_x: float = 0.039

    # 前掌支撑：裁掉脚后跟，只要求前掌支撑。人类上窄台阶时脚跟本就悬空，而
    # G1 鞋底 0.206 m 长的全脚掌在 0.20~0.25 m 的踏面上根本没有可行窗口。
    # 该值在【脚底中心】系里给出（中心 = 踝 + foothold_center_x），
    # -0.06 对应踝前 -0.021 m 之后，即保留前 0.15~0.16 m 的脚掌。
    foothold_patch_heel_cut: float = -0.06
    """裁掉脚后跟：只保留 x_local >= 该值的支撑采样点（默认 -0.06，即前掌 0.15 m）。"""

    foothold_lateral_step_deadband: float = 0.05 
    foothold_lateral_step_scale: float = 0.10
    """侧向跨步的尺度 [m]：横向位移 10 cm 记 1 个单位（默认 0.10）。"""
    foothold_lateral_step_coef: float = 0.35
    """侧向跨步惩罚系数（乘在 foothold_reward_coef 之外，默认 0.5）。"""
    
    """G1 collision-sole rectangle and center, not the paper's larger X2 sole."""
    foothold_reward_baseline: float = 1.0
    """Stance branch zero point: 1.0 = a flat planted sole earns nothing (no free lunch)."""
    foothold_reward_baseline_swing: float = 0.3
    """Swing branch zero point: 0.3 keeps a mild penalty for a poorly supported predicted landing."""

    # 落点抬升：支撑度 q 分不清"台阶前的平地"和"踏面"（两者 ρ 都≈0），
    # 于是策略学会"落在台阶前"——不亏还不费劲。这一项直接奖励"落在更高的地形上"，
    # 只与踏面高度有关、与踏面宽度无关；乘 q_swing 避免"往墙顶/箱沿落"刷分。
    foothold_rise_max: float = 0.35
    """单步抬升上限 [m]（约等于 G1 能稳定跨越的最大单级台阶，默认 0.35）。"""
    foothold_rise_coef: float = 2.0
    """抬升奖励系数：落点比脚下高 0.30 m 时约 +0.24（×coef×dt ≈ +0.019/步，默认 0.8）。"""

    # SSR's privileged state also carries one 10 x 5 height map per foot sampled every 2.5 cm; the
    # predictor receives the same per-foot map, extended ahead of the foot because the predicted
    # contact of the current swing lies up to several decimetres in front of the sole.
    foothold_foot_patch_forward: float = 0.30
    """Forward extent [m] of the per-foot terrain patch measured from the sole center (default 0.30)."""
    foothold_foot_patch_backward: float = 0.10
    """Backward extent [m] of the per-foot terrain patch measured from the sole center (default 0.10)."""
    foothold_foot_patch_lateral: float = 0.10
    """Half-width [m] of the per-foot terrain patch (default 0.10)."""
    foothold_foot_patch_resolution: float = 0.025
    """Sampling [m] of the per-foot patch; must be >= ``heightmap_resolution`` (default 0.025)."""
    foothold_foot_velocity: bool = True
    """Feed the per-foot linear velocities in the source yaw frame (SSR's privileged state, default True)."""
    foothold_foot_patch: bool = True
    """Feed the per-foot 2.5 cm terrain map (:meth:`FootholdGuidance.foot_height_patch`, default True)."""
    action_smoothness_coef: float = 0.0
    """Penalty per second on mean squared action second difference; SSR suggests 0.06. Opt-in."""
    resume_dynamics_warmup_iters: int = 500
    """Hold the actor fixed while adapting a migrated legacy constant-friction world model."""

    # ---- adversarial style reward (AMP / WASABI) ----
    style_reward_coef: float = 7.5
    """Style reward per second of simulation time. The discriminator value is unitless, so the reward is
    ``coef * dt * clamp(1 - 0.25(D-1)^2, 0)``: 7.5 x 0.02 == the historical 0.15 per step. This makes AMP
    charge in the same ``weight x term x dt`` units as every physics reward (alignment report §3.4/方案一.5)."""
    """Weight of the style reward added to the per-step task reward (``discriminator_reward_coef``, default 0.25)."""
    style_reward_type: str = "quad"
    """``discriminator_reward_type`` (default "quad")."""
    style_loss_func: str = "MSELoss"
    """``discriminator_loss_func`` (default "MSELoss")."""
    style_gradient_penalty_coef: float = 5.0
    """``discriminator_gradient_penalty_coef`` (default 5.0)."""
    style_weight_decay_coef: float = 3e-4
    """``discriminator_weight_decay_coef`` (default 3e-4)."""
    style_logit_weight_decay_coef: float = 0.04
    """``discriminator_logit_weight_decay_coef`` (default 0.04)."""
    style_discriminator_kwargs: dict = field(default_factory=lambda: {"hidden_sizes": [1024, 512], "nonlinearity": "ReLU"})
    """``discriminator_kwargs`` (default MLP [1024, 512] ReLU)."""
    style_optimizer_kwargs: dict = field(default_factory=lambda: {"lr": 1.0e-4, "betas": [0.9, 0.999]})
    """AdamW kwargs of the discriminator (``discriminator_optimizer_kwargs``)."""
    style_batch: int = 2048
    """Policy / reference windows per discriminator minibatch (default 2048)."""
    style_minibatches: int = 2
    """Discriminator minibatches per iteration (default 2)."""
    style_recent_steps: int = 48
    """Policy windows are drawn from the most recent ``style_recent_steps`` buffered steps (near on-policy, default 48)."""
    style_reference_steps: int = 100
    """Length of the FIFO of the env's ``amp_reference`` windows (vectorized steps, default 100)."""

    # ---- swing clearance (analytic-only process reward, see ParkourMDP.swing_clearance) ----------------
    swing_clearance_coef: float = 2.0
    """Weight of ``swing_clearance`` (analytic-only, no env counterpart). ``0`` disables the term."""

    swing_clearance_delta: float = 0.03
    """Sole clearance above the terrain ahead [m] at which the bonus is 50 % (3 cm ~ toe radius)."""

    swing_clearance_lookahead: float = 0.12
    """How far ahead of the foot the terrain is sampled [m] (roughly half a step)."""

    swing_clearance_tau: float = 0.012
    """Sigmoid width [m]; 0.012 gives a 0.08 -> 0.5 -> 0.92 ramp over -3/+0/+6 cm of clearance."""

    swing_clearance_ref: float = 0.10
    """Step height [m] at which the "there is a step ahead" gate saturates."""

    swing_clearance_sole_offset: float = 0.058
    """Ankle-to-lowest-sole-plane offset [m]. The shoe capsule centre is 4.8 cm below the ankle with a
    radius of 0.8-1.0 cm, so the lowest geometric surface is ~5.8 cm (alignment report §3.6). Using 4.8 cm
    overestimates clearance by ~1 cm, which moves the sigmoid from 0.303 to 0.500 for a true 2 cm clearance."""

    weight_curriculum: dict = field(
        default_factory=lambda: {
            "toe_in_penalty": (-1.0, -5.0, 20000),
        }
    )
    """Per-term reward-weight ramp over the first policy iterations, e.g.
    ``{"toe_in_penalty": (-1.0, -5.0, 20000)}`` = ``name: (init_weight, final_weight, iters)``.

    Our env has no per-environment weight buffers (robolab's ``MultiRewardManager``), so this is the
    iteration-based equivalent of ``modify_rewards_weight``: the weight moves linearly from ``init`` to
    ``final`` over ``iters`` policy iterations starting at ``wm_only_iters``. Both the analytic
    (imagination) weight and the env-side term weight are updated, so the two stay in sync. Weights are
    signed (penalties are negative). Empty dict = use the cfg weights as-is."""
