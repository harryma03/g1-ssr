"""Instinct-RL (PPO) configuration for the G1 stairs task: ``Instinct-stairs-Teleop-PPO-G1-V0``.

This is the PPO counterpart of ``Instinct-stairs-Teleop-SuperMimic-G1-V0``. The environment is the
very same object (terrain geometry, AMP reference mixture, observation groups, domain
randomisation, actuator model, termination set), so the two tasks stay one-to-one comparable; what
changes is only the *optimiser*: ``WasabiPPO`` (clipped PPO + adversarial AMP discriminator) instead
of the SuperMimic world-model + 32-step BPTT.

What is deliberately identical to ``Instinct-Parkour-Target-Amp-G1-v0``
---------------------------------------------------------------------
* the policy network: :class:`MoEPolicyCfg` -- depth Conv2d encoder (output 128) + 4-expert MoE
  actor over [256, 128, 64] + separate critic MLP [256, 128, 64] (imported, not copied, so the two
  tasks cannot drift apart);
* the algorithm: :class:`AmpAlgoCfg` -- ``WasabiPPO`` with the same discriminator
  (MLP [1024, 512], reward coef 0.25, gradient penalty 5.0, AdamW) and the same PPO
  hyperparameters (5 epochs, 4 minibatches, clip 0.2, gamma 0.99, lambda 0.95, adaptive LR with
  ``desired_kl`` 0.01).

What is stairs-specific
-----------------------
* ``num_steps_per_env = 24`` -- PPO's rollout length. SuperMimic used a 32-step *imagination* every
  iteration; PPO instead needs on-policy data, so the equivalent of "32 imagined steps" is paid for
  by a longer rollout and, above all, **many more parallel environments** (no BPTT memory cost):
  run with ``--num-envs 4096`` (or 2048 on a smaller GPU).
* ``max_iterations = 30000`` and ``save_interval = 5000``: the evaluation protocol of this project
  looks at a new checkpoint every 5000 iterations.
* ``experiment_name = "g1_stairs_ppo"`` so the runs land next to the SuperMimic ones without
  colliding.

Rewards: what is *not* here
---------------------------
The SuperMimic task's reward lives in two places: the mjlab env-side ``RewardTermCfg`` list (which
PPO consumes directly) and the analytic mirror in
``instinct_mj.rl.supermimic.parkour.mdp`` (which only the SuperMimic runner uses, to compute the
reward of *imagined* transitions). The PPO variant therefore uses exactly the env-side list -- the
SuperMimic-only analytic machinery (style reward inside the imagination, foothold head, the
imagination-side extras, ``volume_points_penetration`` exclusion) is simply absent, because there is
no imagination. The two SSR/START-inspired foothold terms added on top of the shared env
(``foot_edge_penalty`` and ``foothold_support`` in ``tasks/stairs/mdp/rewards_ppo.py``) are ordinary
env-side rewards and are visible to both algorithms if enabled; they are attached only to the PPO
task's env cfg.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from instinct_mj.rl import InstinctRlOnPolicyRunnerCfg

# Imported on purpose: the PPO stairs task must use the *same* network as the PPO parkour task.
from instinct_mj.tasks.parkour.config.g1.rl_cfg import AmpAlgoCfg, MoEPolicyCfg

# TR-Net (START): the depth encoder is replaced by a terrain-reconstruction block that outputs the
# depth latent concatenated with a reconstructed local heightmap. The class lives in staris-mj and
# is resolved by name through ``ParallelLayer``'s subclass hook, so no installed package is touched.
TRNET_HEIGHTMAP_HW: tuple[int, int] = (17, 33)  # 33 x 17 rays at 5 cm over 1.6 m x 0.8 m
TRNET_LATENT: int = 128


#: ``INSTINCT_STAIR_PPO_NOTRNET=1`` disables TR-Net entirely (A/B ablation);
#: ``INSTINCT_STAIR_PPO_TRNET_AUX_ONLY=1`` keeps the supervised heightmap but does not feed it to the
#: actor (the actor then sees the stock 128-d depth latent).
_NOTRNET = os.environ.get("INSTINCT_STAIR_PPO_NOTRNET", "0") == "1"
_TRNET_AUX_ONLY = os.environ.get("INSTINCT_STAIR_PPO_TRNET_AUX_ONLY", "0") == "1"
TRNET_OUTPUT_SIZE = (
    TRNET_LATENT if _TRNET_AUX_ONLY else TRNET_LATENT + TRNET_HEIGHTMAP_HW[0] * TRNET_HEIGHTMAP_HW[1]
)


def _trnet_encoder_configs() -> dict:
    """Encoder config selecting the TR-Net block for the policy (critic keeps the stock encoder)."""
    return {
        "class_name": "instinct_mj.rl.trnet:StairsTrNetParallelLayer",
        "depth_encoder": {
            "class_name": "TrNetHeadModel",
            "component_names": ["depth_image"],
            "output_size": TRNET_OUTPUT_SIZE,
            "output_shape": (TRNET_OUTPUT_SIZE,),
            "takeout_input_components": True,
            "heightmap_hw": TRNET_HEIGHTMAP_HW,
            "latent": TRNET_LATENT,
            "hidden_sizes": [256, 256],
            "normalize_heightmap": True,
            "feed_heightmap_to_policy": not _TRNET_AUX_ONLY,
        },
    }


@dataclass(kw_only=True)
class TrNetMoEPolicyCfg(MoEPolicyCfg):
    """``MoEPolicyCfg`` whose policy encoder is TR-Net instead of a plain Conv2d depth encoder."""

    init_noise_std: float = 0.60
    """Initial action noise (default 0.35, down from the parkour 1.0).

    With ``init_noise_std=1.0`` the learned ``mean_noise_std`` stayed at ~0.9 and the *deterministic*
    (inference) action was degenerate: training showed walking (``track_lin_vel`` 0.087, ``ep_len`` 240)
    while ``model_2000`` barely moved in evaluation (``dx`` 0.2-0.36 m). At ``0.35`` the opposite
    happened: posture became good (tilt 0.06-0.16) but the policy converged to standing still
    (``dx`` ~0 with a 0.2-0.5 m/s command), i.e. too little exploration to discover a gait.
    ``0.60`` is the compromise tried next.
    """

    encoder_configs: object = field(default_factory=_trnet_encoder_configs)


@dataclass(kw_only=True)
class StairsAmpAlgoCfg(AmpAlgoCfg):
    """``AmpAlgoCfg`` with a smaller entropy bonus (0.002 instead of 0.006)."""

    entropy_coef: float = 0.002


@dataclass(kw_only=True)
class G1StairsPPORunnerCfg(InstinctRlOnPolicyRunnerCfg):
    """PPO agent for ``Instinct-stairs-Teleop-PPO-G1-V0``."""

    num_steps_per_env: int = 24
    """PPO rollout length per environment (default 24, same as the parkour PPO task)."""

    max_iterations: int = 30_000
    """Total iterations (default 30000; each iteration is ``num_envs * num_steps_per_env`` steps)."""

    # 2026-11-19 15:35 user directive: save every 500 iterations (was 5000).
    save_interval: int = 500
    """Checkpoint interval (default 5000, the evaluation granularity of this project)."""

    experiment_name: str = "g1_stairs_ppo"
    """Log directory under ``logs/instinct_rl/<experiment_name>``."""

    resume: bool = False
    """Resume from ``load_run`` / ``load_checkpoint`` (default False)."""

    load_run: str = "^(?!_play$).*"
    """Run-directory pattern used when ``resume`` is set."""

    load_checkpoint: str = "model_.*.pt"
    """Checkpoint pattern used when ``resume`` is set."""

    inference_mode_rollout: bool = False
    """Run the rollout outside ``torch.inference_mode`` (default False for this task).

    ``PPO.act`` is itself ``@torch.no_grad``, so no autograd graph is built either way; but tensors
    produced under ``inference_mode`` cannot be used in a later ``backward``, which the TR-Net
    supervision step needs (it re-runs the depth encoder on the cached depth stack).
    """

    empirical_normalization: bool = False
    """Normalise observations with running statistics (default False, as in the parkour PPO task)."""

    policy: object = field(default_factory=(MoEPolicyCfg if _NOTRNET else TrNetMoEPolicyCfg))
    """``EncoderMoEActorCritic`` with TR-Net: depth -> local heightmap (START) + 4-expert MoE actor."""

    algorithm: object = field(default_factory=StairsAmpAlgoCfg)
    """``WasabiPPO``: clipped PPO + unconditional AMP discriminator (style reward coef 0.25)."""


def g1_stairs_ppo_instinct_rl_cfg() -> G1StairsPPORunnerCfg:
    """Factory used by the task registry."""
    return G1StairsPPORunnerCfg()
