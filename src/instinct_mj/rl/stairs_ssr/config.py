"""G1 adaptation of SSR Tables 6, 8 and 9; dimensions are an explicit contract."""

from dataclasses import dataclass, field

from instinct_mj.rl.config import (
    InstinctRlActorCriticCfg,
    InstinctRlOnPolicyRunnerCfg,
    InstinctRlPpoAlgorithmCfg,
)

from .curriculum import BidirectionalCurriculumCfg

PROPRIO_DIM = 96
HISTORY = 8
DEPTH_HW = (36, 36)
ACTION_DIM = 29
LATENT_DIM = 48
ACTOR_DIM = 147
CRITIC_DIM = 399
TERRAIN_X_RANGE = (-0.9, 1.2)
TERRAIN_Y_RANGE = (-0.5, 0.5)
TERRAIN_RESOLUTION = 0.10
TERRAIN_SHAPE = (22, 11)
TERRAIN_DIM = 242
UNIFIED_CRITIC_DIM = 119 + TERRAIN_DIM + 100
AMP_FRAME_DIM = 138  # 13 bodies x (3 pos + 6 ori) + 7 leg bodies x 3 lin vel
AMP_HISTORY = 2      # (s_t, s_t+1) state pair
TERRAINS = ("flat", "stairs_up", "stairs_down")


@dataclass
class SSRConfig:
    learning_rate: float = 5e-4
    epochs: int = 5
    mini_batches: int = 4
    clip: float = 0.2
    gamma: float = 0.99
    gae_lambda: float = 0.95
    entropy_coef: float = 0.005
    value_coef: float = 1.0
    desired_kl: float = 0.03  # 0.01 kept collapsing the adaptive LR to the 1e-5 floor (observed KL 0.013-0.026)
    min_std: float = 0.2
    initial_std: float = 0.6
    max_grad_norm: float = 1.0
    # (task, foothold, style). The style channel was 0.2, which in practice made AMP irrelevant
    # (measured 0.5% of the weighted budget); the user directive (2026-11-17) raises it to 0.5.
    advantage_weights: tuple[float, float, float] = (1.0, 0.25, 0.5)
    amp_frame_dim: int = 138         # 13 bodies x (3 pos + 6 ori) + 7 leg bodies x 3 lin vel
    amp_history: int = 2             # (s_t, s_t+1) state pair, AMP_mjlab style
    amp_num_groups: int = 2          # 0 = flat, 1 = stairs (up and down merged)
    discriminator_replay_size: int = 100_000
    moe_num_experts: int = 2
    base_map_coef: float = 2.0
    foot_map_coef: float = 1.0
    next_proprio_coef: float = 5.0
    velocity_coef: float = 2.0
    vae_kl_coef: float = 1.0
    discriminator_gradient_penalty: float = 20.0
    discriminator_weight_decay: float = 1e-4
    auxiliary_epochs: int = 1
    auxiliary_env_batch: int = 64
    foothold_batch_size: int = 1024
    foothold_replay_size: int = 65536
    contact_horizon: int = 50
    contact_confirm_steps: int = 2
    guidance_min_level: int = 0  # 2026-11-20 17:30 (user request "把提前瞄准的开关全程打开"):
                                 # the airborne branch of the foothold channel (the *predicted* footfall
                                 # support, i.e. "aim before you land") used to be off on level 0 -- and
                                 # that is exactly where the landings are worst: measured on
                                 # v81/model_14500, 25 % of level-0 stair landings have rho > 0.4 versus
                                 # 9.1 % on level 1, where the branch is on. The old value 1 came from v6,
                                 # where switching it to 0 cost the already-learned descent (5000-round
                                 # checkpoint: 8 treads -> 0/4 after 1000 iterations); the cause was fixed
                                 # separately by ``min_travel_up`` and the vertical gate. Reverting is one
                                 # number if the 500-iteration check shows a descent regression. The
                                 # ``guidance_min_labels`` (4096) gate still protects the cold start.
    guidance_min_labels: int = 4096
    foothold_sigma_min: float = 0.01
    foothold_sigma_max: float = 0.5
    support_height_tolerance: float = 0.025
    foothold_reward_variance: float = 0.0625


@dataclass
class G1StairsSSRRunnerCfg(InstinctRlOnPolicyRunnerCfg):
    num_steps_per_env: int = 24
    max_iterations: int = 30000
    save_interval: int = 500
    experiment_name: str = "g1_stairs_ssr"
    policy: InstinctRlActorCriticCfg = field(
        default_factory=lambda: InstinctRlActorCriticCfg(
            class_name="G1SSRActorCritic",
            num_moe_experts=3,
            actor_hidden_dims=(1024, 512, 128),
            critic_hidden_dims=(512, 256, 128),
            moe_gate_hidden_dims=(128,),
            init_noise_std=0.6,
        )
    )
    algorithm: InstinctRlPpoAlgorithmCfg | None = (
        None  # four-optimizer configuration lives in ssr
    )
    ssr: SSRConfig = field(default_factory=SSRConfig)


def agent_cfg():
    return G1StairsSSRRunnerCfg()


@dataclass
class BidirectionalSSRConfig(SSRConfig):
    unified_terrain: bool = False
    gru_hidden_dim: int = 256
    rear_latent_dim: int = 32
    rear_map_shape: tuple[int, int] = (19, 11)
    rear_map_coef: float = 2.0
    backward_map_weight: float = 1.5
    teacher_coef: float = 1.0
    perception_lr_scale: float = 0.1
    auxiliary_env_batch: int = 8
    mini_batches: int = 64
    tbptt_steps: int = 32
    prediction_max_sequences: int = 32
    ppo_max_samples: int = 8192

    def __post_init__(self):
        self.rear_map_shape = tuple(self.rear_map_shape)
        if self.unified_terrain and self.rear_map_shape != TERRAIN_SHAPE:
            raise ValueError(f"Unified training expects terrain map shape {TERRAIN_SHAPE}")
        if any(n <= 0 or n % 2 for n in (self.gru_hidden_dim, self.rear_latent_dim)):
            raise ValueError("Equivariant hidden and rear latent widths must be positive and even")
        if len(self.rear_map_shape) != 2 or min(self.rear_map_shape) < 2:
            raise ValueError("Rear map requires at least two samples per axis")
        if min(self.auxiliary_env_batch, self.tbptt_steps,
               self.prediction_max_sequences, self.ppo_max_samples) < 1:
            raise ValueError("SSR sequence lengths and batch sizes must be positive")

    @property
    def critic_dim(self):
        return UNIFIED_CRITIC_DIM if self.unified_terrain else CRITIC_DIM

    @property
    def prediction_env_batch(self):
        return min(self.auxiliary_env_batch, self.prediction_max_sequences)


@dataclass
class G1BidirectionalSSRRunnerCfg(G1StairsSSRRunnerCfg):
    num_steps_per_env: int = 256
    max_iterations: int = 30000
    experiment_name: str = "g1_stairs_bidirectional_ssr"
    ssr: BidirectionalSSRConfig = field(default_factory=BidirectionalSSRConfig)
    bidirectional_curriculum: BidirectionalCurriculumCfg = field(
        default_factory=BidirectionalCurriculumCfg
    )
    ssr_checkpoint: str | None = None
    ssr_mode: str | None = None
    solver_diagnostics: bool = False
    ppo_rollout_steps: int | None = None
    memory_sequence_length: int = 128
    memory_sequences_per_update: int = 512
    memory_micro_batch: int = 32
    memory_burn_in_steps: int = 16
    memory_update_interval: int | None = None
