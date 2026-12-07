"""SSR perception, map/dynamics decoders, three-expert actor and three critics."""

import torch
from torch import nn
from torch.distributions import Normal

from .symmetry import (
    EquivariantConv,
    EquivariantGRU,
    EquivariantLinear,
    equivariant_mlp,
    paired_concat,
)


def mlp(ni, hidden, no, activation=nn.ELU):
    layers = []
    for n in hidden:
        layers.extend((nn.Linear(ni, n), activation()))
        ni = n
    return nn.Sequential(*layers, nn.Linear(ni, no))


class Perception(nn.Module):
    def __init__(self, mirror, hidden_dim=256, rear_dim=0, rear_shape=(19, 11), unified_terrain=False):
        super().__init__()
        pi = torch.cat([mirror.proprio_index + k * 96 for k in range(8)])
        ps = mirror.proprio_sign.repeat(8)
        self.proprio = equivariant_mlp(768, (512, 256, 128), 128, pi, ps)
        # 36 -> 8 -> 3 -> 1. No asymmetric padding: horizontal equivariance is exact.
        self.depth = nn.Sequential(
            EquivariantConv(1, 32, 8, 4, lift=True),
            nn.ELU(),
            EquivariantConv(32, 64, 4, 2),
            nn.ELU(),
            EquivariantConv(64, 128, 3, 2),
            nn.ELU(),
            nn.Flatten(),
        )
        self.hidden_dim = hidden_dim
        self.unified_terrain = unified_terrain
        self.gru = EquivariantGRU(hidden_dim, input_size=256)
        self.fusion = equivariant_mlp(hidden_dim, (512, 256, 128), 48)
        if rear_dim:
            self.rear_head = EquivariantLinear(hidden_dim, rear_dim)
            rear_index = torch.arange(rear_shape[0] * rear_shape[1]).reshape(rear_shape)
            self.rear_decoder = equivariant_mlp(
                rear_dim + (16 if unified_terrain else 0), (128, 256), rear_index.numel(),
                output_index=rear_index.flip(-1).flatten(),
            )
        self.foot_head = EquivariantLinear(48, 16)
        self.base_head = EquivariantLinear(48, 16)
        self.mean_head = EquivariantLinear(48, 16)
        self.logvar_head = EquivariantLinear(48, 16)
        self.estimator = equivariant_mlp(
            768,
            (512, 256, 128),
            3,
            pi,
            ps,
            torch.arange(3),
            torch.tensor([1.0, -1.0, 1.0]),
        )
        hb = torch.arange(180).reshape(18, 10).flip(-1).flatten()
        hf = torch.arange(100).reshape(2, 10, 5).flip((0, 2)).flatten()
        if not unified_terrain:
            self.base_decoder = equivariant_mlp(16, (128, 256), 180, output_index=hb)
        self.foot_decoder = equivariant_mlp(16, (128, 256), 100, output_index=hf)
        self.next_decoder = equivariant_mlp(
            16,
            (128, 256),
            96,
            output_index=mirror.proprio_index,
            output_sign=mirror.proprio_sign,
        )

    def decode_terrain(self, hidden):
        terrain = self.rear_head(hidden)
        if self.unified_terrain:
            base = self.base_head(self.fusion(hidden))
            terrain = paired_concat(base, terrain)
        return self.rear_decoder(terrain)

    def _encode(self, history, depth):
        return paired_concat(self.proprio(history.flatten(-2)), self.depth(depth))

    def _predict(self, history, hidden, *, predict_logvar=True):
        fused = self.fusion(hidden)
        zf, zb, mu = self.foot_head(fused), self.base_head(fused), self.mean_head(fused)
        logvar = self.logvar_head(fused).clamp(-8, 4) if predict_logvar else None
        velocity = self.estimator(history.flatten(-2))
        return torch.cat((zf, zb, mu), -1), velocity, logvar

    def forward(self, history, depth, hidden, *, predict_logvar=True):
        h = self.gru(self._encode(history, depth), hidden)
        z, velocity, logvar = self._predict(history, h, predict_logvar=predict_logvar)
        return z, velocity, h, logvar

    def forward_sequence(self, history, depth, hidden, reset_before):
        """Batch feed-forward layers over a TBPTT window, preserving GRU order."""
        states = self.recurrent_sequence(history, depth, hidden, reset_before)
        z, velocity, logvar = self._predict(history, states)
        return z, velocity, states, logvar

    def recurrent_sequence(self, history, depth, hidden, reset_before):
        t, n = history.shape[:2]
        features = self._encode(history.flatten(0, 1), depth.flatten(0, 1)).unflatten(0, (t, n))
        if self.unified_terrain:
            return self.gru.forward_sequence(features, hidden, reset_before)
        states = []
        for inputs, reset in zip(features.unbind(), reset_before.unbind()):
            hidden = self.gru(inputs, hidden.masked_fill(reset[:, None], 0))
            states.append(hidden)
        return torch.stack(states)

    def prediction_loss(self, latent, logvar, velocity, target, cfg):
        zf, zb, mu = latent.split(16, -1)
        zp = mu + torch.randn_like(mu) * torch.exp(logvar * 0.5)

        def masked_mse(pred, gt, mask):
            error = (pred - gt).square() * mask
            return error.sum() / mask.sum().clamp_min(1)

        losses = {
            "foot_map": masked_mse(
                self.foot_decoder(zf), target["hf"], target["hf_valid"]
            ),
            "next_proprio": masked_mse(
                self.next_decoder(zp),
                target["next_proprio"],
                target["next_valid"][..., None].expand_as(target["next_proprio"]),
            ),
            "velocity": (velocity - target["velocity"]).square().mean(),
            "vae_kl": 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean(),
        }
        if not self.unified_terrain:
            losses["base_map"] = masked_mse(self.base_decoder(zb), target["hb"], target["hb_valid"])
        total = (
            cfg.base_map_coef * losses.get("base_map", 0)
            + cfg.foot_map_coef * losses["foot_map"]
            + cfg.next_proprio_coef * losses["next_proprio"]
            + cfg.velocity_coef * losses["velocity"]
            + cfg.vae_kl_coef * losses["vae_kl"]
        )
        return total, losses


class ActorCritic(nn.Module):
    def __init__(self, initial_std=0.6, num_experts: int = 2, rear_dim=0, critic_dim=399, unified_terrain=False):
        super().__init__()
        # 2 experts (user directive 2026-11-17; the paper's Table 8 uses 5). Fewer experts mean the
        # gate has to commit earlier instead of leaving one expert with ~63% of the weight.
        actor_dim = 147 + rear_dim if unified_terrain else 147
        self.unified_terrain = unified_terrain
        self.experts = nn.ModuleList(
            [mlp(actor_dim, (1024, 512, 128), 29) for _ in range(num_experts)]
        )
        self.gate = mlp(actor_dim, (128,), num_experts)
        self.critics = nn.ModuleList([mlp(critic_dim, (512, 256, 128), 1) for _ in range(3)])
        self.log_std = nn.Parameter(
            torch.full((29,), float(torch.tensor(initial_std).log()))
        )
        if rear_dim and not unified_terrain:
            self.residual = mlp(147 + rear_dim, (256, 128), 29)
            nn.init.zeros_(self.residual[-1].weight)
            nn.init.zeros_(self.residual[-1].bias)

    def forward(self, x):
        if self.unified_terrain:
            return self.forward_original(x)
        original = x[..., :147]
        mean = self.forward_original(original)
        if hasattr(self, "residual"):
            gate = (-original[..., 6:7] / 0.15).clamp(0, 1)
            mean = mean + gate * self.residual(x)
        return mean

    def forward_original(self, x):
        weights = self.gate(x).softmax(-1)
        means = torch.stack([expert(x) for expert in self.experts], -2)
        return (means * weights[..., None]).sum(-2)

    def distribution(self, x):
        return Normal(self(x), self.log_std.exp())

    def value(self, state):
        return torch.cat([v(state) for v in self.critics], -1)


class FootholdModel(nn.Module):
    def __init__(self, sigma_min=0.01, sigma_max=0.5, critic_dim=399):
        super().__init__()
        self.net = mlp(critic_dim + 29, (256, 128), 6)
        self.sigma_min, self.sigma_max = sigma_min, sigma_max

    def forward(self, state, action):
        out = self.net(torch.cat((state, action), -1)).reshape(-1, 2, 3)
        # Mean in the query-time root-yaw frame; one isotropic std per foot.
        mean = out[..., :2]
        sigma = (
            self.sigma_min + (self.sigma_max - self.sigma_min) * out[..., 2].sigmoid()
        )
        return mean, sigma

    def nll(self, state, action, foot, target):
        mean, sigma = self(state, action)
        rows = torch.arange(len(state), device=state.device)
        m, s = mean[rows, foot], sigma[rows, foot]
        return (((target - m).square().sum(-1) / (2 * s.square())) + 2 * s.log()).mean()


class MultiDiscriminator(nn.Module):
    """Terrain-grouped motion prior: one MLP head per discriminator group.

    Input is the concatenated ``(s_t, s_t+1)`` AMP state pair (``input_dim`` = 2 x frame dim).
    Fake samples are kept in a per-group FIFO replay buffer (:meth:`push_replay`), so each head is
    trained on a mixture of current and past policy samples. Training on the newest rollout only makes
    the head overfit the current policy -- it then separates real from fake perfectly (D(fake) -> -1)
    and the style reward collapses (measured 0.047 raw on the stairs-down column, i.e. 0.5% of the
    weighted advantage budget).
    """

    def __init__(self, num_groups: int = 2, input_dim: int = 120, replay_size: int = 100_000):
        super().__init__()
        self.heads = nn.ModuleList(
            [mlp(input_dim, (512, 256, 128), 1, nn.ReLU) for _ in range(num_groups)]
        )
        self.register_buffer("mean", torch.zeros(num_groups, input_dim))
        self.register_buffer("var", torch.ones(num_groups, input_dim))
        self.register_buffer("count", torch.full((num_groups,), 1e-4))
        self.register_buffer("replay", torch.zeros(replay_size, num_groups, input_dim))
        self.register_buffer("replay_mask", torch.zeros(replay_size, num_groups, dtype=torch.bool))
        self.register_buffer("replay_ptr", torch.zeros(1, dtype=torch.long))
        self.replay_size = replay_size

    def normalize(self, x, group):
        return ((x - self.mean[group]) / self.var[group].clamp_min(1e-4).sqrt()).clamp(-10, 10)

    @torch.no_grad()
    def push_replay(self, x, groups):
        """Append a batch of policy samples to the per-group FIFO replay buffer."""
        n = len(x)
        if n == 0 or self.replay_size == 0:
            return
        idx = (self.replay_ptr.item() + torch.arange(n, device=x.device)) % self.replay_size
        self.replay_ptr[0] = (self.replay_ptr[0] + n) % self.replay_size
        self.replay[idx] = 0.0
        self.replay_mask[idx] = False
        for g in range(len(self.heads)):
            m = groups == g
            if m.any():
                ids = idx[m]
                self.replay[ids, g] = x[m]
                self.replay_mask[ids, g] = True

    @torch.no_grad()
    def sample_replay(self, group: int, n: int, max_samples: int | None = None):
        """Random slice of the replay buffer for ``group``; ``None`` while it is still (nearly) empty."""
        ids = self.replay_mask[:, group].nonzero(as_tuple=False).flatten()
        if len(ids) < max(64, n // 4):
            return None
        size = min(n, len(ids))
        if max_samples is not None:
            size = min(size, max_samples)
        pick = ids[torch.randint(0, len(ids), (size,), device=ids.device)]
        return self.replay[pick, group]

    @torch.no_grad()
    def update_normalization(self, x, group):
        if len(x) == 0:
            return
        count = self.count[group]
        n = len(x)
        delta = x.mean(0) - self.mean[group]
        total = count + n
        self.var[group] = (
            self.var[group] * count
            + x.var(0, unbiased=False) * n
            + delta.square() * count * n / total
        ) / total
        self.mean[group] += delta * n / total
        self.count[group] = total

    def reward(self, x, groups):
        out = x.new_zeros(len(x))
        for g, head in enumerate(self.heads):
            mask = groups == g
            if mask.any():
                score = head(self.normalize(x[mask], g)).squeeze(-1)
                out[mask] = (1 - 0.25 * (score - 1).square()).clamp_min(0)
        return out
