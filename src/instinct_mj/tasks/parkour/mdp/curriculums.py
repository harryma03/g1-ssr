from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from mjlab.managers import SceneEntityCfg

from instinct_mj.terrains import TerrainImporter

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv


def tracking_exp_vel(
    env: ManagerBasedRlEnv,
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    lin_vel_threshold: tuple = (0.3, 0.6),
    ang_vel_threshold: tuple = (0.3, 0.5),
) -> torch.Tensor:
    """Curriculum based on the velocity tracking performance (exponential score) of the robot.

    This term is used to increase the difficulty of the terrain when the robot tracks its commanded velocity well
    (high score). It decreases the difficulty when the robot tracks its commanded velocity poorly (low score).

    Args:
        env: The learning environment.
        env_ids: The environment ids for which the curriculum should be computed.
        asset_cfg: The configuration of the robot articulation in the scene.
        lin_vel_threshold: A tuple specifying the lower and upper threshold for the linear velocity tracking
            score (exponential kernel).
            If the score is below the lower threshold (poor tracking), the terrain difficulty is decreased.
            If the score is above the upper threshold (good tracking), the terrain difficulty is increased.
        ang_vel_threshold: A tuple specifying the lower and upper threshold for the angular velocity tracking
            score (exponential kernel).
            Similar logic applies as lin_vel_threshold.
    Returns:
        The mean terrain level for the given environment ids.
    """
    # extract the used quantities (to enable type-hinting)
    asset: Entity = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_term("base_velocity")
    tracking_exp_vel_xy = command.metrics["tracking_exp_vel_xy"][env_ids]
    tracking_exp_vel_yaw = command.metrics["tracking_exp_vel_yaw"][env_ids]
    move_up = (tracking_exp_vel_xy > lin_vel_threshold[1]) * (tracking_exp_vel_yaw > ang_vel_threshold[1])
    move_down = tracking_exp_vel_xy < lin_vel_threshold[0]
    move_down *= ~move_up
    # update terrain levels
    terrain.update_env_origins(env_ids, move_up, move_down)
    # return the mean terrain level
    return torch.mean(terrain.terrain_levels.float())


# ------------------------------------------------------------------------------------------------
# Return-based terrain sampling (SuperMimic paper, Appendix D.1 -- terrain analogue)
# ------------------------------------------------------------------------------------------------
class TerrainReturnSampler:
    """Per-(terrain_type, level) running estimate of the episode return, and the reset distribution.

    The paper divides a *motion timeline* into 1 s bins, keeps a running estimate ``G_b`` of the
    discounted return started from each bin, and mixes three reset distributions::

        P(b) = 0.5 * uniform + 0.4 * softmax_b(-25 * G_b / G_max) + 0.1 * history_b

    We have no motion timeline, so the bins are the ``(terrain_type, terrain_level)`` grid: the
    curriculum still owns the *level*, and this sampler picks the *column* for each reset. Terrains
    the policy currently earns a low return on -- in practice the up-stair columns, whose pass rate
    is 0-12% -- are therefore practiced more often without dropping the easy ones (the uniform and
    history terms keep 50% + 10%).

    ``accumulate`` / ``finish`` are cheap (one ``scatter_add_`` per control step); the per-bin EMA is
    applied lazily in :meth:`probs`.
    """

    def __init__(
        self,
        num_envs: int,
        num_types: int,
        num_levels: int,
        device: str | torch.device,
        uniform_mix: float = 0.5,
        hard_mix: float = 0.4,
        hist_mix: float = 0.1,
        ema: float = 0.1,
        temperature: float = 25.0,
    ):
        self.device = device
        self.ret_buf = torch.zeros(num_envs, device=device)
        self.G = torch.zeros(num_types, num_levels, device=device)
        self.hist = torch.full((num_types, num_levels), 1.0 / num_types, device=device)
        self._sum = torch.zeros(num_types, num_levels, device=device)
        self._cnt = torch.zeros(num_types, num_levels, device=device)
        self._seen = torch.zeros(num_types, num_levels, dtype=torch.bool, device=device)
        self.num_types, self.num_levels = num_types, num_levels
        self.uniform_mix, self.hard_mix, self.hist_mix = uniform_mix, hard_mix, hist_mix
        self.ema, self.temperature = ema, temperature
        self.updates = 0

    # -- per-step accumulation -------------------------------------------------------------------
    def accumulate(self, reward: torch.Tensor) -> None:
        """Add one control step of reward to the running episode return of every env."""
        self.ret_buf += reward

    def finish(self, done: torch.Tensor, types: torch.Tensor, levels: torch.Tensor) -> None:
        """Fold the finished episodes into the per-bin sums (call BEFORE the env resets)."""
        if not done.any():
            return
        ids = done.nonzero(as_tuple=False).squeeze(-1)
        flat = types[ids].clamp(max=self.num_types - 1) * self.num_levels + levels[ids].clamp(max=self.num_levels - 1)
        self._sum.view(-1).scatter_add_(0, flat, self.ret_buf[ids])
        self._cnt.view(-1).scatter_add_(0, flat, torch.ones_like(self.ret_buf[ids]))
        self._seen.view(-1)[flat] = True
        self.ret_buf[ids] = 0.0

    # -- sampling --------------------------------------------------------------------------------
    def probs(self, levels: torch.Tensor) -> torch.Tensor:
        """``(num_types, N)`` sampling weight per env, given each env's (curriculum-owned) level."""
        levels = levels.clamp(max=self.num_levels - 1)
        fresh = self._cnt > 0
        if fresh.any():
            mean = self._sum / self._cnt.clamp(min=1.0)
            self.G = torch.where(fresh, (1 - self.ema) * self.G + self.ema * mean, self.G)
            self._sum = torch.where(fresh, torch.zeros_like(self._sum), self._sum)
            self._cnt = torch.where(fresh, torch.zeros_like(self._cnt), self._cnt)
            self.updates += 1
        # Unobserved bins must not look like the worst bin (G=0 would win the softmax): give them the
        # mean of the observed returns so they stay neutral until they are actually visited.
        g_all = self.G
        if self._seen.any() and not self._seen.all():
            g_all = torch.where(self._seen, self.G, self.G[self._seen].mean().expand_as(self.G))
        g = g_all[:, levels]                                               # (T, N)
        g_max = g.max(dim=0, keepdim=True).values.clamp(min=1e-6)
        w_hard = torch.softmax(-self.temperature * g / g_max, dim=0)
        w_unif = torch.full_like(g, 1.0 / self.num_types)
        w_hist = self.hist[:, levels]
        p = self.uniform_mix * w_unif + self.hard_mix * w_hard + self.hist_mix * w_hist
        p = p / p.sum(dim=0, keepdim=True)
        self.hist[:, levels] = p.detach()
        return p

    def sample(self, levels: torch.Tensor) -> torch.Tensor:
        """Inverse-CDF sample of one terrain type per env."""
        p = self.probs(levels)
        cdf = p.cumsum(dim=0)
        u = torch.rand(levels.shape[0], device=self.device) * cdf[-1]
        return (cdf < u).sum(dim=0).clamp(max=self.num_types - 1)

    def stats(self) -> dict[str, float]:
        return {"G_mean": float(self.G.mean()), "G_max": float(self.G.max()), "updates": float(self.updates)}


def resample_terrain_type_by_return(env, env_ids, enabled: bool = True, hist_mix: float = 0.1):
    """Reset event: re-pick the terrain *column* of each env with the return-based distribution.

    The curriculum already set ``terrain_levels`` (it runs before the reset events), so only the
    column changes; ``env_origins`` is rewritten accordingly, and the command manager -- which resets
    after the events -- picks the new column's target patch.
    """
    if not enabled or env_ids is None or len(env_ids) == 0:
        return
    terrain = env.scene.terrain
    sampler = getattr(env, "terrain_return_sampler", None)
    if sampler is None:
        # IMPORTANT: take the bin counts from the terrain GRID, not from the current max of
        # ``terrain_levels``/``terrain_types``. Envs start at levels 0..5, the curriculum then promotes
        # them up to num_rows-1; sizing the bins from the initial max made ``scatter_add_`` write past
        # the end of the buffer once a level exceeded it -> CUDA device-side assert.
        n_levels, n_types = int(terrain.terrain_origins.shape[0]), int(terrain.terrain_origins.shape[1])
        sampler = TerrainReturnSampler(
            num_envs=env.num_envs,
            num_types=n_types,
            num_levels=n_levels,
            device=env.device,
            hist_mix=hist_mix,
        )
        env.terrain_return_sampler = sampler
    levels = terrain.terrain_levels[env_ids].clone()
    types = sampler.sample(levels)
    terrain.terrain_types[env_ids] = types
    env.scene.env_origins[env_ids] = terrain.terrain_origins[levels, types]
