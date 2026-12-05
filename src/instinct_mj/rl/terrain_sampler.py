"""Analytic terrain heightfield sampling for the PPO stairs task (fixes audit B01/B02/B08).

The first TR-Net implementation supervised the heightmap with a downward ray grid
(``heightmap_scanner``). The 2026-11-14 audit confirmed two defects:

* **B01** -- the rays can hit the robot's own body (only the sensor's parent body is excluded), so
  the "terrain" label contains robot geometry (31/561 self-hits in the audit's controlled scene);
* **B02** -- missed rays were filled with world ``z = 0`` before subtracting the root height, so the
  relative label changed with the absolute altitude of the scene (a 2 m vertical shift changed the
  label by 2 m while the geometry was identical).

Sampling the cached terrain heightfield analytically has neither defect: it is terrain-only by
construction, every cell is defined (border-padded), and the same machinery has been running in the
SuperMimic task for the whole project (``instinct_mj.rl.supermimic.terrain``). The local grid keeps
the exact ``GridPatternCfg(resolution=0.05, size=(1.6, 0.8))`` layout (33 x 17 = 561 rays, x-major
flattening) so the TR-Net output ordering stays compatible.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from instinct_mj.rl.supermimic.terrain import load_or_build_heightmap

HEIGHTMAP_RESOLUTION = 0.05          # TR-Net label grid (his 561-cell layout must stay compatible)
SOLE_RESOLUTION = 0.015               # fine field for tread/sole queries (0.06 m risers need this)
HEIGHTMAP_CACHE_DIR = "~/.cache/instinct_mj_heightmaps"

# local grid identical to GridPatternCfg(resolution=0.05, size=(1.6, 0.8)) centred on the torso
_GRID_SIZE_X = 1.6
_GRID_SIZE_Y = 0.8
_GRID_RES = 0.05

# world patch under one foot for the support-spread rewards (5 x 3 = 15 samples, dense enough to
# detect a partially overhanging sole; still a height-spread proxy, see rewards_ppo docstrings)
_FOOT_X = torch.arange(-0.10, 0.10 + 0.05 * 0.5, 0.05)
_FOOT_Y = torch.arange(-0.05, 0.05 + 0.05 * 0.5, 0.05)


class TerrainSampler:
    """Bilinear terrain-height lookup with the task's 561-cell local grid."""

    def __init__(self, env, device: str):
        heights, x0, y0 = load_or_build_heightmap(
            env.sim.mj_model, None, HEIGHTMAP_RESOLUTION, HEIGHTMAP_CACHE_DIR
        )
        self.heights = torch.tensor(heights, device=device, dtype=torch.float32)[None, None]  # (1,1,ny,nx)
        self.x0, self.y0 = float(x0), float(y0)
        # Second, finer field for sole/tread queries. Bilinear sampling of a 0.05 m field across a
        # 0.06 m riser returns intermediate heights, so `valid_step`'s 0.05 m tread tolerance could not
        # reliably fire. This field samples the same static geometry at 0.015 m.
        fine, fx0, fy0 = load_or_build_heightmap(
            env.sim.mj_model, None, SOLE_RESOLUTION, HEIGHTMAP_CACHE_DIR
        )
        self.fine = torch.tensor(fine, device=device, dtype=torch.float32)
        self.fx0, self.fy0 = float(fx0), float(fy0)
        self.ny, self.nx = self.heights.shape[-2:]
        dev = torch.device(device)
        x = torch.arange(-_GRID_SIZE_X / 2, _GRID_SIZE_X / 2 + _GRID_RES * 0.5, _GRID_RES, device=dev)
        y = torch.arange(-_GRID_SIZE_Y / 2, _GRID_SIZE_Y / 2 + _GRID_RES * 0.5, _GRID_RES, device=dev)
        gx, gy = torch.meshgrid(x, y, indexing="xy")
        self.grid_offsets = torch.stack((gx.flatten(), gy.flatten()), -1)  # (561, 2), x-major
        fx, fy = torch.meshgrid(_FOOT_X.to(dev), _FOOT_Y.to(dev), indexing="xy")
        self.foot_offsets = torch.stack((fx.flatten(), fy.flatten()), -1)  # (15, 2)

    def _foot_ground(self, xy: torch.Tensor) -> torch.Tensor:
        """Terrain height under each sole (``(B, 2, 15)`` query -> ``(B, 2)``) from the fine field.

        Uses nearest-cell lookup on the 0.015 m grid so a 0.06 m riser is not smeared into a ramp.
        """
        h = self.fine
        ny, nx = h.shape
        ix = torch.round((xy[..., 0] - self.fx0) / SOLE_RESOLUTION).long().clamp(0, nx - 1)
        iy = torch.round((xy[..., 1] - self.fy0) / SOLE_RESOLUTION).long().clamp(0, ny - 1)
        return h[iy, ix]

    def _sample(self, xy: torch.Tensor) -> torch.Tensor:
        """Bilinear terrain height at world points ``xy`` ``(..., 2)`` -> ``(...)``."""
        shape = xy.shape[:-1]
        flat = xy.reshape(-1, 2)
        gx = (flat[:, 0] - self.x0) / (self.res * (self.nx - 1)) * 2 - 1
        gy = (flat[:, 1] - self.y0) / (self.res * (self.ny - 1)) * 2 - 1
        grid = torch.stack((gx, gy), -1).unsqueeze(1)  # (M, 1, 2) -> grid_sample wants (1, M, 1, 2)
        out = F.grid_sample(self.heights, grid[None], mode="bilinear", padding_mode="border", align_corners=True)
        return out[0, 0, :, 0].reshape(shape)

    @property
    def res(self) -> float:
        return HEIGHTMAP_RESOLUTION

    def local_grid_rel(self, root_xy: torch.Tensor, root_z: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
        """``(B, 561)`` terrain heights relative to the root, in the yaw-aligned local frame.

        Layout: x-major flattening of the 33 x 17 grid (same as the removed ray sensor).
        """
        c, s = torch.cos(yaw), torch.sin(yaw)
        rot = torch.stack((torch.stack((c, -s), -1), torch.stack((s, c), -1)), -1)  # (B,2,2)
        off = self.grid_offsets.unsqueeze(0)  # (1,K,2)
        xy = root_xy[:, None, :2] + torch.einsum("bij,bkj->bki", rot, off)
        return self._sample(xy) - root_z[:, None]

    def foot_patch_world(self, feet_xy: torch.Tensor) -> torch.Tensor:
        """``feet_xy`` ``(B, 2, 2)`` -> ``(B, 2, 15)`` world terrain heights under each foot."""
        xy = feet_xy.unsqueeze(2) + self.foot_offsets.view(1, 1, -1, 2)  # (B,2,15,2)
        return self._foot_ground(xy)

    def foot_ground(self, feet_xy: torch.Tensor) -> torch.Tensor:
        """Highest terrain point under each sole, ``(B, 2)``, from the fine (0.015 m) field."""
        xy = feet_xy.unsqueeze(2) + self.foot_offsets.view(1, 1, -1, 2)
        return self._foot_ground(xy).max(dim=-1).values


def get_sampler(env, device: str) -> TerrainSampler:
    """Per-env cached sampler (the heightfield itself is disk-cached by terrain hash)."""
    sampler = getattr(env, "_stairs_terrain_sampler", None)
    if sampler is None:
        sampler = TerrainSampler(env, device)
        env._stairs_terrain_sampler = sampler
    return sampler
