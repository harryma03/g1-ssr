"""Terrain-only labels and sole-area deficiency with explicit missing-data masks."""

import os

import torch
from torch.nn import functional as F

from .config import TERRAIN_SHAPE, TERRAIN_X_RANGE, TERRAIN_Y_RANGE

from instinct_mj.rl.supermimic.terrain import MISS_HEIGHT, load_or_build_heightmap


def rotate_xy(x, yaw):
    c, s = yaw.cos(), yaw.sin()
    return torch.stack(
        (c * x[..., 0] - s * x[..., 1], s * x[..., 0] + c * x[..., 1]), -1
    )


class TerrainGeometry:
    resolution = 0.025
    # G1 with-shoe capsule collision envelope: x[-.064,.142], y[-.036,.036].
    # bare-foot sole centre (ankle_roll_link -> lowest collision capsule): -0.025 - 0.010 = -0.035.
    # 2026-11-18 22:00: switched from -0.058 together with the geometry (train AND play now use
    # _parkour_g1_barefoot_spec, derived from the shoe MJCF so the joint order is unchanged).
    # (history) the -0.058 value was the shoe sole centre: -0.048 - 0.010.
    # 2026-11-18: reverted from -0.035. The -0.035 (bare foot) value was applied while the PPO TRAIN
    # path still built the shoe robot, so v50 trained with a 2.3 cm mismatch between the reward/foothold
    # geometry and the actual model -- that is why v50's stairs collapsed to 1/8 and base_height only
    # reached 44%. The geometry must be switched in train AND play together.
    sole_offset = (0.039, 0.0, -0.035)

    def __init__(self, heights, x0, y0, device="cpu"):
        self.heights = torch.as_tensor(heights, dtype=torch.float32, device=device)[
            None, None
        ]
        self.sole_offset_tensor = self.heights.new_tensor(self.sole_offset)
        self.x0, self.y0 = float(x0), float(y0)
        x, y = torch.meshgrid(
            torch.linspace(-0.5, 1.2, 18, device=device),
            torch.linspace(-0.45, 0.45, 10, device=device),
            indexing="ij",
        )
        self.body_offsets = torch.stack((x, y), -1).reshape(-1, 2)
        x, y = torch.meshgrid(
            torch.linspace(-0.103, 0.103, 10, device=device),
            torch.linspace(-0.036, 0.036, 5, device=device),
            indexing="ij",
        )
        self.foot_offsets = torch.stack((x, y), -1).reshape(-1, 2)
        self._rear_offsets = {}
        self._local_offsets = {}
        # 3x3 Gauss-Hermite quadrature for N(0,I), normalized product weights.
        q = torch.tensor([-(3**0.5), 0.0, 3**0.5], device=device)
        w = torch.tensor([1 / 6, 2 / 3, 1 / 6], device=device)
        a, b = torch.meshgrid(q, q, indexing="ij")
        wa, wb = torch.meshgrid(w, w, indexing="ij")
        self.gaussian_offsets = torch.stack((a, b), -1).reshape(9, 2)
        self.gaussian_weights = (wa * wb).flatten()

    @classmethod
    def from_env(cls, env):
        cache = os.environ.get(
            "INSTINCT_SSR_HEIGHTMAP_CACHE", "~/.cache/instinct_mj_heightmaps"
        )
        heights, x0, y0 = load_or_build_heightmap(
            env.sim.mj_model, None, cls.resolution, cache
        )
        return cls(heights, x0, y0, env.device)

    def sample(self, xy):
        shape = xy.shape[:-1]
        ny, nx = self.heights.shape[-2:]
        gx = (xy[..., 0] - self.x0) / (self.resolution * (nx - 1)) * 2 - 1
        gy = (xy[..., 1] - self.y0) / (self.resolution * (ny - 1)) * 2 - 1
        valid = (gx.abs() <= 1) & (gy.abs() <= 1) & torch.isfinite(xy).all(-1)
        grid = torch.stack((gx, gy), -1).nan_to_num(2.0).reshape(1, -1, 1, 2)
        # Nearest preserves vertical stair discontinuities; missing space is never border-padded.
        h = F.grid_sample(
            self.heights, grid, mode="nearest", padding_mode="zeros", align_corners=True
        ).reshape(shape)
        valid = valid & torch.isfinite(h) & (h > MISS_HEIGHT + 1)
        return torch.where(valid, h, torch.zeros_like(h)), valid

    def patch(self, centers, yaw, offsets):
        xy = centers[..., None, :2] + rotate_xy(offsets, yaw[..., None])
        return self.sample(xy)

    def rear_offsets(self, shape):
        shape = tuple(shape)
        if shape not in self._rear_offsets:
            x, y = torch.meshgrid(
                torch.linspace(-1.8, 0, shape[0], device=self.heights.device),
                torch.linspace(-0.5, 0.5, shape[1], device=self.heights.device),
                indexing="ij",
            )
            self._rear_offsets[shape] = torch.stack((x, y), -1).flatten(0, 1)
        return self._rear_offsets[shape]

    def local_map(self, root, yaw):
        if TERRAIN_SHAPE not in self._local_offsets:
            x, y = torch.meshgrid(
                torch.linspace(*TERRAIN_X_RANGE, TERRAIN_SHAPE[0], device=root.device),
                torch.linspace(*TERRAIN_Y_RANGE, TERRAIN_SHAPE[1], device=root.device),
                indexing="ij",
            )
            self._local_offsets[TERRAIN_SHAPE] = torch.stack((x, y), -1).flatten(0, 1)
        offsets = self._local_offsets[TERRAIN_SHAPE]
        xy = root[:, None, :2] + rotate_xy(offsets, yaw[:, None])
        height, valid = self.sample(xy)
        return torch.where(valid, height - root[:, 2, None], 0), valid, xy

    def rear_labels(self, root, yaw, shape):
        offsets = self.rear_offsets(shape)
        xy = root[:, None, :2] + rotate_xy(offsets, yaw[:, None])
        height, valid = self.sample(xy)
        return height - root[:, 2, None], valid, xy

    def labels(self, root, root_yaw, sole, foot_yaw):
        hb, bv = self.patch(root, root_yaw, self.body_offsets)
        hf, fv = self.patch(sole, foot_yaw, self.foot_offsets)
        hb = torch.where(bv, hb - root[:, 2, None], torch.zeros_like(hb))
        hf = torch.where(fv, hf - sole[..., 2, None], torch.zeros_like(hf))
        return {
            "hb": hb,
            "hb_valid": bv,
            "hf": hf.flatten(1),
            "hf_valid": fv.flatten(1),
        }

    def deficiency(self, centers, yaw, tolerance=0.025, sole_z=None):
        heights, valid = self.patch(centers, yaw, self.foot_offsets)
        top = (
            heights.masked_fill(~valid, -torch.inf).max(-1).values
            if sole_z is None
            else sole_z
        )
        # A point supports the sole only when it exists and is at the contact surface.
        supported = valid & ((top[..., None] - heights).abs() < tolerance)
        return 1 - supported.float().mean(-1)

    def guidance(
        self,
        model,
        state,
        action,
        root,
        yaw,
        sole,
        foot_yaw,
        contact,
        levels,
        labels_seen,
        cfg,
    ):
        stance = self.deficiency(
            sole[..., :2], foot_yaw, cfg.support_height_tolerance, sole[..., 2]
        )
        airborne = torch.zeros_like(stance)
        if labels_seen >= cfg.guidance_min_labels:
            mean, sigma = model(state, action)
            local = mean[:, :, None, :] + sigma[:, :, None, None] * self.gaussian_offsets
            candidates = root[:, None, None, :2] + rotate_xy(local, yaw[:, None, None])
            expected = (
                self.deficiency(candidates, foot_yaw[:, :, None], cfg.support_height_tolerance)
                * self.gaussian_weights
            ).sum(-1)
            airborne = expected * (levels >= cfg.guidance_min_level)[:, None]
        rho = torch.where(contact, stance, airborne)
        # NaN audit 2026-11-19 20:20: the variance is a cfg value; 0.0 would give 0/0 = NaN exactly on the
        # perfectly-placed-foot sample (rho == 0) and poison the whole reward mean. Floor it.
        reward = torch.exp(-rho.sum(-1).square() / max(float(cfg.foothold_reward_variance), 1e-6))
        return reward, rho


def geometry(env):
    if not hasattr(env, "_ssr_geometry"):
        env._ssr_geometry = TerrainGeometry.from_env(env)
    return env._ssr_geometry
