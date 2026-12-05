"""640x360 calibration -> bilinear 64x36 -> central 36x36 crop.

Only four source pixels contribute to each output pixel. The sparse Warp camera
casts exactly those 5184 raw-pixel rays, instead of allocating 230400 rays/env.
This is the same bilinear result as rendering the full image (before noise),
including self occlusion; no invented interpolation of low-resolution geometry.
Set INSTINCT_SSR_FULL_DEPTH=1 for the dense reference path.
"""

from dataclasses import dataclass

import torch
from mjlab.sensor import PinholeCameraPatternCfg

from instinct_mj.sensors.noisy_camera.noisy_grouped_raycaster_camera import (
    NoisyGroupedRayCasterCamera,
)


def selected_pixels(device="cpu"):
    rows = (
        torch.arange(36, device=device)[:, None] * 10
        + torch.tensor([4, 5], device=device)
    ).flatten()
    cols = (
        (torch.arange(36, device=device) + 14)[:, None] * 10
        + torch.tensor([4, 5], device=device)
    ).flatten()
    x, y = torch.meshgrid(cols, rows, indexing="xy")
    return torch.stack((x, y), -1).reshape(-1, 2)


@dataclass(kw_only=True)
class Sparse640Pattern(PinholeCameraPatternCfg):
    width: int = 640
    height: int = 360

    def generate_rays(self, mj_model, device):
        if (self.width, self.height) != (640, 360):
            raise ValueError("Sparse SSR pattern requires 640x360 raw calibration")
        p = selected_pixels(device).float() + 0.5
        fy = 180 / torch.tan(
            torch.tensor(self.fovy / 2 * torch.pi / 180, device=device)
        )
        rays = torch.stack(
            (
                torch.ones(len(p), device=device),
                -(p[:, 0] - 320) / fy,
                -(p[:, 1] - 180) / fy,
            ),
            -1,
        )
        return torch.zeros_like(rays), torch.nn.functional.normalize(rays, dim=-1)


class Sparse640DepthCamera(NoisyGroupedRayCasterCamera):
    @property
    def image_shape(self):
        # Interleaved raw neighbors. The first noise-pipeline step averages 2x2.
        return (72, 72)

    def _compute_pinhole_rays_from_intrinsics(self, intrinsic_matrices):
        p = (
            selected_pixels(intrinsic_matrices.device).to(intrinsic_matrices.dtype)
            + 0.5
        )
        p = torch.cat((p, torch.ones_like(p[:, :1])), -1)
        rays = torch.linalg.inv(intrinsic_matrices) @ p.T
        rays = rays[:, [2, 0, 1], :] * rays.new_tensor([1.0, -1.0, -1.0])[None, :, None]
        rays = torch.nn.functional.normalize(rays, dim=1).transpose(1, 2)
        return torch.zeros_like(rays), rays
