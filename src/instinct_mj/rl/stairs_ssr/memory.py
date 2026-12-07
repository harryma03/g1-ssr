"""Training-only visibility labels and rear-map diagnostics."""

import torch


class CameraCoverage:
    resolution = 0.10
    width = 100

    def __init__(self, env, *, track_current=False):
        self.env = env
        self.seen = torch.zeros(
            (env.num_envs, self.width * self.width), dtype=torch.bool, device=env.device
        )
        self.current = torch.zeros_like(self.seen) if track_current else None
        self.rows = torch.arange(env.num_envs, device=env.device)[:, None]

    def cells(self, xy):
        origin = self.env.scene.env_origins[:, None, :2]
        grid = ((xy - origin) / self.resolution + self.width / 2).floor().long()
        inside = ((grid >= 0) & (grid < self.width)).all(-1)
        grid = grid.clamp(0, self.width - 1)
        return grid[..., 0] * self.width + grid[..., 1], inside

    def observe(self, geometry):
        camera = self.env.scene["camera"]
        rays = camera.raycast_data
        hits = rays.hit_pos_w
        xy = hits[..., :2]
        height, has_terrain = geometry.sample(xy)
        valid = (
            (rays.distances >= 0) & (rays.distances <= camera.cfg.max_distance)
            & has_terrain & ((hits[..., 2] - height).abs() < 0.04)
        )
        cells, inside = self.cells(xy)
        keep = valid & inside
        rows = self.rows.expand_as(cells)
        rows, cells = rows[keep], cells[keep]
        self.seen[rows, cells] = True
        if self.current is not None:
            self.current.zero_()
            self.current[rows, cells] = True

    def query(self, xy, *, current=False):
        cells, inside = self.cells(xy)
        return (self.current if current else self.seen).gather(1, cells) & inside

    def reset(self, done):
        self.seen[done] = False
        if self.current is not None:
            self.current[done] = False


def masked_mean(value, mask):
    return torch.where(mask, value, 0).sum() / mask.sum().clamp_min(1)


def memory_loss(prediction, student, batch, ids, cfg, steps=slice(None)):
    target = batch["rear"][steps, ids]
    mask = batch["rear_valid"][steps, ids] & batch["rear_covered"][steps, ids]
    backward = (batch["actor"][steps, ids, 6] < 0)[..., None]
    weight = torch.where(backward, cfg.backward_map_weight, 1.0)
    error = (prediction - target).square()
    reconstruction = masked_mean(error * weight, mask)
    consistency = reconstruction.new_zeros(())
    if student is not None:
        consistency = masked_mean(
            (student - batch["teacher_action"][steps, ids]).square().mean(-1),
            batch["teacher_valid"][steps, ids],
        )
    metrics = {
        "rear_map_loss": reconstruction,
        "forward_teacher_consistency": consistency,
        "rear_map_rmse_forward": masked_mean(error, mask & ~backward).sqrt(),
        "rear_map_rmse_backward": masked_mean(error, mask & backward).sqrt(),
    }
    if getattr(cfg, "unified_terrain", False):
        from .config import TERRAIN_SHAPE
        front = torch.arange(TERRAIN_SHAPE[0], device=target.device).repeat_interleave(TERRAIN_SHAPE[1]) >= 9
        current = batch["terrain_current"][steps, ids]
        metrics.update(
            terrain_reconstruction_loss=reconstruction,
            front_map_rmse=masked_mean(error, mask & front).sqrt(),
            rear_map_rmse=masked_mean(error, mask & ~front).sqrt(),
            history_visible_rear_map_rmse=masked_mean(error, mask & ~front & ~current).sqrt(),
            terrain_current_fraction=(batch["rear_valid"][steps, ids] & current).float().mean(),
        )
    return cfg.rear_map_coef * reconstruction + cfg.teacher_coef * consistency, metrics


def edge_totals(prediction, target, mask, shape, *, per_sample=False, length=1.8):
    """Symmetric nearest-edge error in longitudinal slices, with missed-edge penalty."""
    def edges(values):
        dz = values.unflatten(-1, shape).diff(dim=-2)
        return dz.abs() >= 0.045, dz.sign()

    actual, actual_sign = edges(target)
    predicted, predicted_sign = edges(prediction)
    valid = mask.unflatten(-1, shape)
    valid = valid[..., 1:, :] & valid[..., :-1, :]
    actual, predicted = actual & valid, predicted & valid
    n = shape[0] - 1
    indices = torch.arange(n, device=target.device)[:, None]

    def nearest(edges):
        left = torch.where(edges, indices, -n).cummax(-2).values
        right = torch.where(edges, indices, 2 * n).flip(-2).cummin(-2).values.flip(-2)
        return torch.minimum(indices - left, right - indices).clamp_max(n)

    def directed(source, source_sign, destination, destination_sign):
        positive = nearest(destination & (destination_sign > 0))
        negative = nearest(destination & (destination_sign < 0))
        distance = torch.where(source_sign > 0, positive, negative) * (length / n)
        return torch.where(source, distance, 0).sum((-1, -2))

    error = directed(actual, actual_sign, predicted, predicted_sign)
    error += directed(predicted, predicted_sign, actual, actual_sign)
    count = actual.sum((-1, -2)) + predicted.sum((-1, -2))
    return (error, count) if per_sample else (error.sum(), count.sum())
