"""Per-episode out-and-back route on the existing SSR terrain tiles."""

import math

import torch

from instinct_mj.tasks.parkour.mdp.commands.pose_velocity_command import PoseVelocityCommand

from .route import BACKWARD, FINISH, FORWARD, next_phase
from .terrain import geometry


class BidirectionalPoseVelocityCommand(PoseVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.curriculum = None
        self.original_types = self.terrain.terrain_types.clone()
        self.role_rank = torch.argsort(torch.argsort(torch.rand(self.num_envs, device=self.device)))
        self.forward_only = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.initialized = torch.zeros_like(self.forward_only)
        shape = (self.num_envs,)
        self.phase = torch.zeros(shape, dtype=torch.long, device=self.device)
        self.difficulty = torch.zeros_like(self.phase)
        self.steps = torch.zeros_like(self.phase)
        self.column = torch.zeros_like(self.phase)
        self.treads_out = torch.zeros_like(self.phase)
        self.treads_back = torch.zeros_like(self.phase)
        for name in ("time", "progress", "furthest", "lateral", "heading", "outward",
                     "forward_speed", "backward_speed", "hold_seconds", "forward_seconds"):
            setattr(self, name, torch.zeros(shape, device=self.device))
        self.origin = torch.zeros((self.num_envs, 2), device=self.device)
        self.edges = torch.full((self.num_envs, 5), torch.inf, device=self.device)
        self.edge_direction = torch.zeros_like(self.phase)
        self.last_update = -1

    def choose_terrain(self, ids):
        manager = self.curriculum
        if manager is None:
            return
        terrain = self.terrain
        preserve = self.role_rank[ids] < math.ceil(self.num_envs * manager.forward_only_ratio)
        self.forward_only[ids] = preserve
        self.difficulty[ids] = manager.difficulty
        # Retain flat practice and earlier tread counts after each promotion.
        rank = self.role_rank[ids]
        stairs = (~preserve) & (rank.remainder(10) != 0) & (manager.backward_steps > 0)
        steps = torch.full_like(rank, manager.backward_steps)
        earlier = (rank.remainder(5) == 0) & (manager.backward_steps > 2)
        steps = torch.where(earlier, 1 + rank.remainder(2), steps)
        if manager.unified and manager.difficulty == 0:
            stairs = rank >= math.ceil(0.70 * self.num_envs)
            steps = torch.ones_like(steps)
        self.steps[ids] = torch.where(stairs, steps, 0)
        direction = (rank // 2).remainder(2)
        column_base = 3 if manager.difficulty < 4 else 5
        if manager.stage == 4:
            column_base = 3 + 2 * torch.randint(0, 3, rank.shape, device=self.device)
        columns = torch.where(stairs, column_base + direction, 0)
        columns = torch.where(preserve, self.original_types[ids], columns)
        self.column[ids] = columns
        terrain.terrain_types[ids] = columns
        max_level = terrain.terrain_origins.shape[0] - 1
        level = min(max(manager.difficulty - 1, 0), max_level)
        if manager.stage == 4:
            level = torch.randint(0, max_level + 1, rank.shape, device=self.device)
        terrain.terrain_levels[ids] = torch.where(
            preserve, terrain.terrain_levels[ids], torch.where(stairs, level, 0)
        )
        origins = terrain.terrain_origins[terrain.terrain_levels[ids], columns]
        terrain.env_origins[ids] = origins
        self._env.scene.env_origins[ids] = origins
        # Reduce the initial platform walk so five treads can fit in the 30 s episode.
        shift = torch.where(stairs, 0.65, 0.0)
        self._env.scene.env_origins[ids, 0] += shift
        self.initialized[ids] = False
        self.phase[ids] = FORWARD
        for value in (self.time, self.progress, self.furthest, self.lateral,
                      self.treads_out, self.treads_back, self.edge_direction):
            value[ids] = 0
        draw = lambda: torch.rand(len(ids), device=self.device)
        if manager.unified:
            f0, f1 = manager.cfg.forward_velocity_range
            b0, b1 = manager.cfg.backward_velocity_range
            h0, h1 = manager.cfg.hold_duration_range
            self.forward_speed[ids] = f0 + (f1 - f0) * draw()
            self.backward_speed[ids] = -(b0 + (b1 - b0) * draw())
            self.hold_seconds[ids] = h0 + (h1 - h0) * draw()
        elif manager.stage == 0:
            self.forward_speed[ids] = 0.3 + 0.4 * draw()
            self.backward_speed[ids] = 0
            self.hold_seconds[ids] = 0
        else:
            self.forward_speed[ids] = 0.3 + 0.4 * draw()
            self.backward_speed[ids] = manager.backward_speed
            self.hold_seconds[ids] = manager.cfg.hold_max_s[manager.stage - 1]
            if manager.stage == 4:
                self.backward_speed[ids] -= 0.15 * draw()
                self.hold_seconds[ids] *= draw()
        self.forward_seconds[ids] = 3.0 + 3.0 * draw()
        self.outward[ids] = 0.65 + 0.20 * draw()
        if manager.unified:
            # Budget the return using the slower direction and leave time for acceleration.
            travel_time = self._env.cfg.episode_length_s - self.hold_seconds[ids] - 3.0
            self.outward[ids] = self.outward[ids].minimum(
                travel_time / (self.forward_speed[ids].reciprocal() + self.backward_speed[ids].reciprocal())
            )

    def _initialize_routes(self, ids):
        root = self.robot.data.root_link_pos_w[ids, :2]
        tile = self.terrain.env_origins[ids, :2]
        direction = torch.where(root[:, 0] >= tile[:, 0], 1.0, -1.0)
        # Stair rings are aligned with world axes. Pick the outward X direction.
        self.heading[ids] = torch.where(
            self.steps[ids] > 0, torch.where(direction > 0, 0.0, math.pi),
            self.robot.data.heading_w[ids],
        )
        # Start-facing direction is selected by the reset pose. For a center spawn
        # prefer the direction the body already faces.
        near_center = (root[:, 0] - tile[:, 0]).abs() < 0.20
        facing = self.robot.data.heading_w[ids].cos()
        self.heading[ids] = torch.where(
            near_center & (self.steps[ids] > 0),
            torch.where(facing >= 0, 0.0, math.pi), self.heading[ids],
        )
        self.origin[ids] = root
        distance = torch.arange(0, 3.85, 0.025, device=self.device)
        xy = root[:, None] + distance[None, :, None] * torch.stack(
            (self.heading[ids].cos(), self.heading[ids].sin()), -1
        )[:, None]
        height, valid = geometry(self._env).sample(xy)
        # The height field interpolates across a riser. Compare a 10 cm chord
        # and count each contiguous run once so one riser is never counted twice.
        delta = height[:, 4:] - height[:, :-4]
        edge = (delta.abs() > 0.045) & valid[:, 4:] & valid[:, :-4]
        first = edge.long().argmax(-1, keepdim=True)
        direction = delta.gather(1, first).squeeze(1).sign()
        edge &= delta.sign() == direction[:, None]
        start = edge & ~torch.nn.functional.pad(edge[:, :-1], (1, 0), value=False)
        distances = torch.where(start, distance[2:-2], torch.inf)
        self.edges[ids] = distances.topk(5, largest=False).values
        self.edge_direction[ids] = torch.where(edge.any(1), direction, 0).long()
        goal = self.edges[ids].gather(1, (self.steps[ids] - 1).clamp_min(0)[:, None])[:, 0]
        extra = torch.rand(len(ids), device=self.device) * 0.18 * (self.difficulty[ids] == 6)
        self.outward[ids] = torch.where(
            self.steps[ids] == 0, self.outward[ids], (goal + 0.10 + extra).clamp_max(3.75)
        )
        if self.curriculum.unified:
            # Slow reverse commands on long routes would run into the episode time limit.
            travel_time = (self._env.cfg.episode_length_s - self.hold_seconds[ids] - 3.0
                           - self.outward[ids] / self.forward_speed[ids])
            needed = self.outward[ids] / travel_time.clamp_min(1.0)
            self.backward_speed[ids] = self.backward_speed[ids].maximum(needed).clamp_max(
                -self.curriculum.cfg.backward_velocity_range[0]
            )
        self.initialized[ids] = True

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        if self.curriculum is None:
            return
        active = ~self.forward_only
        ids = (active & ~self.initialized).nonzero().flatten()
        if ids.numel():
            self._initialize_routes(ids)
        yaw = self.robot.data.heading_w
        heading = self.heading
        delta = self.robot.data.root_link_pos_w[:, :2] - self.origin
        x, y = heading.cos(), heading.sin()
        self.progress[:] = delta[:, 0] * x + delta[:, 1] * y
        self.lateral[:] = -delta[:, 0] * y + delta[:, 1] * x
        # Partial environment resets can call this again at the same physics tick.
        tick = self._env.common_step_counter
        if tick != self.last_update:
            self.last_update = tick
            self.furthest[:] = torch.maximum(self.furthest, self.progress)
            reached = self.progress[:, None] >= self.edges
            self.treads_out[:] = torch.maximum(self.treads_out, reached.sum(-1))
            back = (self.edges <= self.furthest[:, None]) & (self.progress[:, None] < self.edges)
            self.treads_back[:] = torch.where(
                active & (self.phase == BACKWARD), torch.maximum(self.treads_back, back.sum(-1)),
                self.treads_back,
            )
            self.time[active] += self._env.step_dt
            prior = self.phase.clone()
            updated = next_phase(
                prior, self.time, self.progress, self.outward, self.forward_seconds,
                self.hold_seconds, self.lateral,
                (self.difficulty == 6) & (self.treads_out >= self.steps),
            )
            self.phase[:] = torch.where(active, updated, prior)
            changed = active & (prior != self.phase)
            self.time[changed] = 0
            if self.curriculum.unified and self._env.flat_backward_reference:
                self._switch_flat_reference(changed & (self.phase == BACKWARD) & (self.column == 0))
        vx = torch.where(self.phase == FORWARD, self.forward_speed, 0)
        vx = torch.where(self.phase == BACKWARD, -self.backward_speed, vx)
        moving = (self.phase == FORWARD) | (self.phase == BACKWARD)
        error = heading - yaw
        vy = (-1.5 * self.lateral + vx * error.sin()).clamp(-0.25, 0.25) * moving
        steer = self.phase != FINISH if self.curriculum.unified else moving
        yaw_rate = (2 * torch.atan2(error.sin(), error.cos())).clamp(-1.2, 1.2) * steer
        command = torch.stack((vx, vy, yaw_rate), -1)
        self.vel_command_b[:] = torch.where(active[:, None], command, self.vel_command_b)
        self.vel_command_b[:, 0] = torch.where(active, vx, self.vel_command_b[:, 0].clamp_min(0))

    def _switch_flat_reference(self, mask):
        ids = mask.nonzero().flatten()
        if not ids.numel():
            return
        reference = self._env.scene["motion_reference"]
        for buffer in reference.motion_buffers.values():
            group = buffer.group_index("flat_backward")
            if group >= 0:
                buffer.set_env_motion_group(ids, torch.full_like(ids, group))
        reference.reset(ids)


def route_completed(env):
    command = env.command_manager.get_term("base_velocity")
    return (
        ~command.forward_only & (command.phase == FINISH)
        & (command.treads_out >= command.steps) & (command.treads_back >= command.steps)
    )


def bidirectional_terrain_curriculum(env, env_ids, **params):
    from instinct_mj.tasks.stairs.mdp.curriculums import terrain_levels_by_travel

    term = env.command_manager.get_term("base_velocity")
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    forward = ids[term.forward_only[ids]]
    if forward.numel():
        terrain_levels_by_travel(env, forward, **params)
    term.choose_terrain(ids)
    return env.scene.terrain.terrain_levels.float().mean()
