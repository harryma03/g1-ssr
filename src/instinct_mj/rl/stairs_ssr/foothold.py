"""Bounded future-contact supervision; never connect labels across episode resets."""

import torch

from .terrain import rotate_xy


class ContactTargets:
    def __init__(self, num_envs, cfg, device):
        self.cfg, self.device = cfg, device
        h, n = cfg.contact_horizon, num_envs
        self.state_dim = getattr(cfg, "critic_dim", 399)
        self.query_dim = self.state_dim + 29
        self.queries = torch.zeros(h, n, self.query_dim, device=device)
        self.origins = torch.zeros(h, n, 2, device=device)
        self.yaws = torch.zeros(h, n, device=device)
        self.pending = torch.zeros(h, n, 2, device=device, dtype=torch.bool)
        self.contact_count = torch.zeros(n, 2, device=device, dtype=torch.long)
        self.first_position = torch.zeros(n, 2, 2, device=device)
        self.slot = 0
        self.seen = 0
        self.replay = torch.zeros(cfg.foothold_replay_size, self.query_dim + 3, device=device)
        self.size = 0
        self.cursor = 0

    @torch.no_grad()
    def add_queries(self, state, action, root, yaw, contact):
        slot = self.slot
        self.queries[slot] = torch.cat((state, action), -1)
        self.origins[slot] = root[:, :2]
        self.yaws[slot] = yaw
        self.pending[slot] = ~contact
        self.slot = (slot + 1) % self.cfg.contact_horizon

    @torch.no_grad()
    def observe(self, feet_xy, contact, valid_contact, done):
        valid = contact & valid_contact & ~done[:, None]
        first = valid & (self.contact_count == 0)
        self.first_position[first] = feet_xy[first]
        self.contact_count = torch.where(valid, self.contact_count + 1, 0)
        confirmed = self.contact_count == self.cfg.contact_confirm_steps
        times, envs, feet = (self.pending & confirmed[None]).nonzero(as_tuple=True)
        if len(times):
            self.seen += len(times)
            # Sample indices first so synchronized contacts do not materialize
            # all 431 floats per label before applying the replay capacity.
            if len(times) > len(self.replay):
                keep = torch.randperm(len(times), device=self.device)[:len(self.replay)]
                times, envs, feet = times[keep], envs[keep], feet[keep]
            target = rotate_xy(
                self.first_position[envs, feet] - self.origins[times, envs],
                -self.yaws[times, envs],
            )
            data = torch.cat(
                (self.queries[times, envs], feet[:, None].float(), target), -1
            )
            ids = (torch.arange(len(data), device=self.device) + self.cursor) % len(
                self.replay
            )
            self.replay[ids] = data
            self.cursor = int((self.cursor + len(data)) % len(self.replay))
            self.size = min(len(self.replay), self.size + len(data))
        self.pending &= ~confirmed[None]
        self.pending[:, done] = False
        self.contact_count[done] = 0

    def sample(self, batch):
        if not self.size:
            return None
        ids = torch.randint(self.size, (min(batch, self.size),), device=self.device)
        x = self.replay[ids]
        q = self.query_dim
        return x[:, :self.state_dim], x[:, self.state_dim:q], x[:, q].long(), x[:, q + 1:]

    def state_dict(self):
        # Pending queries are deliberately excluded: simulator trajectories are not restored.
        return {
            "replay": self.replay[: self.size].cpu(),
            "size": self.size,
            "cursor": self.cursor,
            "seen": self.seen,
        }

    def load_state_dict(self, state):
        n = min(len(self.replay), state["size"])
        self.replay[:n] = state["replay"][:n].to(self.device)
        self.size = n
        self.cursor = state["cursor"] % len(self.replay)
        self.seen = state["seen"]
        self.pending.zero_()
        self.contact_count.zero_()
