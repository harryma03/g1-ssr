"""PPO runner with a TR-Net supervision hook for the stairs task.

The stock ``instinct_rl`` PPO loop has no place for an auxiliary supervised loss, and the installed
package must not be edited. This module adds the supervision *around* ``PPO.act`` instead of inside
the optimiser, with two design rules introduced by the 2026-11-14 audit:

* **Deferred updates (audit B03).** The auxiliary Adam is not stepped during the rollout: every
  ``act`` caches ``(depth, ground-truth heightmap)`` and, once a full rollout iteration
  (``num_steps_per_env`` calls) has been collected, the pairs are batched and TR-Net receives its
  supervised updates. This keeps the behaviour policy constant during sampling and removes the
  mid-rollout parameter drift the audit flagged.
* **Analytic ground truth (audit B01/B02).** The heightmap is sampled from the cached terrain
  heightfield (``instinct_mj.rl.terrain_sampler``), never from a ray grid: it is terrain-only (no
  self-hits) and has no missed rays.

The auxiliary optimizer's state is persisted next to the checkpoint (``<path>_trnet``) and restored
on load (audit B04).
"""

from __future__ import annotations

import os

import torch

from instinct_rl.runners import OnPolicyRunner


class StairsTrNetPPORunner(OnPolicyRunner):
    """``OnPolicyRunner`` that also trains the policy's TR-Net head with privileged heightmaps."""

    def __init__(self, *args, lr: float = 3e-4, aux_epochs: int = 2, aux_minibatch: int = 4096, **kwargs):
        super().__init__(*args, **kwargs)
        policy = self.alg.actor_critic
        self.trnet = getattr(policy, "encoders", None)
        self.trnet_block = None
        if self.trnet is not None:
            blocks = getattr(self.trnet, "_parallel_blocks", {})
            self.trnet_block = next((m for m in blocks.values() if hasattr(m, "last_heightmap")), None)
        self.trnet_opt = None
        if self.trnet_block is not None:
            params = [p for p in self.trnet_block.parameters() if p.requires_grad]
            self.trnet_opt = torch.optim.Adam(params, lr=lr)
            print(f"[trnet] supervising {type(self.trnet_block).__name__} with analytic heightfield GT")
        self.aux_epochs = int(aux_epochs)
        self.aux_minibatch = int(aux_minibatch)
        self._sampler = None
        self._aux_inputs: list[torch.Tensor] = []
        self._aux_gts: list[torch.Tensor] = []
        self._aux_step = 0
        self._trnet_n = 0
        self.trnet_loss = None

        original_act = self.alg.act
        runner = self

        def act_with_trnet(obs, critic_obs, *a, **kw):
            out = original_act(obs, critic_obs, *a, **kw)
            # capture the pair (no gradient work here); flush after a full rollout iteration
            with torch.inference_mode(False):
                runner._trnet_collect()
            return out

        self.alg.act = act_with_trnet

    # --------------------------------------------------------------------------------------------------
    def _unwrap_env(self):
        env = self.env
        while hasattr(env, "env") and not hasattr(env, "scene"):
            env = env.env
        return env

    def _privileged_heightmap(self) -> torch.Tensor | None:
        """Local heightmap under the robot, ``(N, 561)``, from the analytic terrain heightfield."""
        if self.trnet_block is None:
            return None
        env = self._unwrap_env()
        scene = getattr(env, "scene", None)
        if scene is None:
            return None
        if self._sampler is None:
            from instinct_mj.rl.terrain_sampler import TerrainSampler

            self._sampler = TerrainSampler(env, self.device)
        root = scene["robot"]
        p = root.data.root_link_pos_w
        yaw = root.data.heading_w
        return self._sampler.local_grid_rel(p[:, :2], p[:, 2], yaw)

    def _trnet_collect(self) -> None:
        if self.trnet_opt is None or self.trnet_block is None:
            return
        if getattr(self.trnet_block, "last_input", None) is None:
            return
        gt = self._privileged_heightmap()
        if gt is None:
            return
        self._aux_inputs.append(self.trnet_block.last_input)
        self._aux_gts.append(gt)
        self._aux_step += 1
        if self._aux_step >= getattr(self, "num_steps_per_env", 24):
            self._trnet_flush()

    def _trnet_flush(self) -> None:
        if not self._aux_inputs:
            self._aux_step = 0
            return
        inputs = torch.cat(self._aux_inputs, dim=0)
        gts = torch.cat(self._aux_gts, dim=0)
        self._aux_inputs, self._aux_gts = [], []
        self._aux_step = 0
        n = inputs.shape[0]
        total, count = 0.0, 0
        for _ in range(self.aux_epochs):
            perm = torch.randperm(n, device=inputs.device)
            for start in range(0, n, self.aux_minibatch):
                idx = perm[start : start + self.aux_minibatch]
                loss = self.trnet_block.supervised_step(inputs[idx], gts[idx], self.trnet_opt)
                if loss is not None:
                    total += loss * idx.numel()
                    count += idx.numel()
        if count:
            mean = total / count
            self._trnet_n += 1
            self.trnet_loss = mean if self.trnet_loss is None else 0.98 * self.trnet_loss + 0.02 * mean
            if self._trnet_n % 25 == 0:
                print(f"[trnet] it {self.current_learning_iteration} | heightmap MSE {self.trnet_loss:.5f}", flush=True)
            if hasattr(self, "writer_mp_add_scalar"):
                self.writer_mp_add_scalar("Loss/trnet_heightmap_mse", self.trnet_loss, self.current_learning_iteration)

    # --------------------------------------------------------------------------------------------------
    # audit B04: persist / restore the auxiliary optimizer state next to the checkpoint
    def save(self, path, infos=None):
        super().save(path, infos)
        if self.trnet_opt is not None:
            torch.save(
                {"trnet_opt": self.trnet_opt.state_dict(), "trnet_loss": self.trnet_loss},
                path + "_trnet",
            )

    def load(self, path):
        super().load(path)
        aux_path = path + "_trnet"
        if self.trnet_opt is not None and os.path.exists(aux_path):
            state = torch.load(aux_path, map_location=self.device)
            self.trnet_opt.load_state_dict(state["trnet_opt"])
            self.trnet_loss = state.get("trnet_loss")
