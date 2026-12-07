"""Capture terminal geometry before resetting; return normal auto-reset observations to viewers."""

import torch

from instinct_mj.envs import InstinctRlEnv

from . import mdp
from .terrain import geometry


class StairsSSREnv(InstinctRlEnv):
    ssr_bidirectional = False
    def __init__(self, cfg, device, **kwargs):
        cfg.auto_reset = False
        super().__init__(cfg, device, **kwargs)
        self.unified_terrain = cfg.observations["critic"].terms["state"].params.get("unified_terrain", False)
        self.flat_backward_reference = self.unified_terrain and any(
            buffer.group_index("flat_backward") >= 0
            for buffer in self.scene["motion_reference"].motion_buffers.values()
        )
        if self.action_manager.total_action_dim != 29:
            raise ValueError("SSR task requires 29 G1 action joints")

    def ssr_state(self):
        p = mdp.physical(self, include_privileged=False)
        geom = geometry(self)
        if self.unified_terrain:
            _, valid = geom.patch(p["sole"], p["foot_yaw"], geom.foot_offsets)
            p["hf_valid"] = valid.flatten(1)
        else:
            labels = geom.labels(p["root"], p["yaw"], p["sole"], p["foot_yaw"])
            p.update(hb_valid=labels["hb_valid"], hf_valid=labels["hf_valid"])
        p["groups"] = mdp.terrain_disc_groups(self)
        if self.flat_backward_reference:
            command = self.command_manager.get_term("base_velocity").vel_command_b[:, 0]
            p["groups"] = torch.where((p["groups"] == 0) & (command < 0), 2, p["groups"])
        p["levels"] = self.scene.terrain.terrain_levels
        return {k: v.detach().clone() for k, v in p.items()}

    def step(self, action):
        obs, reward, terminated, truncated, extras = super().step(action)
        # Reward sanity guard (2026-11-20 03:00). A rare physics glitch (a body teleporting on a fresh
        # tread, solver blow-up) turns the quadratic penalties into astronomically large values: the task
        # channel printed -4390 at iter 9942 and -1799 at iter 10082 (single iterations), and each such
        # step poisons that batch's advantages/value for the whole epoch. A legal per-step reward is
        # bounded by ~0.06 (raw total ~2.6 x dt 0.02), so clamp to +/-0.5 -- generous by 8x -- and drop
        # non-finite values, which carry no learning signal whatsoever.
        # MultiRewardManager hands back a DICT ({"rewards": tensor, ...}); the vecenv wrapper is what
        # turns it into the (num_envs, 1) tensor the runner sees. Clamp in place so every downstream
        # reader (wrapper, episode-return log, runner) sees the same value.
        raw = reward.get("rewards") if isinstance(reward, dict) else reward
        if torch.is_tensor(raw):
            bad = ~torch.isfinite(raw) | (raw.abs() > 0.5)
            if bool(bad.any()):
                n = getattr(self, "_ssr_reward_clipped", 0) + int(bad.sum())
                self._ssr_reward_clipped = n
                torch.nan_to_num_(raw, nan=0.0, posinf=0.0, neginf=0.0)
                raw.clamp_(-0.5, 0.5)
        # These flags belong to manager buffers. Preserve both independently: a fall
        # on the last episode step can be a true termination AND a timeout.
        terminated, truncated = terminated.clone(), truncated.clone()
        payload = mdp.physical(self, include_privileged=False)
        # Only fields consumed after auto-reset need a snapshot. The next
        # observation already carries depth and AMP for the next transition.
        payload = {key: payload[key].detach().clone()
                   for key in ("root", "sole", "foot_yaw", "contact")}
        critic = obs["critic"]
        payload["observations"] = {
            "critic": critic.clone() if torch.is_tensor(critic) else {
                name: value.clone() for name, value in critic.items()
            }
        }
        if self.ssr_bidirectional:
            payload["proprio_history"] = obs["policy"]["proprio_history"].clone()
        if self.unified_terrain:
            payload["amp_valid"] = obs["amp_valid"]["valid"].flatten().clone()
        payload["terminated"] = terminated
        payload["truncated"] = truncated
        payload["episode_length"] = self.episode_length_buf.clone()
        self.capture_terminal(payload)
        extras = dict(extras)
        # Independent tread-advance counter for the curriculum (see mdp.update_tread_advance).
        try:
            from instinct_mj.rl.stairs_ssr import mdp as _ssr_mdp

            _ssr_mdp.update_tread_progress(self)
        except Exception:  # noqa: BLE001 - bookkeeping must never break a training step
            pass
        done = terminated | truncated
        counts = getattr(self, "_ssr_termination_counts", None)
        if counts is not None:
            for name, count in counts.items():
                count.add_(self.termination_manager.get_term(name).sum())
        if done.any():
            done_ids = done.nonzero(as_tuple=False).flatten()
            # remember failure terminations for the curriculum (a fall must never promote)
            failed = getattr(self, "_last_failed_termination", None)
            if failed is None or failed.shape[0] != self.num_envs:
                failed = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
                self._last_failed_termination = failed
            failed.zero_()
            failed[done_ids] = terminated[done_ids]
            # Episode-level counters restart with the episode -- but the curriculum runs *inside*
            # self.reset() below and needs the finished episode's count, so snapshot it first.
            # (Audit 2026-11-16: zeroing before the reset made the curriculum read 0 forever, which is
            # why Curriculum/level stayed at 0 for 1500 iterations despite nonzero valid_step.)
            gain = getattr(self, "_tread_gain", None)
            if gain is not None:
                last_g = getattr(self, "_tread_gain_last", None)
                if last_g is None or last_g.shape != gain.shape:
                    last_g = torch.full_like(gain, -1.0e9)
                    self._tread_gain_last = last_g
                last_g[done_ids] = gain[done_ids]
                gain[done_ids] = -1.0e9
                # a new episode re-establishes ITS OWN spawn tread on the next step (per-env mask)
                mask = getattr(self, "_tread_reset_mask", None)
                if mask is None or mask.shape != gain.shape:
                    mask = torch.zeros_like(gain, dtype=torch.bool)
                mask[done_ids] = True
                self._tread_reset_mask = mask
            count = getattr(self, "_valid_step_count", None)
            if count is not None:
                last = getattr(self, "_valid_step_last", None)
                if last is None or last.shape != count.shape:
                    last = torch.zeros_like(count)
                    self._valid_step_last = last
                last[done_ids] = count[done_ids]
                count[done_ids] = 0.0
            self.recorder_manager.record_pre_reset(done_ids)
            # Audit 2026-11-15 §6.1: ``CommandTerm.compute(dt=0, env_ids=...)`` still calls
            # ``_update_metrics`` for *every* environment, so a partial reset inflated
            # ``tracking_exp_vel_xy`` to 1.53 and ``command_nonzero_ratio`` to 1.24 (both must be <=1)
            # and corrupted the curriculum inputs. Snapshot the metrics of the non-resetting envs and
            # restore them after the reset, so only real control transitions are counted.
            command = self.command_manager.get_term("base_velocity")
            keep = ~done
            snapshot = {}
            for key, value in command.metrics.items():
                if torch.is_tensor(value) and value.shape[0] == self.num_envs:
                    snapshot[key] = value.clone()
            obs, reset_extras = self.reset(env_ids=done_ids)
            for key, value in snapshot.items():
                current = command.metrics.get(key)
                if torch.is_tensor(current) and current.shape == value.shape:
                    command.metrics[key] = torch.where(
                        keep.reshape((-1,) + (1,) * (value.dim() - 1)),
                        value,
                        current,
                    )
            extras.setdefault("log", {}).update(reset_extras.get("log", {}))
            extras["ssr_episode_log"] = dict(reset_extras.get("log", {}))
        extras["ssr_terminal"] = payload
        return obs, reward, terminated, truncated, extras

    def capture_terminal(self, payload):
        pass


class BidirectionalStairsSSREnv(StairsSSREnv):
    ssr_bidirectional = True

    def capture_terminal(self, payload):
        command = self.command_manager.get_term("base_velocity")
        if "route_completed" in self.termination_manager.active_terms:
            payload["route_completed"] = self.termination_manager.get_term("route_completed").clone() & ~payload["terminated"]
        if getattr(command, "curriculum", None) is None:
            return
        for name in ("phase", "progress", "furthest", "lateral", "difficulty", "steps",
                     "treads_out", "treads_back", "edge_direction", "forward_only"):
            payload["route_" + name] = getattr(command, name).clone()
