"""Integrated SSR runner for instinct-train/play (MuJoCo G1, not Isaac Gym X2)."""

import json
import os
import time

DR_RAMP_ITERATIONS = 3000   # ramp length once it starts
DR_RAMP_START = 1500        # iterations of CLEAN training before the sim2real noise starts at all
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .algorithm import SSRAlgorithm
from .config import SSRConfig
from .foothold import ContactTargets
from .terrain import geometry


def packed(group):
    if isinstance(group, torch.Tensor):
        return group.flatten(1)
    return torch.cat([v.flatten(1) for v in group.values()], -1)


class DeploymentPolicy(nn.Module):
    """Explicit recurrent state; callers must zero hidden on each environment reset."""

    def __init__(self, perception, actor):
        super().__init__()
        self.perception = perception
        self.actor = actor

    def forward(self, proprio_history, depth, hidden):
        z, v, next_hidden, _ = self.perception(proprio_history, depth, hidden)
        actions = self.actor(torch.cat((proprio_history[:, -1], z, v), -1))
        hf = self.perception.foot_decoder(z[:, :16]).reshape(-1, 2, 10, 5)
        hb = self.perception.base_decoder(z[:, 16:32]).reshape(-1, 18, 10)
        return actions, next_hidden, hb, hf, v


class StairsSSRRunner:
    checkpoint_format = "g1-stairs-ssr-v1"
    config_class = SSRConfig

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        if (
            torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            raise ValueError(
                "Stairs SSR runner currently supports single-GPU vectorized training only"
            )
        self.env, self.base = env, env.unwrapped
        self.device = torch.device(device)
        self.train_cfg = train_cfg
        self.cfg = self.config_class(**train_cfg.get("ssr", {}))
        self.joint_names = list(self.base.scene["robot"].joint_names)
        if env.num_actions != 29:
            raise ValueError("SSR requires G1 29 actions")
        fmt = env.get_obs_format()
        amp_dim = self.cfg.amp_frame_dim * self.cfg.amp_history
        expected = {
            "policy": 2064,
            "critic": getattr(self.cfg, "critic_dim", 399),
            "amp_policy": amp_dim,       # (s_t, s_t+1) body-state pair
            "amp_reference": amp_dim,
            "amp_valid": 1,
        }
        for group, size in expected.items():
            actual = sum(
                int(torch.tensor(shape).prod()) for shape in fmt[group].values()
            )
            if actual != size:
                raise ValueError(
                    f"{group}: expected {size}, got {actual}; use the SSR env config"
                )
        self.alg = SSRAlgorithm(self.joint_names, self.cfg, device)
        self.hidden = torch.zeros(env.num_envs, self.alg.perception.hidden_dim, device=device)
        self.targets = None
        self.current_learning_iteration = 0
        self.num_steps_per_env = int(train_cfg.get("num_steps_per_env", 24))
        self.log_dir = Path(log_dir) if log_dir else None
        self.writer = None
        if self.log_dir:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(str(self.log_dir))
        self._observations = None
        self.git_repos = []
        self.episode_logs = []
        self.profile_memory = self.device.type == "cuda" and os.getenv("INSTINCT_SSR_PROFILE_MEMORY") == "1"
        self.memory_peak_reserved = 0
        self.memory_snapshot("runner_init")

    def after_training_phase(self, phase):
        profiler = getattr(self, "performance_profiler", None)
        if profiler is not None:
            profiler.phase(phase.rsplit(" ", 1)[-1])
        self.memory_snapshot(phase)

    def memory_snapshot(self, phase):
        if not self.profile_memory:
            return
        torch.cuda.synchronize(self.device)
        free, total = torch.cuda.mem_get_info(self.device)
        allocated = torch.cuda.memory_allocated(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        peak = torch.cuda.max_memory_allocated(self.device)
        peak_reserved = torch.cuda.max_memory_reserved(self.device)
        self.memory_peak_reserved = max(self.memory_peak_reserved, peak_reserved)
        mib = 1024 ** 2
        print(
            f"[SSR memory] {phase} allocated={allocated / mib:.1f} MiB "
            f"reserved={reserved / mib:.1f} MiB peak_allocated={peak / mib:.1f} MiB "
            f"peak_reserved={peak_reserved / mib:.1f} MiB device_used={(total - free) / mib:.1f} MiB",
            flush=True,
        )
        torch.cuda.reset_peak_memory_stats(self.device)

    def add_git_repo_to_log(self, path):
        self.git_repos.append(str(path))

    @torch.no_grad()
    def rollout_step(self, obs, critic_obs):
        data = self.base.ssr_state()
        actor, h = self.alg.encode(obs, self.hidden)
        dist = self.alg.actor_critic.distribution(actor)
        action = dist.sample()
        logp = dist.log_prob(action).sum(-1)
        value = self.alg.actor_critic.value(critic_obs)
        mirror_value = self.alg.actor_critic.value(self.alg.mirror.critic(critic_obs))
        rf, _rho = geometry(self.base).guidance(
            self.alg.foothold,
            critic_obs,
            action,
            data["root"],
            data["yaw"],
            data["sole"],
            data["foot_yaw"],
            data["contact"],
            data["levels"],
            self.targets.seen,
            self.cfg,
        )
        amp = self._observations["amp_policy"]
        reference = self._observations["amp_reference"]
        amp_valid = self._observations["amp_valid"].flatten().bool()
        rs = self.alg.discriminators.reward(amp, data["groups"])
        additional = self.rollout_labels(obs, data, h)
        self.targets.add_queries(
            critic_obs, action, data["root"], data["yaw"], data["contact"]
        )
        next_obs, task_reward, done, extras = self.env.step(action)
        if "ssr_terminal" not in extras:
            raise RuntimeError(
                "SSR requires StairsSSREnv terminal geometry before auto-reset"
            )
        terminal = extras["ssr_terminal"]
        terminal_state = packed(terminal["observations"]["critic"])
        # All rewards use the same time-unit convention as the task reward manager.
        scale = self.base.step_dt if self.base.cfg.scale_rewards_by_dt else 1.0
        reward = torch.stack((task_reward.sum(-1), rf * scale, rs * scale), -1)
        done = done.bool()
        self.complete_rollout_labels(additional, terminal, done, rs)
        reward[:, -1] = rs * scale
        terminated = terminal["terminated"] | terminal.get("route_completed", torch.zeros_like(done))
        if self.base.cfg.is_finite_horizon:
            terminated = terminated | terminal["truncated"]
        if "ssr_episode_log" in extras:
            log = {
                k: float(v) for k, v in extras["ssr_episode_log"].items()
                if isinstance(v, (float, int)) or (torch.is_tensor(v) and v.numel() == 1)
            }
            self.episode_logs.append((int(done.sum()), log))
        nv = self.alg.actor_critic.value(terminal_state)
        mnv = self.alg.actor_critic.value(self.alg.mirror.critic(terminal_state))
        hg, valid = geometry(self.base).patch(
            terminal["sole"], terminal["foot_yaw"], geometry(self.base).foot_offsets
        )
        support = (
            valid
            & (
                (hg - terminal["sole"][..., 2, None]).abs()
                < self.cfg.support_height_tolerance
            )
        ).any(-1)
        contact_boundary = done
        if getattr(self.cfg, "unified_terrain", False):
            next_command = terminal["proprio_history"].reshape(self.env.num_envs, 8, 96)[:, -1, 6]
            contact_boundary = done | (actor[:, 6].sign() != next_command.sign())
        self.targets.observe(
            terminal["sole"][..., :2], terminal["contact"], support, contact_boundary
        )
        self.hidden = h.detach().masked_fill(done[:, None], 0)
        record = {
            "observation": obs.to(torch.float16),
            "actor": actor,
            "state": critic_obs,
            "action": action,
            "logp": logp,
            "mean": dist.loc,
            "std": dist.scale,
            "value": value,
            "mirror_value": mirror_value,
            "next_value": nv,
            "mirror_next_value": mnv,
            "reward": reward,
            "done": done,
            "terminated": terminated,
            "episode_length": terminal["episode_length"],
            "next_proprio": terminal_state[:, :96],
            "next_valid": ~done,
            "velocity": critic_obs[:, 96:99],
            "hb": critic_obs[:, 119:299],
            "hf": critic_obs[:, -100:],
            "amp_policy": amp,
            "amp_reference": reference,
            "amp_valid": amp_valid,
            "groups": data["groups"],
            **({"hb_valid": data["hb_valid"]} if "hb_valid" in data else {}),
            "hf_valid": data["hf_valid"],
            **additional,
        }
        self._observations = extras["observations"]
        return next_obs, extras["observations"]["critic"], record

    def rollout_labels(self, obs, data, hidden):
        return {}

    def complete_rollout_labels(self, labels, terminal, done, style_reward):
        pass

    def rollout_storage_device(self, key):
        return self.device

    @torch.no_grad()
    def collect(self):
        self.episode_logs = []
        if self.targets is None:
            self.targets = ContactTargets(self.env.num_envs, self.cfg, self.device)
        if self._observations is None:
            obs, extras = self.env.get_observations()
            self._observations = extras["observations"]
        else:
            obs = self._observations["policy"]
        critic = self._observations["critic"]
        start = self.hidden.detach().clone()
        batch = {}
        offloaded = set()
        self.alg.models.eval()
        for step in range(self.num_steps_per_env):
            try:
                obs, critic, record = self.rollout_step(obs, critic)
            except RuntimeError as exc:
                if self.profile_memory:
                    exc.add_note(f"SSR rollout failed at step {step + 1}/{self.num_steps_per_env}")
                raise
            for key, value in record.items():
                if key in ("hb", "hf", "velocity"):
                    # These are exact slices of the already stored critic state.
                    continue
                if step == 0:
                    device = self.rollout_storage_device(key)
                    if device.type == "cpu" and value.is_cuda:
                        offloaded.add(key)
                    batch[key] = torch.empty(
                        (self.num_steps_per_env, *value.shape), dtype=value.dtype,
                        device=device, pin_memory=key in offloaded,
                    )
                batch[key][step].copy_(value, non_blocking=key in offloaded)
        if offloaded:
            torch.cuda.current_stream(self.device).synchronize()
        batch["initial_hidden"] = start
        if self.profile_memory:
            nbytes = sum(value.nbytes for value in batch.values())
            host = sum(batch[key].nbytes for key in offloaded)
            print(f"[SSR memory] rollout_storage={nbytes / (1024 ** 2):.1f} MiB "
                  f"host_offload={host / (1024 ** 2):.1f} MiB", flush=True)
        return batch

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if os.environ.get("INSTINCT_SSR_PROFILE_DETAIL") == "1":
            from .profiling import SSRProfiler

            self.performance_profiler = SSRProfiler(self)
            self.alg.profile_gradients = True
            try:
                with self.performance_profiler.instrument():
                    self._learn(num_learning_iterations, init_at_random_ep_len)
            finally:
                self.performance_profiler = None
                self.alg.profile_gradients = False
        else:
            self._learn(num_learning_iterations, init_at_random_ep_len)

    def prediction_batch(self, batch):
        return batch

    def schedule_iteration(self, iteration):
        return iteration + 1

    def _learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=self.env.max_episode_length
            )
        start = self.current_learning_iteration
        try:
            for iteration in range(start, start + num_learning_iterations):
                t = time.monotonic()
                # Domain-randomisation ramp (2026-11-18 23:50): full-strength proprio/depth noise from the
                # first iteration cost the locomotion badly (flat dx 3.1 -> 1.1 m, stairs 7/8 -> 1/8).
                # Fade it in from 0.3 to 1.0 over DR_RAMP iterations so the gait can (re)form first.
                # Measured 2026-11-19 01:30: any non-zero noise from the start keeps the stairs below
                # the v57 baseline (6/8). So the capability is rebuilt clean first, then the noise fades
                # in: 1500 clean iterations, then 0 -> 1 over the next 3000.
                elapsed = iteration + 1
                schedule_step = self.schedule_iteration(iteration)
                dr = min(1.0, max(0.0, (schedule_step - DR_RAMP_START) / max(1, DR_RAMP_ITERATIONS)))
                self.base.unwrapped._ssr_dr_scale = dr
                # 2026-11-19 18:45: style warm-up (see algorithm.update_ppo). 0 -> 1 over the first
                # STYLE_WARMUP iterations so a re-initialised discriminator cannot rewrite the gait.
                warm = float(os.environ.get("INSTINCT_SSR_STYLE_WARMUP", "800"))
                self.alg.style_scale = min(1.0, schedule_step / max(warm, 1.0)) if warm > 0 else 1.0
                self.after_training_phase(f"iter={elapsed} before_rollout")
                batch = self.collect()
                self.after_training_phase(f"iter={elapsed} rollout")
                self.alg.models.train()
                prediction = self.prediction_batch(batch)
                metrics = self.alg.update(
                    batch, self.targets, self.after_training_phase, prediction
                )
                del prediction
                self.current_learning_iteration = iteration + 1
                metrics["Train/style_scale"] = self.alg.style_scale
                metrics["Train/domain_randomization_scale"] = dr
                self.after_update(batch, metrics)
                for k, name in enumerate(("task", "foothold", "style")):
                    metrics["Reward/" + name] = batch["reward"][..., k].mean().item()
                metrics["Curriculum/level"] = (
                    self.base.scene.terrain.terrain_levels.float().mean().item()
                )
                metrics["Train/terminated_fraction"] = (
                    batch["terminated"].float().mean().item()
                )
                if batch["done"].any():
                    metrics["Train/episode_length_steps"] = (
                        batch["episode_length"][batch["done"]].float().mean().item()
                    )
                    metrics["Train/episode_length_s"] = metrics["Train/episode_length_steps"] * self.base.step_dt
                del batch
                self.after_iteration(metrics)
                self.after_training_phase(f"iter={elapsed} released")
                # Preserve reward-term and termination diagnostics from the existing managers.
                totals, counts = defaultdict(float), defaultdict(int)
                for count, log in self.episode_logs:
                    for key, value in log.items():
                        totals[key] += count * value
                        counts[key] += count
                metrics.update({k: totals[k] / counts[k] for k in totals})
                profiler = getattr(self, "performance_profiler", None)
                if profiler is not None:
                    metrics.update(profiler.report())
                metrics["Train/seconds"] = time.monotonic() - t
                metrics["Train/environment_steps_per_s"] = (
                    self.env.num_envs * self.num_steps_per_env / metrics["Train/seconds"]
                )
                if self.writer:
                    for name, value in metrics.items():
                        self.writer.add_scalar(name, value, iteration + 1)
                if (iteration + 1) % int(self.train_cfg.get("log_interval", 1)) == 0:
                    reward_context = " ".join(
                        f"{label}={metrics[key]:.4g}"
                        for label, key in (
                            ("style_when_active", "AMP/style_reward_when_active"),
                            ("style_active_fraction", "AMP/style_active_fraction"),
                            ("style_weight_scale", "Train/style_scale"),
                            ("episode_length_s", "Train/episode_length_s"),
                            ("fall_rate", "Termination/fall_rate"),
                            ("forward_velocity_mae", "Tracking/forward_velocity_error"),
                        )
                        if key in metrics
                    )
                    print(
                        f"[SSR] iter {iteration + 1} task={metrics['Reward/task']:.4f} foothold={metrics['Reward/foothold']:.4f} "
                        f"style={metrics['Reward/style']:.4f} {reward_context} labels={self.targets.seen} "
                        f"time={metrics['Train/seconds']:.2f}s fps={metrics['Train/environment_steps_per_s']:.0f}",
                        flush=True,
                    )
                    episode_rewards = " ".join(
                        f"{key.removeprefix('Episode_Reward/').removesuffix('/sum')}={value:.4g}"
                        for key, value in sorted(metrics.items())
                        if key.startswith("Episode_Reward/") and key.endswith("/sum")
                    )
                    if episode_rewards:
                        print(f"[SSR] iter {iteration + 1} episode_reward_sums {episode_rewards}", flush=True)
                    if "Prediction/terrain_reconstruction_loss" in metrics:
                        prediction_log = " ".join(
                            f"{key}={metrics[f'Prediction/{key}']:.5g}"
                            for key in (
                                "terrain_reconstruction_loss", "front_map_rmse", "rear_map_rmse",
                                "history_visible_rear_map_rmse", "tbptt_steps", "sequences",
                                "micro_batches", "optimizer_steps", "gru_gradient_norm",
                            )
                            if f"Prediction/{key}" in metrics
                        )
                        print(f"[SSR] iter {iteration + 1} prediction {prediction_log}", flush=True)
                if (
                    self.log_dir
                    and (iteration + 1) % int(self.train_cfg.get("save_interval", 1000))
                    == 0
                ):
                    self.save_iteration(iteration + 1)
            if self.log_dir:
                self.save_iteration(self.current_learning_iteration)
        except KeyboardInterrupt:
            if self.log_dir:
                self.save(self.log_dir / "model_interrupted.pt")
            raise
        finally:
            if self.writer:
                self.writer.flush()

    def save_iteration(self, iteration):
        self.save(self.log_dir / f"model_{iteration}.pt")

    def save(self, path, infos=None):
        terrain = self.base.scene.terrain
        state = {
            "format": self.checkpoint_format,
            "model_state_dict": self.alg.models.state_dict(),
            "optimizers": {k: v.state_dict() for k, v in self.alg.optimizers.items()},
            "iter": self.current_learning_iteration,
            "ssr_config": asdict(self.cfg),
            "joint_names": self.joint_names,
            "infos": infos,
            "curriculum": {
                "common_step_counter": self.base.common_step_counter,
                "levels": terrain.terrain_levels.cpu(),
                "types": terrain.terrain_types.cpu(),
            },
            "contact_targets": self.targets.state_dict()
            if self.targets is not None
            else None,
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all()
            if self.device.type == "cuda"
            else [],
        }
        state.update(self.checkpoint_metadata())
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        torch.save(state, temporary)
        os.replace(temporary, path)

    def after_update(self, batch, metrics):
        pass

    def after_iteration(self, metrics):
        pass

    def checkpoint_metadata(self):
        return {}

    def load(self, path, load_optimizer=True, **kwargs):
        state = torch.load(path, map_location=self.device, weights_only=True)
        if state.get("format") != self.checkpoint_format:
            raise ValueError(
                "This is not a G1 SSR checkpoint. Legacy TR-Net PPO weights have incompatible observations/networks; start a new SSR run."
            )
        if state["joint_names"] != self.joint_names:
            raise ValueError(
                "Checkpoint G1 joint ordering differs from this environment"
            )
        # The AMP feature layout can change (e.g. adding leg velocities 2026-11-18). The discriminators
        # are the only consumers of those features, so when their tensors do not match the current
        # shapes we keep every other module (encoder / actor / critics / foothold) and let the
        # discriminators start from scratch: a warm policy restart instead of a full retrain.
        model_state = state["model_state_dict"]
        own = self.alg.models.state_dict()
        mismatched = [
            k for k, v in model_state.items()
            if k in own and hasattr(v, "shape") and v.shape != own[k].shape
        ]
        if mismatched and not all(k.startswith("discriminators.") for k in mismatched):
            raise ValueError(
                "Checkpoint tensor shapes differ outside the discriminators: "
                + ", ".join(sorted(mismatched)[:4])
            )
        if mismatched:
            model_state = {k: v for k, v in model_state.items() if not k.startswith("discriminators.")}
            print(
                f"[SSR] AMP discriminator layout changed ({len(mismatched)} tensors); "
                "re-initialising the discriminators and keeping the policy."
            )
        self.alg.models.load_state_dict(model_state, strict=False)
        restore_training = load_optimizer and self.log_dir is not None
        if restore_training:
            # Architecture/dimension mismatches must always fail. A *rule* field (e.g. the guidance
            # gate) can be changed on purpose; the escape hatch makes that an explicit opt-in instead
            # of forcing a from-scratch restart that would throw away the trained weights.
            tolerant = os.environ.get("INSTINCT_SSR_RESUME_TOLERANT", "0") == "1"
            if state["ssr_config"] != asdict(self.cfg) and not tolerant:
                raise ValueError(
                    "SSR resume config differs from checkpoint; use matching agent.yaml, "
                    "INSTINCT_SSR_RESUME_TOLERANT=1 (rule-only change) or load_optimizer=False"
                )
            for k, opt in self.alg.optimizers.items():
                if mismatched and k == "discriminators":
                    continue        # fresh parameters -> the stored moments are meaningless
                opt.load_state_dict(state["optimizers"][k])
        self.current_learning_iteration = state["iter"]
        if restore_training:
            _restart_terrain_levels = True
        else:
            _restart_terrain_levels = False
        if restore_training:
            curriculum = state["curriculum"]
            terrain = self.base.scene.terrain
            self.base.common_step_counter = int(curriculum["common_step_counter"])
            # NOTE: the level-0 restart above runs BEFORE this block, so the checkpoint's levels are
            # copied back here. Zero them after the copy instead (kept for clarity, see the block below).
            restart_levels = True
            if len(curriculum["types"]) == self.env.num_envs:
                terrain.terrain_types.copy_(curriculum["types"])
                terrain.terrain_levels.copy_(curriculum["levels"])
            else:
                # Env-count change (e.g. scaling 2048 -> 4096, user directive 2026-11-17): copy the
                # *curriculum distribution* instead of the exact per-env table. Every column keeps its
                # share of environments and the difficulty histogram is preserved, so the larger run
                # continues at the same curriculum state rather than restarting it.
                import numpy as _np

                src_types = curriculum["types"].cpu().numpy().astype(_np.int64)
                src_levels = curriculum["levels"].cpu().numpy().astype(_np.int64)
                n = self.env.num_envs
                _rng = _np.random.default_rng(0)
                pick = _rng.integers(0, len(src_types), size=n)
                terrain.terrain_types.copy_(
                    torch.as_tensor(src_types[pick], device=terrain.terrain_types.device)
                )
                terrain.terrain_levels.copy_(
                    torch.as_tensor(src_levels[pick], device=terrain.terrain_levels.device)
                )
            origins = terrain.terrain_origins[
                terrain.terrain_levels, terrain.terrain_types
            ]
            terrain.env_origins.copy_(origins)
            self.base.scene.env_origins.copy_(origins)
            # Reinitialize physical episodes without evaluating their stale pre-load positions.
            manager = self.base.curriculum_manager
            compute = manager.compute
            try:
                manager.compute = lambda *a, **kw: None
                self.env.reset()
            finally:
                manager.compute = compute
            self.targets = ContactTargets(self.env.num_envs, self.cfg, self.device)
            if state["contact_targets"] is not None:
                self.targets.load_state_dict(state["contact_targets"])
            torch.set_rng_state(state["torch_rng"].cpu())
            if self.device.type == "cuda" and state["cuda_rng"]:
                torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda_rng"]])
        # Curriculum restart (2026-11-19 03:50, after the checkpoint copy so it takes effect): every
        # resume inherited the checkpoint's terrain levels (3-5.8) while the policy can only climb level
        # 0-1. With the now-honest curriculum every env then spent its first hundreds of episodes
        # failing on terrain it cannot handle, which degraded the gait (measured: 6/8 -> 0/8 in 330
        # iterations with clean observations). Levels are reset to 0 so the curriculum rebuilds from the
        # policy's real ability; ``_restart_terrain_levels`` is set when a checkpoint was restored.
        if "_restart_terrain_levels" in locals() and _restart_terrain_levels:
            try:
                terrain = self.base.scene.terrain
                terrain.terrain_levels[:] = 0
                terrain.env_origins[:] = terrain.terrain_origins[
                    terrain.terrain_levels, terrain.terrain_types
                ]
                print("[SSR] terrain curriculum restarted at level 0 (resume).")
            except Exception as exc:  # noqa: BLE001
                print(f"[SSR] could not restart the terrain curriculum: {exc}")
        self.hidden.zero_()
        self._observations = None
        return state.get("infos")

    def get_inference_policy(self, device=None):
        device = self.device if device is None else torch.device(device)
        self.alg.models.to(device).eval()
        hidden = torch.zeros(self.env.num_envs, self.alg.perception.hidden_dim, device=device)

        @torch.no_grad()
        def policy(obs):
            nonlocal hidden
            hidden = hidden.masked_fill((self.env.episode_length_buf.to(device) == 0)[:, None], 0)
            actor, hidden = self.alg.encode(obs.to(device), hidden)
            return self.alg.actor_critic(actor)

        return policy

    def export_as_onnx(self, obs, export_model_dir, **kwargs):
        output = Path(export_model_dir)
        output.mkdir(parents=True, exist_ok=True)
        model = self.deployment_policy().eval()
        inputs = (
            torch.zeros(1, 8, 96, device=self.device),
            torch.zeros(1, 1, 36, 36, device=self.device),
            torch.zeros(1, self.alg.perception.hidden_dim, device=self.device),
        )
        names = [
            "proprio_history",
            "depth",
            "hidden_in",
            "action",
            "hidden_out",
            "height_base",
            "height_feet",
            "velocity",
        ]
        names.extend(self.extra_deployment_outputs())
        torch.onnx.export(
            model,
            inputs,
            output / "ssr_policy.onnx",
            input_names=names[:3],
            output_names=names[3:],
            dynamic_axes={n: {0: "batch"} for n in names},
            opset_version=17,
            dynamo=False,
        )
        (output / "ssr_contract.json").write_text(
            json.dumps(
                {
                    "joint_names": self.joint_names,
                    "history_order": "oldest_to_newest",
                    "raw_depth": [360, 640],
                    "resize": [36, 64],
                    "crop_columns": [14, 50],
                    "depth_range_m": [0.0, 2.5],
                    "normalized_depth_range": [0.0, 1.0],
                    "proprio_order": [
                        "base_angular_velocity * 0.25 (3)",
                        "projected_gravity (3)",
                        "command_vx_vy_yaw_rate (3)",
                        "joint_position - default_joint_position (29)",
                        "(joint_velocity - default_joint_velocity) * 0.05 (29)",
                        "previous_raw_policy_action (29)",
                    ],
                    "hidden_reset": "zero hidden for each reset environment",
                    "body_map_shape": [18, 10],
                    "foot_map_shape": [2, 10, 5],
                    "map_convention": "x then y; ground_z minus root/sole_z; feet left then right",
                    **self.extra_deployment_contract(),
                },
                indent=2,
            )
        )

    def deployment_policy(self):
        return DeploymentPolicy(self.alg.perception, self.alg.actor_critic)

    def extra_deployment_outputs(self):
        return []

    def extra_deployment_contract(self):
        return {}
