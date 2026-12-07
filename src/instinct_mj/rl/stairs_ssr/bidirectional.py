"""Single-task bidirectional SSR runner and checkpoint migration."""

from copy import deepcopy
from dataclasses import asdict
import math
import time

import torch

from .config import BidirectionalSSRConfig
from .curriculum import BidirectionalCurriculumCfg, BidirectionalCurriculumManager
from .memory import CameraCoverage, edge_totals, masked_mean
from .runner import DeploymentPolicy, StairsSSRRunner
from .route import FINISH, bidirectional_style_pair, forward_style_pair
from .sequence_buffer import AuxiliarySequences
from .terrain import geometry


class BidirectionalDeploymentPolicy(DeploymentPolicy):
    def __init__(self, perception, actor, rear_shape):
        super().__init__(perception, actor)
        self.rear_shape = rear_shape

    def forward(self, proprio_history, depth, hidden):
        z, velocity, next_hidden, _ = self.perception(proprio_history, depth, hidden)
        rear = self.perception.rear_head(next_hidden)
        action = self.actor(torch.cat((proprio_history[:, -1], z, velocity, rear), -1))
        hb = self.perception.base_decoder(z[:, 16:32]).reshape(-1, 18, 10)
        hf = self.perception.foot_decoder(z[:, :16]).reshape(-1, 2, 10, 5)
        hr = self.perception.rear_decoder(rear).reshape(-1, *self.rear_shape)
        return action, next_hidden, hb, hf, velocity, hr


class BidirectionalSSRRunner(StairsSSRRunner):
    checkpoint_format = "g1-stairs-ssr-bidirectional-v1"
    config_class = BidirectionalSSRConfig

    def __init__(self, env, train_cfg, log_dir=None, device="cpu", **kwargs):
        if train_cfg.get("ppo_rollout_steps") is not None:
            train_cfg = dict(train_cfg, num_steps_per_env=train_cfg["ppo_rollout_steps"])
        super().__init__(env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        self.curriculum = BidirectionalCurriculumManager(
            BidirectionalCurriculumCfg(**train_cfg.get("bidirectional_curriculum", {}))
        )
        self.curriculum.unified = self.cfg.unified_terrain
        if self.cfg.unified_terrain:
            self.curriculum.difficulty = 0
        self.coverage = CameraCoverage(self.base, track_current=self.cfg.unified_terrain)
        self.teacher_perception = None
        self.teacher_actor = None
        self.teacher_hidden = None
        self.teacher_ready = None
        self.mode = train_cfg.get("ssr_mode")
        self._training_initialized = False
        self.best_forward = -1.0
        self.best_bidirectional = (-1, -1.0)
        self.baseline_forward = None
        self.window_totals = {}
        self.eval_env = None
        self.command = self.base.command_manager.get_term("base_velocity")
        if self.num_steps_per_env < 1 or (self.log_dir and env.num_envs < 2):
            raise ValueError("Bidirectional training requires positive rollout length and at least two environments")
        self.memory_config = {
            key: train_cfg[key] for key in (
                "ppo_rollout_steps", "memory_sequence_length", "memory_sequences_per_update",
                "memory_micro_batch", "memory_burn_in_steps", "memory_update_interval",
            ) if key in train_cfg
        }
        self.memory_sequences = None
        self.control_step_offset = 0
        self.schedule_reference_steps = self.num_steps_per_env
        if self.memory_config.get("ppo_rollout_steps") is not None:
            length = self.memory_config["memory_sequence_length"]
            count = self.memory_config["memory_sequences_per_update"]
            burn_in = self.memory_config["memory_burn_in_steps"]
            micro = self.memory_config["memory_micro_batch"]
            if length < self.num_steps_per_env or length % self.num_steps_per_env:
                raise ValueError("memory_sequence_length must be a multiple of ppo_rollout_steps")
            if not 0 <= burn_in < length or min(count, micro) < 1:
                raise ValueError("Invalid auxiliary sequence count, microbatch, or burn-in")
            update_interval = self.memory_config.get("memory_update_interval")
            if self.cfg.unified_terrain:
                if self.cfg.tbptt_steps != length:
                    raise ValueError("Unified training requires tbptt_steps == memory_sequence_length")
                update_interval = length // self.num_steps_per_env if update_interval is None else update_interval
                if update_interval < 1:
                    raise ValueError("memory_update_interval must be positive")
                length += burn_in
            self.memory_sequences = AuxiliarySequences(length, count, burn_in, update_interval=update_interval)
            self.schedule_reference_steps = 128
            self.alg.memory_micro_batch = micro
            batches = max(1, math.ceil(self.cfg.mini_batches * self.num_steps_per_env / 128))
            self.alg.ppo_minibatches = batches
            self.alg.auxiliary_minibatches = batches
        self._configure_optimizers()
        self._apply_freeze()

    def _configure_optimizers(self):
        perception = self.alg.perception
        original, rear = [], []
        for name, parameter in perception.named_parameters():
            (rear if name.startswith("rear_") else original).append(parameter)
        self.alg.optimizers["prediction"] = torch.optim.Adam([
            {"params": rear, "name": "rear"},
            {"params": original, "name": "original_perception"},
        ], lr=self.cfg.learning_rate)

    def _apply_freeze(self):
        # Stage 0 learns the full forward policy. Negative commands activate the
        # residual only after promotion, and the frozen teacher is a separate copy.
        if self.cfg.unified_terrain:
            return
        self.alg.actor_critic.residual.requires_grad_(self.curriculum.stage >= 1)
        _, original = self.alg.optimizers["prediction"].param_groups
        original["lr"] = self.cfg.learning_rate * (
            self.cfg.perception_lr_scale if self.curriculum.stage >= 2 else 1.0
        )

    def _build_teacher(self):
        self.teacher_perception = deepcopy(self.alg.perception).eval().requires_grad_(False)
        self.teacher_actor = deepcopy(self.alg.actor_critic).eval().requires_grad_(False)
        self.teacher_hidden = torch.zeros_like(self.hidden)
        self.teacher_ready = torch.zeros(len(self.hidden), dtype=torch.bool, device=self.device)

    def _reset_training_state(self):
        if self.memory_sequences is not None:
            self.memory_sequences.clear()
        self.command.original_types = self.base.scene.terrain.terrain_types.clone()
        self.command.curriculum = self.curriculum
        _, extras = self.env.reset()
        self._observations = extras["observations"]
        self.hidden.zero_()
        if self.teacher_hidden is not None:
            self.teacher_hidden.zero_()
            self.teacher_ready.fill_(True)
        self.command.last_update = -1
        self.coverage.seen.zero_()
        self.targets = None
        self._training_initialized = True

    @classmethod
    def checkpoint_mode(cls, source):
        if source == StairsSSRRunner.checkpoint_format:
            return "pretrained"
        if source == cls.checkpoint_format:
            return "resume"
        raise ValueError(f"Unsupported SSR checkpoint format {source!r}")

    def load(self, path, load_optimizer=True, **kwargs):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        source = state.get("format")
        mode = self.checkpoint_mode(source)
        if self.mode is not None and self.mode != mode:
            raise ValueError(f"Mode {self.mode} cannot load a {mode} checkpoint")
        self.mode = mode
        if state.get("ssr_config", {}).get("unified_terrain", False) != self.cfg.unified_terrain:
            raise ValueError("Checkpoint and training terrain architectures differ")
        if state["joint_names"] != self.joint_names:
            raise ValueError("Checkpoint G1 joint ordering differs")
        restore = load_optimizer and self.log_dir is not None
        if source == StairsSSRRunner.checkpoint_format:
            if self.cfg.gru_hidden_dim != 256:
                raise ValueError("Migration requires width 256 to preserve the pretrained GRU")
            incoming = state["model_state_dict"]
            current = self.alg.models.state_dict()
            missing = sorted(current.keys() - incoming.keys())
            unexpected = sorted(incoming.keys() - current.keys())
            incompatible = sorted(k for k in incoming.keys() & current.keys()
                                  if incoming[k].shape != current[k].shape)
            extensions = ("perception.rear_", "actor_critic.residual.")
            skip_amp = any(k.startswith("discriminators.") for k in incompatible + missing + unexpected)
            failures = [
                k for k in missing + unexpected + incompatible
                if not k.startswith(extensions + ("discriminators.",))
            ]
            loaded = sorted(k for k in current.keys() & incoming.keys()
                            if k not in incompatible and not (skip_amp and k.startswith("discriminators.")))
            print(f"[SSR migration] loaded={loaded}\nnew={sorted(current.keys() - set(loaded))}"
                  f"\nincompatible={incompatible}\nmissing={missing}\nunexpected={unexpected}")
            if failures:
                raise ValueError(f"Baseline migration failed: {failures}")
            self.alg.models.load_state_dict({**current, **{k: incoming[k] for k in loaded}})
            self.current_learning_iteration = 0
        else:
            self.alg.models.load_state_dict(state["model_state_dict"])
            self.current_learning_iteration = state["iter"]
            if restore:
                if self.config_class(**state["ssr_config"]) != self.cfg:
                    raise ValueError("Resume requires the saved SSR configuration")
                if BidirectionalCurriculumCfg(**state["curriculum_config"]) != self.curriculum.cfg:
                    raise ValueError("Resume requires the saved curriculum configuration")
                self.curriculum.load_state_dict(state["bidirectional_progress"])
                saved_rollout_steps = state.get("rollout_steps", self.num_steps_per_env)
                completed = state.get("control_steps_completed", state["iter"] * saved_rollout_steps)
                self.control_step_offset = completed - state["iter"] * self.num_steps_per_env
                self.schedule_reference_steps = state.get("schedule_reference_steps", saved_rollout_steps)
                self.best_forward = state["best_forward"]
                self.best_bidirectional = tuple(state["best_bidirectional"])
                self.baseline_forward = state["baseline_forward"]
                self.window_totals = state["window_totals"]
                if state["teacher_perception"] is not None:
                    self._build_teacher()
                    self.teacher_perception.load_state_dict(state["teacher_perception"])
                    self.teacher_actor.load_state_dict(state["teacher_actor"])
                for key, optimizer in self.alg.optimizers.items():
                    optimizer.load_state_dict(state["optimizers"][key])
                saved = state["curriculum"]
                terrain = self.base.scene.terrain
                if len(saved["levels"]) == self.env.num_envs:
                    terrain.terrain_levels.copy_(saved["levels"])
                    self.command.role_rank.copy_(state["role_rank"])
                    self.command.forward_only.copy_(state["forward_only"])
                    # Preserve original terrain assignments separately from episode roles.
                    terrain.terrain_types.copy_(state["original_types"])
                self.base.common_step_counter = saved["common_step_counter"]
                torch.set_rng_state(state["torch_rng"].cpu())
                if self.device.type == "cuda" and state["cuda_rng"]:
                    index = self.device.index or 0
                    if index < len(state["cuda_rng"]):
                        torch.cuda.set_rng_state(state["cuda_rng"][index], self.device)
        self._apply_freeze()
        if restore:
            # During this reset all environments need fresh state and no stale travel promotion.
            self.command.forward_only.zero_()
            self._reset_training_state()
            from .foothold import ContactTargets

            if source == self.checkpoint_format and state["contact_targets"] is not None:
                self.targets = ContactTargets(self.env.num_envs, self.cfg, self.device)
                self.targets.load_state_dict(state["contact_targets"])
        return state.get("infos")

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if not self._training_initialized:
            self._reset_training_state()
        mode = self.mode or "scratch"
        message = {
            "scratch": "Training from Scratch",
            "pretrained": "Training from original SSR weights",
            "resume": "Resuming bidirectional SSR training",
        }[mode]
        print(f"[SSR] {message} | stage={self.curriculum.stage} | iteration={self.current_learning_iteration}",
              flush=True)
        sim = self.base.sim
        opt = sim.wp_model.opt
        data = sim.wp_data
        print(f"[SSR solver] iterations={opt.iterations} ls_iterations={opt.ls_iterations} "
              f"solver={opt.solver} nconmax={self.base.cfg.sim.nconmax} naconmax={data.naconmax} "
              f"njmax={data.njmax} njmax_nnz={data.njmax_nnz} "
              f"warn_overflow={opt.warn_overflow} cuda_graph={sim.use_cuda_graph}", flush=True)
        self.solver_diagnostics = None
        if self.train_cfg.get("solver_diagnostics"):
            from .solver_diagnostics import SolverDiagnostics

            self.solver_diagnostics = SolverDiagnostics(sim, self.device)
            self.solver_diagnostics.startup()
            sim.step = self.solver_diagnostics.step
        self.phase_times = {}
        self.phase_started = time.perf_counter()
        if self.memory_sequences is None:
            print(f"[SSR] Prediction visits all {self.env.num_envs} sequences per epoch "
                  f"in groups of up to {self.cfg.prediction_env_batch}", flush=True)
        else:
            count = min(self.memory_sequences.sample_count, self.env.num_envs)
            first = math.ceil(self.memory_sequences.length / self.num_steps_per_env)
            interval = self.memory_sequences.update_interval or first
            print(f"[SSR] Prediction samples {count} sequences in groups of {self.alg.memory_micro_batch} "
                  f"with {self.memory_sequences.burn_in} burn-in and "
                  f"{self.memory_sequences.length - self.memory_sequences.burn_in} training steps. "
                  f"First eligible after {max(first, interval)} rollouts, then every {interval}.",
                  flush=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            super().learn(max(0, num_learning_iterations - self.current_learning_iteration))
        finally:
            if self.solver_diagnostics is not None:
                sim.step = self.solver_diagnostics.original_step
            if self.eval_env is not None:
                self.eval_env.close()
                self.eval_env = None

    def collect(self):
        self.base._ssr_termination_counts = {
            name: torch.zeros((), dtype=torch.long, device=self.device)
            for name in self.base.termination_manager.active_terms
        }
        self.base._ssr_reference_resamples = torch.zeros((), dtype=torch.long, device=self.device)
        return super().collect()

    def prediction_batch(self, batch):
        if self.memory_sequences is None:
            return batch
        return self.memory_sequences.append(batch)

    def schedule_iteration(self, iteration):
        # Map PPO update counts to the original schedule's interaction clock.
        return ((iteration + 1) * self.num_steps_per_env + self.control_step_offset) / self.schedule_reference_steps

    def rollout_storage_device(self, key):
        # Large rollouts otherwise compete with the live Warp graph workspace.
        if (self.memory_sequences is not None or self.env.num_envs * self.num_steps_per_env >= 262144) and key in (
            "observation", "amp_policy", "amp_reference",
        ):
            return torch.device("cpu")
        return super().rollout_storage_device(key)

    def after_training_phase(self, phase):
        super().after_training_phase(phase)
        if self.solver_diagnostics is None:
            return
        if not self.profile_memory and self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        now = time.perf_counter()
        name = phase.rsplit(" ", 1)[-1]
        if name == "before_rollout":
            self.phase_times.clear()
        else:
            self.phase_times[name] = now - self.phase_started
        self.phase_started = now

    def save_iteration(self, iteration):
        self.save(self.log_dir / "last.pt")

    def checkpoint_metadata(self):
        return {
            "bidirectional_progress": self.curriculum.state_dict(),
            "curriculum_config": asdict(self.curriculum.cfg),
            "optimizer_lrs": {k: [g["lr"] for g in opt.param_groups]
                              for k, opt in self.alg.optimizers.items()},
            "trainable_parameters": [k for k, p in self.alg.models.named_parameters() if p.requires_grad],
            "teacher_perception": self.teacher_perception.state_dict() if self.teacher_perception is not None else None,
            "teacher_actor": self.teacher_actor.state_dict() if self.teacher_actor is not None else None,
            "best_forward": self.best_forward, "best_bidirectional": self.best_bidirectional,
            "baseline_forward": self.baseline_forward, "window_totals": self.window_totals,
            "role_rank": self.command.role_rank.cpu(),
            "forward_only": self.command.forward_only.cpu(),
            "original_types": self.command.original_types.cpu(),
            "num_envs": self.env.num_envs,
            "memory_config": self.memory_config,
            "control_steps_completed": self.current_learning_iteration * self.num_steps_per_env + self.control_step_offset,
            "schedule_reference_steps": self.schedule_reference_steps,
            "rollout_steps": self.num_steps_per_env,
            "episode_length_s": float(self.base.cfg.episode_length_s),
        }

    def teacher_features(self, history, depth):
        z, v, self.teacher_hidden, _ = self.teacher_perception(
            history, depth, self.teacher_hidden, predict_logvar=False
        )
        return self.teacher_actor.forward_original(torch.cat((history[:, -1], z, v), -1))

    def rollout_labels(self, obs, data, hidden):
        geom = geometry(self.base)
        self.coverage.observe(geom)
        if self.cfg.unified_terrain:
            rear, valid, xy = geom.local_map(data["root"], data["yaw"])
            current = {"terrain_current": self.coverage.query(xy, current=True)}
        else:
            rear, valid, xy = geom.rear_labels(data["root"], data["yaw"], self.cfg.rear_map_shape)
            current = {}
        covered = self.coverage.query(xy)
        history, depth = self.alg.inputs(obs)
        forward = history[:, -1, 6] > 0
        teacher_valid = torch.zeros_like(forward)
        teacher = {}
        if self.teacher_perception is not None:
            teacher_action = self.teacher_features(history, depth)
            teacher_valid = self.teacher_ready & forward
            teacher["teacher_action"] = teacher_action
        prediction = self.alg.perception.decode_terrain(hidden)
        style = forward_style_pair(history[:, -2, 6], history[:, -1, 6])
        if self.cfg.unified_terrain:
            style = bidirectional_style_pair(
                history[:, -2, 6], history[:, -1, 6], data["groups"] == 2,
                self._observations["amp_valid"].flatten().bool(),
            )
        backwards = history[:, -1, 6] < 0
        forward_only = self.command.forward_only
        eligible = (~forward_only) & (self.command.difficulty == self.curriculum.difficulty)
        eligible &= self.command.steps == self.curriculum.backward_steps
        sequence = {"terrain_class": self.command.column.clone()} if self.memory_sequences is not None else {}
        return {
            **sequence, **current,
            "rear": rear.to(torch.float16), "rear_valid": valid, "rear_covered": covered,
            **teacher, "teacher_valid": teacher_valid,
            "style_mask": style, "memory_prediction": prediction.to(torch.float16),
            "memory_eligible": eligible, "backward": backwards,
            "hidden_norm": hidden.norm(dim=-1).mean(),
            "forward_only_ratio": forward_only.float().mean(),
            **({"amp_flat": data["groups"] == 2} if self.cfg.unified_terrain else {}),
        }

    def complete_rollout_labels(self, labels, terminal, done, style_reward):
        history = terminal["proprio_history"].reshape(self.env.num_envs, 8, 96)
        next_forward = history[:, -1, 6] > 0
        labels["next_style_mask"] = forward_style_pair(history[:, -2, 6], history[:, -1, 6])
        if self.cfg.unified_terrain:
            next_backward = history[:, -1, 6] < 0
            flat = labels.pop("amp_flat")
            labels["next_style_mask"] = bidirectional_style_pair(
                history[:, -2, 6], history[:, -1, 6], flat, terminal["amp_valid"],
            )
            labels["style_mask"] &= torch.where(labels["backward"], flat & next_backward, next_forward)
        else:
            labels["style_mask"] &= next_forward
        style_reward.mul_(labels["style_mask"])
        self.coverage.reset(done)
        if self.teacher_hidden is not None:
            self.teacher_hidden.masked_fill_(done[:, None], 0)
            self.teacher_ready |= done
        for name in ("phase", "progress", "furthest", "lateral", "treads_out", "treads_back",
                     "steps", "edge_direction", "forward_only"):
            labels["route_" + name] = terminal["route_" + name]
        labels["fall"] = terminal["terminated"] & ~terminal.get("route_completed", torch.zeros_like(done))

    def rollout_step(self, obs, critic_obs):
        next_obs, next_critic, record = super().rollout_step(obs, critic_obs)
        record["amp_valid"] &= record["style_mask"]
        return next_obs, next_critic, record

    @torch.no_grad()
    def after_update(self, batch, metrics):
        cfg = self.cfg
        manager = self.curriculum
        if self.solver_diagnostics is not None:
            metrics.update(self.solver_diagnostics.report())
            metrics.update({f"Timing/{phase}_s": value for phase, value in self.phase_times.items()})
            throughput = self.env.num_envs * self.num_steps_per_env / self.phase_times["rollout"]
            metrics["Timing/rollout_env_steps_per_s"] = throughput
            phases = " ".join(f"{phase}={value:.3f}s" for phase, value in self.phase_times.items())
            print(f"[SSR timing] {phases} rollout_env_steps/s={throughput:.1f}", flush=True)
        done = batch["done"]
        episodes = int(done.sum())
        ended = max(episodes, 1)
        for name, count in self.base._ssr_termination_counts.items():
            metrics[f"Termination/{name}_per_episode"] = int(count) / ended
        metrics["Termination/episodes"] = episodes
        metrics["Termination/fall_rate"] = int((done & batch["fall"]).sum()) / ended
        metrics["AMP/reference_resamples"] = int(self.base._ssr_reference_resamples)
        metrics["AMP/style_active_fraction"] = batch["style_mask"].float().mean().item()
        metrics["AMP/style_reward_when_active"] = masked_mean(
            batch["reward"][..., -1], batch["style_mask"]
        ).item()
        finished = (batch["route_phase"] == FINISH) & ~batch["fall"]
        enough_out = batch["route_treads_out"] >= batch["route_steps"]
        enough_back = batch["route_treads_back"] >= batch["route_steps"]
        eligible = done & batch["memory_eligible"]
        success = finished & enough_out & enough_back
        returned = (
            (batch["route_furthest"] - batch["route_progress"])
            / batch["route_furthest"].clamp_min(0.1)
        ).clamp(0, 1)
        metrics.update({
            "Curriculum/stage": manager.stage,
            "Curriculum/forward_only_ratio": batch["forward_only_ratio"].mean().item(),
            "Curriculum/backward_steps": manager.backward_steps,
            "Curriculum/backward_speed": manager.backward_speed,
            "Success/round_trip": masked_mean(success.float(), eligible).item(),
            "Success/fall_rate": masked_mean(batch["fall"].float(), eligible).item(),
            "Success/return_fraction": masked_mean(returned, eligible).item(),
            "Curriculum/forward_treads": masked_mean(batch["route_treads_out"].float(), eligible).item(),
            "Curriculum/backward_treads": masked_mean(batch["route_treads_back"].float(), eligible).item(),
            "Tracking/backward_velocity_error": masked_mean(
                (batch["actor"][..., 6] - batch["state"][..., 96]).abs(), batch["backward"]
            ).item(),
            "Tracking/backward_fraction": batch["backward"].float().mean().item(),
            "Tracking/forward_velocity_error": masked_mean(
                (batch["actor"][..., 6] - batch["state"][..., 96]).abs(),
                batch["actor"][..., 6] > 0,
            ).item(),
            "Memory/hidden_norm": batch["hidden_norm"].mean().item(),
            "Loss/forward_teacher_consistency": metrics.get("Prediction/forward_teacher_consistency", float("nan")),
            "Loss/rear_map": metrics.get("Prediction/rear_map_loss", float("nan")),
            "Performance/gpu_memory": (
                max(self.memory_peak_reserved, torch.cuda.max_memory_reserved(self.device)) / (1024 ** 2)
                if self.device.type == "cuda" else 0.0
            ),
        })
        stairs = done & ~batch["route_forward_only"] & (batch["route_steps"] > 0)
        ascending = batch["route_edge_direction"] > 0
        descending = batch["route_edge_direction"] < 0
        for direction, route, passed in (
            ("forward_upstairs", ascending, enough_out),
            ("forward_downstairs", descending, enough_out),
            ("backward_upstairs", descending, enough_back & finished),
            ("backward_downstairs", ascending, enough_back & finished),
        ):
            metrics["Success/" + direction] = masked_mean(passed.float(), stairs & route).item()
        totals = {
            "episodes": int(eligible.sum()),
            "tracking": float(((batch["actor"][..., 6] - batch["state"][..., 96]).abs() * batch["backward"]).sum()),
            "tracking_frames": int(batch["backward"].sum()),
            "successful": int((success & eligible).sum()),
            "falls": int((batch["fall"] & eligible).sum()),
            "squares": 0.0, "pixels": 0, "edge_sum": 0.0, "edges": 0,
        }
        memory_stats = torch.zeros(8, device=self.device, dtype=torch.float64)
        # Bound diagnostics by samples, including the nearest-edge scan.
        predictions = batch["memory_prediction"].flatten(0, 1)
        targets = batch["rear"].flatten(0, 1)
        rear_valid = batch["rear_valid"].flatten(0, 1)
        rear_covered = batch["rear_covered"].flatten(0, 1)
        memory_eligible = batch["memory_eligible"].flatten()
        for start in range(0, len(predictions), 4096):
            sl = slice(start, start + 4096)
            valid = rear_valid[sl] & rear_covered[sl]
            memory_stats[0] += valid.sum()
            active = valid.any(-1)
            if active.any():
                prediction = predictions[sl][active].float()
                target = targets[sl][active].float()
                mask = valid[active]
                errors, edges = edge_totals(
                    prediction, target, mask, cfg.rear_map_shape, per_sample=True,
                    length=2.1 if cfg.unified_terrain else 1.8,
                )
                squares = torch.where(mask, (prediction - target).square(), 0).sum(-1)
                curriculum_rows = memory_eligible[sl][active]
                memory_stats[1] += squares.sum()
                memory_stats[2] += errors.sum()
                memory_stats[3] += edges.sum()
                memory_stats[4] += torch.where(curriculum_rows, squares, 0).sum()
                memory_stats[5] += (mask & curriculum_rows[:, None]).sum()
                memory_stats[6] += torch.where(curriculum_rows, errors, 0).sum()
                memory_stats[7] += torch.where(curriculum_rows, edges, 0).sum()
        valid_pixels, global_squares, global_edge_sum, global_edges, squares, pixels, edge_sum, edges = memory_stats.tolist()
        totals.update(squares=squares, pixels=int(pixels), edge_sum=edge_sum, edges=int(edges))
        metrics["Memory/rear_map_valid_fraction"] = valid_pixels / rear_valid.numel()
        metrics["Memory/rear_map_rmse"] = (global_squares / valid_pixels) ** 0.5 if valid_pixels else float("nan")
        metrics["Memory/rear_map_edge_error"] = global_edge_sum / global_edges if global_edges else float("nan")
        metrics["Memory/rear_map_valid_pixels"] = valid_pixels
        metrics["Memory/rear_map_edges"] = global_edges
        metrics["Prediction/rear_map_edge_error"] = metrics["Memory/rear_map_edge_error"]
        metrics["Prediction/rear_map_valid_fraction"] = metrics["Memory/rear_map_valid_fraction"]
        for key, value in totals.items():
            self.window_totals[key] = self.window_totals.get(key, 0) + value
    @torch.no_grad()
    def after_iteration(self, metrics):
        manager = self.curriculum
        current = self.schedule_iteration(self.current_learning_iteration - 1)
        previous = self.schedule_iteration(self.current_learning_iteration - 2)
        if current // manager.cfg.evaluation_interval == previous // manager.cfg.evaluation_interval:
            return
        if self.cfg.unified_terrain:
            total = self.window_totals
            count = total["episodes"]
            if count < manager.cfg.min_episodes:
                return
            result = {
                "episodes": count,
                "round_trip": total["successful"] / count,
                "fall": total["falls"] / count,
                "tracking": total["tracking"] / max(1, total["tracking_frames"]),
            }
            self.window_totals = {}
            if manager.update(result):
                print(f"[SSR] route level {manager.difficulty} {result}", flush=True)
            return
        forward, baseline = self.evaluate_forward()
        metrics["Evaluation/forward_success"] = forward
        if baseline is not None:
            metrics["Evaluation/teacher_forward_success"] = baseline
        if forward > self.best_forward:
            self.best_forward = forward
            if self.log_dir:
                self.save(self.log_dir / "best_forward.pt")
        total = self.window_totals
        count = total["episodes"]
        if manager.stage != 0 and count < manager.cfg.min_episodes:
            return
        result = {
            "episodes": self.eval_env.num_envs if manager.stage == 0 else count,
            "round_trip": total["successful"] / max(count, 1),
            "fall": total["falls"] / max(count, 1),
            "rmse": (total["squares"] / total["pixels"]) ** 0.5 if total["pixels"] else 1.8,
            "edge_error": total["edge_sum"] / total["edges"] if total["edges"] else (
                0.0 if manager.backward_steps == 0 else 1.8
            ),
            "forward": forward, "baseline": baseline if baseline is not None else 0.0,
        }
        score = (manager.difficulty, result["round_trip"])
        if result["round_trip"] > 0 and baseline and forward >= manager.cfg.forward_retention * baseline:
            if score > self.best_bidirectional:
                self.best_bidirectional = score
                if self.log_dir:
                    self.save(self.log_dir / "best_bidirectional.pt")
        self.window_totals = {}
        previous_stage = manager.stage
        # Stage 0 advances on fixed validation windows, independent of training episode counts.
        if manager.update(result):
            if previous_stage == 1 and manager.stage == 2 and self.teacher_perception is None:
                self._build_teacher()
                self.baseline_forward = forward
                print("[SSR] Forward and flat reverse validated; captured frozen teacher", flush=True)
            self._apply_freeze()
            print(f"[SSR] curriculum stage {manager.stage}, difficulty {manager.difficulty}: {result}", flush=True)
            if self.log_dir:
                self.save_iteration(self.current_learning_iteration)

    @torch.no_grad()
    def evaluate_forward(self):
        from instinct_mj.rl.vecenv_wrapper import InstinctRlVecEnvWrapper
        from instinct_mj.tasks.stairs.config.g1.ssr_cfg import play_env_cfg
        from .env import StairsSSREnv

        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            if self.eval_env is None:
                cfg = play_env_cfg()
                cfg.scene.num_envs = self.curriculum.cfg.forward_eval_envs
                cfg.seed = 904
                cfg.episode_length_s = 10.0
                cfg.curriculum.clear()
                cfg.events.pop("push_robot", None)
                self.eval_env = InstinctRlVecEnvWrapper(StairsSSREnv(cfg, str(self.device)))
            env = self.eval_env
            base = env.unwrapped
            terrain = base.scene.terrain
            ids = torch.arange(env.num_envs, device=self.device)
            columns = ids.remainder(3)
            levels = (ids // 3).remainder(min(3, terrain.terrain_origins.shape[0]))
            terrain.terrain_types.copy_(columns)
            terrain.terrain_levels.copy_(levels)
            origins = terrain.terrain_origins[levels, columns].clone()
            names = list(terrain.cfg.terrain_generator.sub_terrains)
            half_width = torch.tensor(
                [terrain.cfg.terrain_generator.sub_terrains[name].platform_width / 2
                 for name in names[1:3]], device=self.device,
            )
            origins[:, 0] += torch.where(columns == 0, 0.0, half_width[(columns - 1).clamp_min(0)] - 0.35)
            terrain.env_origins.copy_(origins)
            base.scene.env_origins.copy_(origins)
            term = base.command_manager.get_term("base_velocity")
            def trial(perception, actor):
                torch.manual_seed(904)
                terrain.env_origins.copy_(origins)
                base.scene.env_origins.copy_(origins)
                env.reset()
                for index in range(env.num_envs):
                    term.set_teleop_command(index, 0.35 + 0.10 * ((index // 3) % 2), 0.0, 0.0)
                term.vel_command_b.copy_(term.teleop_command_b)
                obs, _ = env.get_observations()
                h = torch.zeros((env.num_envs, perception.hidden_dim), device=self.device)
                robot = base.scene["robot"]
                initial = robot.data.root_link_pos_w.clone()
                terrain_geom = geometry(base)
                start_height, _ = terrain_geom.sample(initial[:, :2])
                success = torch.zeros(env.num_envs, device=self.device, dtype=torch.bool)
                ended = torch.zeros_like(success)
                for _ in range(min(env.max_episode_length, round(7 / base.step_dt))):
                    hist, depth = self.alg.inputs(obs)
                    z, v, h, _ = perception(hist, depth, h, predict_logvar=False)
                    action = actor.forward_original(torch.cat((hist[:, -1], z, v), -1))
                    obs, _, done, extra = env.step(action)
                    terminal = extra["ssr_terminal"]
                    root = terminal["root"]
                    progress = root - initial
                    ground, valid = terrain_geom.sample(root[:, :2])
                    signed_gain = (ground - start_height) * torch.where(columns == 1, 1, -1)
                    success |= (
                        ~ended & ~terminal["terminated"] & valid & (progress[:, 0] >= 0.95)
                        & (progress[:, 1].abs() <= 0.45) & ((columns == 0) | (signed_gain >= 0.06))
                    )
                    ended |= done.bool() | success
                    h *= ~done.bool()[:, None]
                    if bool(ended.all()):
                        break
                # Require competence on every terrain, rather than averaging
                # failures on one terrain away with scores from the others.
                return success.float().reshape(-1, 3).mean(0).amin().item()

            if self.teacher_perception is not None and self.baseline_forward is None:
                self.baseline_forward = trial(self.teacher_perception, self.teacher_actor)
            return trial(self.alg.perception, self.alg.actor_critic), self.baseline_forward

    def deployment_policy(self):
        return BidirectionalDeploymentPolicy(
            self.alg.perception, self.alg.actor_critic, self.cfg.rear_map_shape
        )

    def extra_deployment_outputs(self):
        return ["height_rear"]

    def extra_deployment_contract(self):
        return {
            "format": self.checkpoint_format, "hidden_dim": self.cfg.gru_hidden_dim,
            "rear_map_shape": list(self.cfg.rear_map_shape),
            "rear_map_x_m": [-1.8, 0.0], "rear_map_y_m": [-0.5, 0.5],
            "rear_map_frame": "root yaw, ground_z minus root_z",
        }
