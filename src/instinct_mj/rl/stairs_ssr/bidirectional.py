"""Single-task bidirectional SSR runner and checkpoint migration."""

from copy import deepcopy
from dataclasses import asdict

import torch

from .config import BidirectionalSSRConfig
from .curriculum import BidirectionalCurriculumCfg, BidirectionalCurriculumManager
from .memory import CameraCoverage, edge_totals, masked_mean
from .runner import DeploymentPolicy, StairsSSRRunner, packed
from .route import FINISH, forward_style_pair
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
        super().__init__(env, train_cfg, log_dir=log_dir, device=device, **kwargs)
        self.curriculum = BidirectionalCurriculumManager(
            BidirectionalCurriculumCfg(**train_cfg.get("bidirectional_curriculum", {}))
        )
        self.coverage = CameraCoverage(self.base)
        self.teacher_perception = None
        self.teacher_actor = None
        self.teacher_hidden = None
        self.best_forward = -1.0
        self.best_bidirectional = (-1, -1.0)
        self.baseline_forward = None
        self.window_totals = {}
        self.eval_env = None
        self.command = self.base.command_manager.get_term("base_velocity")
        if self.num_steps_per_env < 1 or (self.log_dir and env.num_envs < 2):
            raise ValueError("Bidirectional training requires positive rollout length and at least two environments")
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
        actor = self.alg.actor_critic
        actor.requires_grad_(False)
        actor.critics.requires_grad_(True)
        actor.residual.requires_grad_(True)
        rear, original = self.alg.optimizers["prediction"].param_groups
        rear["lr"] = self.cfg.learning_rate
        enabled = self.curriculum.stage >= 2
        original["lr"] = self.cfg.learning_rate * self.cfg.perception_lr_scale * enabled
        for parameter in original["params"]:
            parameter.requires_grad_(enabled)
            parameter.grad = None

    def _build_teacher(self):
        self.teacher_perception = deepcopy(self.alg.perception).eval().requires_grad_(False)
        self.teacher_actor = deepcopy(self.alg.actor_critic).eval().requires_grad_(False)
        self.teacher_hidden = torch.zeros_like(self.hidden)

    def _reset_training_state(self):
        self.command.original_types = self.base.scene.terrain.terrain_types.clone()
        self.command.curriculum = self.curriculum
        _, extras = self.env.reset()
        self._observations = extras["observations"]
        self.hidden.zero_()
        self.teacher_hidden.zero_()
        self.coverage.seen.zero_()
        self.targets = None

    def load(self, path, load_optimizer=True, **kwargs):
        state = torch.load(path, map_location=self.device, weights_only=True)
        source = state.get("format")
        if source not in (self.checkpoint_format, StairsSSRRunner.checkpoint_format):
            raise ValueError(f"Unsupported SSR checkpoint format {source!r}")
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
            self._build_teacher()
            self.current_learning_iteration = 0
        else:
            self.alg.models.load_state_dict(state["model_state_dict"])
            self.current_learning_iteration = state["iter"]
            if restore:
                if state["ssr_config"] != asdict(self.cfg):
                    raise ValueError("Resume requires the saved SSR configuration")
                if state["curriculum_config"] != asdict(self.curriculum.cfg):
                    raise ValueError("Resume requires the saved curriculum configuration")
                self.curriculum.load_state_dict(state["bidirectional_progress"])
                self.best_forward = state["best_forward"]
                self.best_bidirectional = tuple(state["best_bidirectional"])
                self.baseline_forward = state["baseline_forward"]
                self.window_totals = state["window_totals"]
                self._build_teacher()
                self.teacher_perception.load_state_dict(state["teacher_perception"])
                self.teacher_actor.load_state_dict(state["teacher_actor"])
                for key, optimizer in self.alg.optimizers.items():
                    optimizer.load_state_dict(state["optimizers"][key])
                saved = state["curriculum"]
                terrain = self.base.scene.terrain
                if len(saved["levels"]) == self.env.num_envs:
                    terrain.terrain_levels.copy_(saved["levels"])
                    terrain.terrain_types.copy_(saved["types"])
                    self.command.role_rank.copy_(state["role_rank"])
                    self.command.forward_only.copy_(state["forward_only"])
                    # Preserve original terrain assignments separately from episode roles.
                    terrain.terrain_types.copy_(state["original_types"])
                self.base.common_step_counter = saved["common_step_counter"]
                torch.set_rng_state(state["torch_rng"].cpu())
                if self.device.type == "cuda" and state["cuda_rng"]:
                    torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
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
        if self.teacher_perception is None:
            raise ValueError("Provide --agent.ssr-checkpoint with an SSR baseline or bidirectional checkpoint")
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)
        try:
            super().learn(max(0, num_learning_iterations - self.current_learning_iteration))
        finally:
            if self.eval_env is not None:
                self.eval_env.close()
                self.eval_env = None

    def save_iteration(self, iteration):
        self.save(self.log_dir / "last.pt")

    def checkpoint_metadata(self):
        return {
            "bidirectional_progress": self.curriculum.state_dict(),
            "curriculum_config": asdict(self.curriculum.cfg),
            "optimizer_lrs": {k: [g["lr"] for g in opt.param_groups]
                              for k, opt in self.alg.optimizers.items()},
            "trainable_parameters": [k for k, p in self.alg.models.named_parameters() if p.requires_grad],
            "teacher_perception": self.teacher_perception.state_dict(),
            "teacher_actor": self.teacher_actor.state_dict(),
            "best_forward": self.best_forward, "best_bidirectional": self.best_bidirectional,
            "baseline_forward": self.baseline_forward, "window_totals": self.window_totals,
            "role_rank": self.command.role_rank.cpu(),
            "forward_only": self.command.forward_only.cpu(),
            "original_types": self.command.original_types.cpu(),
            "rollout_steps": self.num_steps_per_env,
            "episode_length_s": float(self.base.cfg.episode_length_s),
        }

    def rollout_labels(self, obs, data, hidden):
        geom = geometry(self.base)
        self.coverage.observe(geom)
        rear, valid, xy = geom.rear_labels(data["root"], data["yaw"], self.cfg.rear_map_shape)
        covered = self.coverage.query(xy)
        history, depth = self.alg.inputs(obs)
        z, v, self.teacher_hidden, _ = self.teacher_perception(history, depth, self.teacher_hidden)
        teacher_action = self.teacher_actor.forward_original(torch.cat((history[:, -1], z, v), -1))
        prediction = self.alg.perception.rear_decoder(self.alg.perception.rear_head(hidden))
        style = forward_style_pair(history[:, -2, 6], history[:, -1, 6])
        backwards = history[:, -1, 6] < 0
        forward_only = self.command.forward_only
        eligible = (~forward_only) & (self.command.difficulty == self.curriculum.difficulty)
        eligible &= self.command.steps == self.curriculum.backward_steps
        return {
            "rear": rear.to(torch.float16), "rear_valid": valid, "rear_covered": covered,
            "teacher_action": teacher_action, "teacher_valid": forward_only & (history[:, -1, 6] > 0),
            "style_mask": style, "memory_prediction": prediction.to(torch.float16),
            "memory_eligible": eligible, "backward": backwards,
            "hidden_norm": hidden.norm(dim=-1).mean(),
            "forward_only_ratio": forward_only.float().mean(),
        }

    def complete_rollout_labels(self, labels, terminal, done, style_reward):
        history, _ = self.alg.inputs(packed(terminal["observations"]["policy"]))
        next_forward = history[:, -1, 6] > 0
        labels["style_mask"] &= next_forward
        labels["next_style_mask"] = forward_style_pair(history[:, -2, 6], history[:, -1, 6])
        style_reward.mul_(labels["style_mask"])
        self.coverage.reset(done)
        self.teacher_hidden.masked_fill_(done[:, None], 0)
        for name in ("phase", "progress", "furthest", "lateral", "treads_out", "treads_back",
                     "steps", "edge_direction", "forward_only"):
            labels["route_" + name] = terminal["route_" + name]
        labels["fall"] = terminal["terminated"]

    def rollout_step(self, obs, critic_obs):
        next_obs, next_critic, record = super().rollout_step(obs, critic_obs)
        record["amp_valid"] &= record["style_mask"]
        return next_obs, next_critic, record

    @torch.no_grad()
    def after_update(self, batch, metrics):
        cfg = self.cfg
        manager = self.curriculum
        done = batch["done"]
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
                (batch["actor"][..., 6] - batch["velocity"][..., 0]).abs(), batch["backward"]
            ).item(),
            "Tracking/forward_velocity_error": masked_mean(
                (batch["actor"][..., 6] - batch["velocity"][..., 0]).abs(),
                batch["actor"][..., 6] > 0,
            ).item(),
            "Memory/hidden_norm": batch["hidden_norm"].mean().item(),
            "Loss/forward_teacher_consistency": metrics["Prediction/forward_teacher_consistency"],
            "Loss/rear_map": metrics["Prediction/rear_map_loss"],
            "Performance/gpu_memory": (
                torch.cuda.max_memory_reserved(self.device) / (1024 ** 2)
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
        predictions = batch["memory_prediction"].float()
        target = batch["rear"].float()
        valid = batch["rear_valid"] & batch["rear_covered"]
        mask = valid & batch["memory_eligible"][..., None]
        square = (predictions - target).square()
        edge_sum, edges = 0.0, 0
        # Bounded temporary memory for the pairwise edge distances.
        for start in range(0, len(predictions), 4):
            s = slice(start, start + 4)
            errors, count = edge_totals(predictions[s], target[s], mask[s], cfg.rear_map_shape)
            edge_sum += errors
            edges += count
        totals = {
            "episodes": int(eligible.sum()),
            "successful": int((success & eligible).sum()),
            "falls": int((batch["fall"] & eligible).sum()),
            "squares": float(torch.where(mask, square, 0).sum()),
            "pixels": int(mask.sum()),
            "edge_sum": float(edge_sum), "edges": int(edges),
        }
        metrics["Memory/rear_map_valid_fraction"] = valid.float().mean().item()
        metrics["Memory/rear_map_rmse"] = (totals["squares"] / max(1, totals["pixels"])) ** 0.5
        metrics["Memory/rear_map_edge_error"] = totals["edge_sum"] / max(1, totals["edges"])
        metrics["Prediction/rear_map_edge_error"] = metrics["Memory/rear_map_edge_error"]
        metrics["Prediction/rear_map_valid_fraction"] = metrics["Memory/rear_map_valid_fraction"]
        for key, value in totals.items():
            self.window_totals[key] = self.window_totals.get(key, 0) + value
        if self.current_learning_iteration % manager.cfg.evaluation_interval:
            return
        forward, baseline = self.evaluate_forward()
        metrics["Evaluation/forward_success"] = forward
        metrics["Evaluation/teacher_forward_success"] = baseline
        if forward > self.best_forward:
            self.best_forward = forward
            if self.log_dir:
                self.save(self.log_dir / "best_forward.pt")
        total = self.window_totals
        count = total["episodes"]
        if count < manager.cfg.min_episodes:
            return
        result = {
            "episodes": count, "round_trip": total["successful"] / count,
            "fall": total["falls"] / count,
            "rmse": (total["squares"] / total["pixels"]) ** 0.5 if total["pixels"] else 1.8,
            "edge_error": total["edge_sum"] / total["edges"] if total["edges"] else (
                0.0 if manager.backward_steps == 0 else 1.8
            ),
            "forward": forward, "baseline": baseline,
        }
        score = (manager.difficulty, result["round_trip"])
        if result["round_trip"] > 0 and baseline > 0 and forward >= manager.cfg.forward_retention * baseline:
            if score > self.best_bidirectional:
                self.best_bidirectional = score
                if self.log_dir:
                    self.save(self.log_dir / "best_bidirectional.pt")
        self.window_totals = {}
        if baseline > 0 and manager.update(result):
            self._apply_freeze()
            print(f"[SSR] curriculum stage {manager.stage}, difficulty {manager.difficulty}: {result}", flush=True)

    @torch.no_grad()
    def evaluate_forward(self):
        from instinct_mj.rl.vecenv_wrapper import InstinctRlVecEnvWrapper
        from instinct_mj.tasks.stairs.config.g1.ssr_cfg import play_env_cfg
        from .env import StairsSSREnv

        devices = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            if self.eval_env is None:
                cfg = play_env_cfg()
                cfg.scene.num_envs = 12
                cfg.seed = 904
                cfg.episode_length_s = 10.0
                cfg.curriculum.clear()
                cfg.events.pop("push_robot", None)
                self.eval_env = InstinctRlVecEnvWrapper(StairsSSREnv(cfg, str(self.device)))
            env = self.eval_env
            base = env.unwrapped
            terrain = base.scene.terrain
            ids = torch.arange(env.num_envs, device=self.device)
            columns = 1 + ids.remainder(2)
            levels = (ids // 2).remainder(min(3, terrain.terrain_origins.shape[0]))
            terrain.terrain_types.copy_(columns)
            terrain.terrain_levels.copy_(levels)
            origins = terrain.terrain_origins[levels, columns].clone()
            names = list(terrain.cfg.terrain_generator.sub_terrains)
            half_width = torch.tensor(
                [terrain.cfg.terrain_generator.sub_terrains[name].platform_width / 2
                 for name in names[1:3]], device=self.device,
            )
            origins[:, 0] += half_width[columns - 1] - 0.35
            terrain.env_origins.copy_(origins)
            base.scene.env_origins.copy_(origins)
            term = base.command_manager.get_term("base_velocity")
            def trial(perception, actor):
                torch.manual_seed(904)
                terrain.env_origins.copy_(origins)
                base.scene.env_origins.copy_(origins)
                env.reset()
                for index in range(env.num_envs):
                    term.set_teleop_command(index, 0.35 + 0.10 * (index // 6), 0.0, 0.0)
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
                    z, v, h, _ = perception(hist, depth, h)
                    action = actor.forward_original(torch.cat((hist[:, -1], z, v), -1))
                    obs, _, done, extra = env.step(action)
                    terminal = extra["ssr_terminal"]
                    root = terminal["root"]
                    progress = root - initial
                    ground, valid = terrain_geom.sample(root[:, :2])
                    signed_gain = (ground - start_height) * torch.where(columns == 1, 1, -1)
                    success |= (
                        ~ended & ~terminal["terminated"] & valid & (progress[:, 0] >= 0.95)
                        & (progress[:, 1].abs() <= 0.45) & (signed_gain >= 0.06)
                    )
                    ended |= done.bool() | success
                    h *= ~done.bool()[:, None]
                    if bool(ended.all()):
                        break
                return success.float().mean().item()

            if self.baseline_forward is None:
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
