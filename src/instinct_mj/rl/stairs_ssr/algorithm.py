"""PPO over frozen rollout latents; independent prediction, contact and AMP updates."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

from .memory import memory_loss
from .networks import ActorCritic, FootholdModel, MultiDiscriminator, Perception
from .symmetry import Mirror

if TYPE_CHECKING:
    from .config import SSRConfig


def gae(reward, value, next_value, terminated, done, gamma=0.99, lam=0.95, style_mask=None,
        next_style_mask=None):
    advantage = torch.zeros_like(reward)
    last = torch.zeros_like(reward[0])
    style_last = torch.zeros_like(last[:, -1])
    for t in reversed(range(len(reward))):
        delta = reward[t] + gamma * next_value[t] * (~terminated[t, :, None]) - value[t]
        last = delta + gamma * lam * (~done[t, :, None]) * last
        if style_mask is not None:
            style_delta = reward[t, :, -1] - value[t, :, -1]
            style_bootstrap = next_style_mask[t] & ~terminated[t]
            style_delta = style_delta + gamma * next_value[t, :, -1] * style_bootstrap
            continuation = style_bootstrap & ~done[t]
            last[:, -1] = style_mask[t] * (
                style_delta + gamma * lam * continuation * style_last
            )
            style_last = last[:, -1]
        advantage[t] = last
    return advantage, advantage + value


class SSRAlgorithm:
    def __init__(self, joint_names, cfg: SSRConfig, device):
        self.cfg, self.device = cfg, torch.device(device)
        self.mirror = Mirror(joint_names).to(device)
        rear_dim = getattr(cfg, "rear_latent_dim", 0)
        self.unified_terrain = getattr(cfg, "unified_terrain", False)
        critic_dim = getattr(cfg, "critic_dim", 399)
        self.perception = Perception(
            self.mirror, getattr(cfg, "gru_hidden_dim", 256), rear_dim,
            getattr(cfg, "rear_map_shape", (19, 11)), self.unified_terrain,
        ).to(device)
        self.actor_critic = ActorCritic(
            cfg.initial_std, num_experts=cfg.moe_num_experts, rear_dim=rear_dim,
            critic_dim=critic_dim, unified_terrain=self.unified_terrain
        ).to(device)
        self.foothold = FootholdModel(
            cfg.foothold_sigma_min, cfg.foothold_sigma_max, critic_dim
        ).to(device)
        self.discriminators = MultiDiscriminator(
            num_groups=cfg.amp_num_groups,
            input_dim=cfg.amp_frame_dim * cfg.amp_history,
            replay_size=cfg.discriminator_replay_size,
        ).to(device)
        self.models = nn.ModuleDict(
            {
                "mirror": self.mirror,
                "perception": self.perception,
                "actor_critic": self.actor_critic,
                "foothold": self.foothold,
                "discriminators": self.discriminators,
            }
        )
        self.optimizers = {
            "ppo": torch.optim.Adam(
                self.actor_critic.parameters(), lr=cfg.learning_rate
            ),
            "prediction": torch.optim.Adam(
                self.perception.parameters(), lr=cfg.learning_rate
            ),
            "foothold": torch.optim.Adam(
                self.foothold.parameters(), lr=cfg.learning_rate
            ),
            "discriminators": torch.optim.Adam(
                self.discriminators.parameters(),
                lr=cfg.learning_rate,
                weight_decay=cfg.discriminator_weight_decay,
            ),
        }
        sets = [
            {id(p) for g in opt.param_groups for p in g["params"]}
            for opt in self.optimizers.values()
        ]
        assert sum(map(len, sets)) == len(set.union(*sets)), (
            "Optimizer parameter ownership overlaps"
        )

    @staticmethod
    def inputs(obs):
        if obs.shape[-1] != 2064:
            raise ValueError(f"Expected 768 proprio +1296 depth, got {obs.shape}")
        return obs[:, :768].reshape(-1, 8, 96), obs[:, 768:].reshape(-1, 1, 36, 36)

    @torch.no_grad()
    def encode(self, obs, hidden):
        history, depth = self.inputs(obs)
        z, v, h, _ = self.perception(history, depth, hidden, predict_logvar=False)
        features = [history[:, -1], z, v]
        if hasattr(self.perception, "rear_head"):
            features.append(self.perception.rear_head(h))
        return torch.cat(features, -1), h

    def _skip_step(self, key):
        self.skipped = getattr(self, "skipped", {})
        self.skipped[key] = self.skipped.get(key, 0) + 1
        self.optimizers[key].zero_grad(set_to_none=True)
        return False

    def _commit_step(self, key, module):
        norm = nn.utils.clip_grad_norm_(module.parameters(), self.cfg.max_grad_norm)
        if not torch.isfinite(norm):
            return self._skip_step(key)
        self.optimizers[key].step()
        self.last_gradient_norm = norm.detach()
        return True

    def _step(self, loss, key, module):
        if not torch.isfinite(loss):
            return self._skip_step(key)
        self.optimizers[key].zero_grad(set_to_none=True)
        try:
            loss.backward()
            return self._commit_step(key, module)
        except FloatingPointError:
            return self._skip_step(key)

    def update_ppo(self, batch):
        cfg = self.cfg
        kl_accum = []
        m = self.mirror
        adv, ret = gae(
            batch["reward"],
            batch["value"],
            batch["next_value"],
            batch["terminated"],
            batch["done"],
            cfg.gamma,
            cfg.gae_lambda,
            batch.get("style_mask"),
            batch.get("next_style_mask"),
        )
        madv, mret = gae(
            batch["reward"],
            batch["mirror_value"],
            batch["mirror_next_value"],
            batch["terminated"],
            batch["done"],
            cfg.gamma,
            cfg.gae_lambda,
            batch.get("style_mask"),
            batch.get("next_style_mask"),
        )
        flatten = lambda x: x.flatten(0, 1)
        x = flatten(batch["actor"])
        state = flatten(batch["state"])
        a = flatten(batch["action"])
        n_original = len(x)
        returns = torch.cat((flatten(ret), flatten(mret)))
        values = torch.cat((flatten(batch["value"]), flatten(batch["mirror_value"])))
        advantages = torch.cat((flatten(adv), flatten(madv)))
        # Per-channel advantage normalization precedes the SSR weighted surrogate.
        raw_style = advantages[:, -1].clone() if "style_mask" in batch else None
        advantages = (advantages - advantages.mean(0)) / (
            advantages.std(0, unbiased=False) + 1e-8
        )
        style_mask = None
        if raw_style is not None:
            style_mask = flatten(batch["style_mask"]).repeat(2)
            count = style_mask.sum().clamp_min(1)
            centered = raw_style - (raw_style * style_mask).sum() / count
            std = ((centered.square() * style_mask).sum() / count).sqrt()
            advantages[:, -1] = centered * style_mask / (std + 1e-8)
        # 2026-11-19 18:45: the style channel gets a warm-up schedule (``style_scale`` set by the runner).
        # When a run resumes from a checkpoint whose AMP feature layout differs (v43 = 117 dims, now 138),
        # the discriminators are RE-INITIALISED. A fresh discriminator returns ~0.5 for every state, so the
        # style channel -- advantage weight 0.5, the second largest -- injects a large, essentially random
        # gradient that rewrites a perfectly good gait before the discriminator has learned anything.
        # Measured on v74: task 0.0241 -> 0.0150 while style 0.0071 -> 0.0089, forward speed 0.33 -> 0.18
        # and the up-stairs base dz went negative. Ramping the style weight in keeps the pre-trained gait.
        w = advantages.new_tensor(cfg.advantage_weights).clone()
        style_scale = float(getattr(self, "style_scale", 1.0))
        w[-1] = w[-1] * style_scale
        weighted = (advantages * w).sum(-1)
        # The mirrored behavior density is the pushforward of the ORIGINAL sampled policy.
        # Its log density equals the original logp under the signed permutation (|det M|=1).
        old_logp = flatten(batch["logp"])
        has_teacher = "teacher_valid" in batch and bool(batch["teacher_valid"].any())
        if has_teacher:
            teacher_mean = flatten(batch["teacher_action"])
            teacher_valid = flatten(batch["teacher_valid"]).repeat(2)
        old_mean = flatten(batch["mean"])
        old_std = flatten(batch["std"])
        metrics = {}
        n = 2 * n_original
        minibatches = getattr(self, "ppo_minibatches", cfg.mini_batches)
        size = math.ceil(n / minibatches)
        micro_size = min(size, getattr(cfg, "ppo_max_samples", size))
        optimizer = self.optimizers["ppo"]
        grad_norms = []
        stats = []
        backward_losses = []
        for _ in range(cfg.epochs):
            for minibatch in torch.randperm(n, device=self.device).split(size):
                optimizer.zero_grad(set_to_none=True)
                kl_sum, kl_count = x.new_zeros(()), x.new_zeros(())
                teacher_count = teacher_valid[minibatch].sum().clamp_min(1) if has_teacher else 1
                failed = False
                for ids in minibatch.split(micro_size):
                    indices = ids.remainder(n_original)
                    mirrored = ids >= n_original
                    obs_mb, state_mb, action_mb = x[indices], state[indices], a[indices]
                    mean_mb, std_mb = old_mean[indices], old_std[indices]
                    # Fixed-shape selection avoids CUDA nonzero and host waits
                    # for the variable number of mirrored rows in each batch.
                    mirror_rows = mirrored[:, None]
                    obs_mb = torch.where(mirror_rows, m.actor(obs_mb), obs_mb)
                    state_mb = torch.where(mirror_rows, m.critic(state_mb), state_mb)
                    action_mb = torch.where(mirror_rows, m.action(action_mb), action_mb)
                    mean_mb = torch.where(mirror_rows, m.action(mean_mb), mean_mb)
                    std_mb = torch.where(mirror_rows, std_mb[..., m.joint_index], std_mb)
                    dist = self.actor_critic.distribution(obs_mb)
                    logp = dist.log_prob(action_mb).sum(-1)
                    ratio = (logp - old_logp[indices]).exp()
                    surrogate = -torch.minimum(
                        ratio * weighted[ids],
                        ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * weighted[ids],
                    )
                    policy = surrogate.mean()
                    value = self.actor_critic.value(state_mb)
                    vclip = values[ids] + (value - values[ids]).clamp(-cfg.clip, cfg.clip)
                    value_error = torch.maximum(
                        (value - returns[ids]).square(), (vclip - returns[ids]).square()
                    )
                    if style_mask is not None:
                        mask = torch.stack((torch.ones_like(style_mask[ids]),
                                            torch.ones_like(style_mask[ids]), style_mask[ids]), -1)
                        value_error = value_error * mask
                        backward = obs_mb[:, 6] < 0
                        backward_losses.append((surrogate.detach() * backward).sum())
                    vloss = value_error.mean()
                    entropy = dist.entropy().sum(-1).mean()
                    weight = len(ids) / len(minibatch)
                    loss = weight * (policy + cfg.value_coef * vloss - cfg.entropy_coef * entropy)
                    if has_teacher:
                        teacher_mb = teacher_mean[indices]
                        teacher_mb = torch.where(mirror_rows, m.action(teacher_mb), teacher_mb)
                        consistency = (dist.loc - teacher_mb).square().mean(-1)
                        loss = loss + cfg.teacher_coef * torch.where(
                            teacher_valid[ids], consistency, 0
                        ).sum() / teacher_count
                    with torch.no_grad():
                        kl_per_sample = (
                            torch.log(dist.scale / std_mb)
                            + (std_mb.square() + (mean_mb - dist.loc).square())
                            / (2 * dist.scale.square())
                            - 0.5
                        ).sum(-1)
                        # Mirrored behavior is a pushforward, not the old policy evaluated
                        # at the mirrored state. Its initial asymmetry must not collapse
                        # the learning rate before a single PPO update has occurred.
                        kl_sum += torch.where(~mirrored, kl_per_sample, 0).sum()
                        kl_count += (~mirrored).sum()
                        augmented_kl = kl_per_sample.mean()
                    if not torch.isfinite(loss):
                        failed = True
                        break
                    loss.backward()
                    stats.append(weight *
                        torch.stack(
                            (
                                policy.detach(),
                                vloss.detach(),
                                entropy.detach(),
                                ((ratio - 1).abs() > cfg.clip).float().mean().detach(),
                                augmented_kl.detach(),
                            )
                        )
                    )
                if failed:
                    self._skip_step("ppo")
                    continue
                if self._commit_step("ppo", self.actor_critic):
                    grad_norms.append(self.last_gradient_norm)
                kl_accum.append(kl_sum / kl_count.clamp_min(1))
                with torch.no_grad():
                    self.actor_critic.log_std.clamp_(
                        min=math.log(cfg.min_std), max=math.log(2.0)
                    )
        if stats:
            for key, value in zip(
                ("policy", "value", "entropy", "clip_fraction", "augmented_kl"),
                torch.stack(stats).sum(0) / max(1, cfg.epochs * math.ceil(n / size)),
            ):
                metrics["PPO/" + key] = value.item()
        # Adaptive learning rate, applied ONCE per iteration on the mean minibatch KL. The previous
        # per-minibatch rule could multiply the rate by 1.05**20 ~ 2.65 inside one iteration
        # (failure analysis 2026-11-15 §8.1), which is not a stable schedule.
        if kl_accum:
            mean_kl = sum(torch.stack(kl_accum).tolist()) / len(kl_accum)
            metrics["PPO/kl"] = mean_kl
            lr = self.optimizers["ppo"].param_groups[0]["lr"]
            if mean_kl > cfg.desired_kl * 2:
                lr = max(1e-5, lr / 1.5)
            elif 0 < mean_kl < cfg.desired_kl / 2:
                lr = min(cfg.learning_rate, lr * 1.5)
            else:
                lr = min(cfg.learning_rate, lr * 1.02)
            for g in self.optimizers["ppo"].param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)
        metrics["PPO/mirrored_samples"] = n
        metrics["PPO/epochs"] = cfg.epochs
        metrics["PPO/minibatches"] = math.ceil(n / size)
        metrics["PPO/minibatch_samples"] = size
        metrics["PPO/microbatch_samples"] = micro_size
        metrics["PPO/optimizer_steps"] = len(grad_norms)
        if grad_norms:
            metrics["PPO/gradient_norm"] = torch.stack(grad_norms).mean().item()
        metrics["PPO/action_std"] = self.actor_critic.log_std.detach().exp().mean().item()
        metrics["PPO/lr"] = self.optimizers["ppo"].param_groups[0]["lr"]
        if backward_losses:
            count = 2 * cfg.epochs * (x[:, 6] < 0).sum().clamp_min(1)
            metrics["Loss/backward_policy"] = (torch.stack(backward_losses).sum() / count).item()
        return metrics

    def rear_prediction_loss(self, states, teacher_actions, batch, ids, steps):
        rear_maps = self.perception.decode_terrain(states)
        return memory_loss(rear_maps, teacher_actions, batch, ids, self.cfg, steps)

    def update_prediction(self, batch):
        cfg = self.cfg
        t, n = batch["observation"].shape[:2]
        stats = []
        has_teacher = "teacher_valid" in batch and bool(batch["teacher_valid"].any())
        # The critic stores the same velocity and height labels. Keep views so
        # the rollout does not allocate three more full-size arrays for them.
        sources = dict(batch)
        if "state" in batch:
            state = batch["state"]
            sources.setdefault("velocity", state[..., 96:99])
            if not self.unified_terrain:
                sources.setdefault("hb", state[..., 119:299])
            sources.setdefault("hf", state[..., -100:])
        env_batch = getattr(self, "memory_micro_batch", getattr(cfg, "prediction_env_batch", cfg.auxiliary_env_batch))
        burn_in = batch.get("burn_in", 0)
        observations = batch["observation"]
        sequences = cnn_calls = gru_calls = updates = 0
        gru_norms = []
        rear_supervision = torch.zeros(2, dtype=torch.long, device=self.device)
        rear_grad = None
        profile_gradients = getattr(self, "profile_gradients", False)
        for _ in range(cfg.auxiliary_epochs):
            for ids in torch.randperm(n, device=self.device).split(env_batch):
                sequences += len(ids)
                h = batch["initial_hidden"][ids].detach()
                observation_ids = ids.to(observations.device)
                chunk = getattr(cfg, "tbptt_steps", t)
                if burn_in:
                    with torch.no_grad():
                        prefix = observations[:burn_in, observation_ids].to(self.device)
                        hist, depth = self.inputs(prefix.flatten(0, 1).float())
                        shape = (burn_in, len(ids))
                        reset = torch.cat((
                            batch["done"].new_zeros((1, len(ids))),
                            batch["done"][:burn_in - 1, ids],
                        ))
                        states = self.perception.recurrent_sequence(
                            hist.unflatten(0, shape), depth.unflatten(0, shape), h, reset
                        )
                        h = states[-1].clone()
                    cnn_calls += 1
                    gru_calls += burn_in
                for start in range(burn_in, t, chunk):
                    stop = min(start + chunk, t)
                    window = observations[start:stop, observation_ids].to(self.device)
                    gru_calls += stop - start
                    cnn_calls += 1 if "rear" in batch else stop - start
                    teacher_actions = None
                    if "rear" in batch:
                        steps, count = window.shape[:2]
                        hist, depth = self.inputs(window.flatten(0, 1).float())
                        hist = hist.unflatten(0, (steps, count))
                        depth = depth.unflatten(0, (steps, count))
                        if start:
                            reset_before = batch["done"][start - 1:stop - 1, ids]
                        else:
                            reset_before = torch.cat((
                                batch["done"].new_zeros((1, count)),
                                batch["done"][:stop - 1, ids],
                            ))
                        zs, vs, states, lvs = self.perception.forward_sequence(
                            hist, depth, h, reset_before
                        )
                        h = states[-1]
                        if has_teacher:
                            teacher_actions = self.actor_critic.forward_original(
                                torch.cat((hist[:, :, -1], zs, vs), -1).flatten(0, 1)
                            ).unflatten(0, (steps, count))
                    else:
                        zs, vs, lvs = [], [], []
                        for k in range(start, stop):
                            if k:
                                h = h.masked_fill(batch["done"][k - 1, ids, None], 0)
                            hist, depth = self.inputs(window[k - start].float())
                            z, v, h, lv = self.perception(hist, depth, h)
                            zs.append(z)
                            vs.append(v)
                            lvs.append(lv)
                        zs, vs, lvs = torch.stack(zs), torch.stack(vs), torch.stack(lvs)
                    target_keys = ("hf", "hf_valid", "next_proprio", "next_valid", "velocity")
                    if not self.unified_terrain:
                        target_keys += ("hb", "hb_valid")
                    target = {
                        key: sources[key][start:stop, ids]
                        for key in target_keys
                    }
                    loss, parts = self.perception.prediction_loss(
                        zs, lvs, vs, target, cfg
                    )
                    if "rear" in batch:
                        valid_rear = batch["rear_valid"][start:stop, ids] & batch["rear_covered"][start:stop, ids]
                        rear_supervision[0] += valid_rear.sum()
                        rear_supervision[1] += valid_rear.any(-1).sum()
                        extra_loss, extra_parts = self.rear_prediction_loss(
                            states, teacher_actions, batch, ids, slice(start, stop),
                        )
                        loss = loss + extra_loss
                        parts.update(extra_parts)
                    # Consistency differentiates through the original actor into perception.
                    # Only the prediction optimizer owns and updates the perception parameters.
                    if (profile_gradients and rear_grad is None and "rear" in batch
                            and extra_parts["rear_map_loss"].detach() > 0):
                        grads = torch.autograd.grad(
                            extra_parts["rear_map_loss"], tuple(self.perception.gru.parameters()),
                            retain_graph=True,
                        )
                        rear_grad = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads])).detach()
                    if self._step(loss, "prediction", self.perception):
                        updates += 1
                        if profile_gradients or self.unified_terrain:
                            gru_norms.append(torch.linalg.vector_norm(torch.stack([
                                p.grad.detach().norm() for p in self.perception.gru.parameters()
                                if p.grad is not None
                            ])))
                    if teacher_actions is not None:
                        self.optimizers["ppo"].zero_grad(set_to_none=True)
                    h = h.detach()
                    stats.append(torch.stack([v.detach() for v in parts.values()]))
        metrics = {}
        if stats:
            metrics = {
                "Prediction/" + k: value
                for k, value in zip(parts, torch.stack(stats).mean(0).tolist())
            }
        metrics.update({
            "Prediction/update_batches": 1,
            "Prediction/tbptt_steps": min(t - burn_in, getattr(cfg, "tbptt_steps", t)),
            "Prediction/micro_batches": math.ceil(n / env_batch) * cfg.auxiliary_epochs,
            "Prediction/sequences": sequences,
            "Prediction/frames": sequences * (t - burn_in),
            "Prediction/burn_in_frames": sequences * burn_in,
            "Prediction/cnn_calls": cnn_calls,
            "Prediction/gru_calls": gru_calls,
            "Prediction/optimizer_steps": updates,
        })
        if "rear" in batch:
            pixels, frames = rear_supervision.tolist()
            metrics["Prediction/rear_supervised_pixels"] = pixels
            metrics["Prediction/rear_supervised_frames"] = frames
        for field, name in (("hb_valid", "base_supervised_pixels"),
                            ("hf_valid", "foot_supervised_pixels"),
                            ("next_valid", "next_proprio_supervised_frames")):
            if field in sources:
                metrics["Prediction/" + name] = sources[field][burn_in:].sum().item() * cfg.auxiliary_epochs
        if gru_norms:
            metrics["Prediction/gru_gradient_norm"] = torch.stack(gru_norms).mean().item()
        if rear_grad is not None:
            metrics["Prediction/rear_to_gru_gradient_norm"] = rear_grad.item()
        return metrics

    def update_foothold(self, targets):
        losses = []
        updates = 0
        for _ in range(getattr(self, "auxiliary_minibatches", self.cfg.mini_batches)):
            sample = targets.sample(self.cfg.foothold_batch_size)
            if sample is None:
                break
            loss = self.foothold.nll(*sample)
            updates += self._step(loss, "foothold", self.foothold)
            losses.append(loss.detach().item())
        return {
            "Foothold/nll": sum(losses) / len(losses) if losses else 0.0,
            "Foothold/labels_seen": targets.seen,
            "Foothold/optimizer_steps": updates,
        }

    def update_discriminators(self, batch):
        fake = batch["amp_policy"].flatten(0, 1)
        real = batch["amp_reference"].flatten(0, 1)
        groups = batch["groups"].flatten()

        def samples(data, ids):
            return data[ids.to(data.device)].to(self.device)

        valid = batch.get(
            "amp_valid", torch.ones_like(batch["groups"], dtype=torch.bool)
        ).flatten()
        disc = self.discriminators
        metrics = {"AMP/valid_fraction": valid.float().mean().item()}
        minibatches = getattr(self, "auxiliary_minibatches", self.cfg.mini_batches)
        updates = 0
        if self.cfg.discriminator_replay_size > 0:
            # Only the newest replay_size items survive a FIFO insertion.
            indices = valid.nonzero(as_tuple=False).flatten()
            if len(indices) > disc.replay_size:
                disc.replay_ptr.add_(len(indices) - disc.replay_size).remainder_(disc.replay_size)
                indices = indices[-disc.replay_size:]
            for ids in indices.split(4096):
                disc.push_replay(samples(fake, ids), groups[ids])
            metrics["AMP/replay_fraction"] = float(
                disc.replay_mask.float().mean().item()
            )
        for g, head in enumerate(disc.heads):
            selected = ((groups == g) & valid).nonzero(as_tuple=False).flatten()
            if not len(selected):
                continue
            # Normalize over real + current fake only (the replay is already normalized data's source,
            # so mixing it into the running statistics would double count stale batches).
            for ids in selected.split(4096):
                disc.update_normalization(torch.cat((samples(fake, ids), samples(real, ids))), g)
            replay = disc.sample_replay(g, len(selected), max_samples=4096)
            if replay is not None:
                replay = disc.normalize(replay, g).detach()
            losses = []
            accuracy = []
            for ids in selected[
                torch.randperm(len(selected), device=self.device)
            ].split(max(1, math.ceil(len(selected) / minibatches))):
                # Bound memory independently of the rollout size.
                ids = ids[:4096]
                p_cur = disc.normalize(samples(fake, ids), g).detach()
                p = p_cur if replay is None else torch.cat((p_cur, replay))
                r = disc.normalize(samples(real, ids), g).detach().requires_grad_(True)
                rp, fp = head(r), head(p)
                grad = torch.autograd.grad(rp.sum(), r, create_graph=True)[0]
                loss = (
                    0.5 * ((rp - 1).square().mean() + (fp + 1).square().mean())
                    + self.cfg.discriminator_gradient_penalty
                    * grad.square().sum(-1).mean()
                )
                updates += self._step(loss, "discriminators", disc)
                losses.append(loss.detach().item())
                accuracy.append(0.5 * ((rp.detach() > 0).float().mean() + (fp.detach() < 0).float().mean()))
            metrics[f"AMP/discriminator_{g}"] = sum(losses) / len(losses)
            metrics[f"AMP/discriminator_accuracy_{g}"] = torch.stack(accuracy).mean().item()
        metrics["AMP/optimizer_steps"] = updates
        return metrics

    def update(self, batch, targets, memory_snapshot=None, prediction=...):
        # Sanitise the stored rollout once. A single non-finite observation (physics blow-up on one
        # env) propagates into every branch and produced the "Non-finite prediction loss" crash.
        for key, value in batch.items():
            if not value.is_floating_point():
                continue
            if value.is_contiguous():
                value.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            else:
                batch[key] = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        if memory_snapshot is not None:
            memory_snapshot("sanitize")
        # No optimizer steps happen inside collection. PPO sees the exact stored actor inputs.
        if prediction is ...:
            prediction = batch
        elif prediction is not None and prediction is not batch:
            prediction = {
                key: value.to(self.device) if torch.is_tensor(value) and key != "observation" else value
                for key, value in prediction.items()
            }
            for value in prediction.values():
                if torch.is_tensor(value) and value.is_floating_point():
                    value.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
        metrics = {}
        for phase, update, argument in (
            ("ppo", self.update_ppo, batch),
            ("prediction", self.update_prediction, prediction),
            ("foothold", self.update_foothold, targets),
            ("discriminators", self.update_discriminators, batch),
        ):
            if argument is None:
                metrics["Prediction/update_batches"] = 0
                metrics["Prediction/optimizer_steps"] = 0
                metrics["Prediction/sequences"] = 0
                continue
            metrics.update(update(argument))
            self.optimizers[phase].zero_grad(set_to_none=True)
            if memory_snapshot is not None:
                memory_snapshot(phase)
        skipped = getattr(self, "skipped", {})
        for key, count in skipped.items():
            metrics[f"Train/skipped_{key}"] = float(count)
        return metrics
