"""PPO over frozen rollout latents; independent prediction, contact and AMP updates."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from torch import nn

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
        self.perception = Perception(
            self.mirror, getattr(cfg, "gru_hidden_dim", 256), rear_dim,
            getattr(cfg, "rear_map_shape", (19, 11)),
        ).to(device)
        self.actor_critic = ActorCritic(
            cfg.initial_std, num_experts=cfg.moe_num_experts, rear_dim=rear_dim
        ).to(device)
        self.foothold = FootholdModel(
            cfg.foothold_sigma_min, cfg.foothold_sigma_max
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
        z, v, h, _ = self.perception(history, depth, hidden)
        features = [history[:, -1], z, v]
        if hasattr(self.perception, "rear_head"):
            features.append(self.perception.rear_head(h))
        return torch.cat(features, -1), h

    def _step(self, loss, key, module):
        # A single non-finite minibatch used to kill the whole run (observed twice: v19 at ~2470 and
        # v21 at ~1035, both "Non-finite prediction loss"). One poisoned sample is not a reason to lose
        # hours of training: skip the update, count it, and let the caller report the rate. If the rate
        # climbs, the caller still sees ``Train/skipped_*`` and can investigate.
        if not torch.isfinite(loss):
            self.skipped = getattr(self, "skipped", {})
            self.skipped[key] = self.skipped.get(key, 0) + 1
            self.optimizers[key].zero_grad(set_to_none=True)
            return False
        opt = self.optimizers[key]
        opt.zero_grad(set_to_none=True)
        try:
            loss.backward()
            nn.utils.clip_grad_norm_(module.parameters(), self.cfg.max_grad_norm)
            for p_ in module.parameters():
                if p_.grad is not None and not torch.isfinite(p_.grad).all():
                    opt.zero_grad(set_to_none=True)
                    self.skipped = getattr(self, "skipped", {})
                    self.skipped[key] = self.skipped.get(key, 0) + 1
                    return False
            opt.step()
        except FloatingPointError:
            self.optimizers[key].zero_grad(set_to_none=True)
            self.skipped = getattr(self, "skipped", {})
            self.skipped[key] = self.skipped.get(key, 0) + 1
            return False
        return True

    def update_ppo(self, batch):
        cfg = self.cfg
        self._kl_accum = getattr(self, "_kl_accum", [])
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
        obs = torch.cat((x, m.actor(x)))
        states = torch.cat((state, m.critic(state)))
        actions = torch.cat((a, m.action(a)))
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
        old_logp = flatten(batch["logp"]).repeat(2)
        has_teacher = "teacher_valid" in batch and bool(batch["teacher_valid"].any())
        if has_teacher:
            targets = flatten(batch["teacher_action"])
            teacher_mean = torch.cat((targets, m.action(targets)))
            teacher_valid = flatten(batch["teacher_valid"]).repeat(2)
        old_mean = torch.cat((flatten(batch["mean"]), m.action(flatten(batch["mean"]))))
        old_std = torch.cat(
            (flatten(batch["std"]), flatten(batch["std"])[..., m.joint_index])
        )
        metrics = {}
        n = len(obs)
        size = math.ceil(n / cfg.mini_batches)
        stats = []
        backward_losses = []
        for _ in range(cfg.epochs):
            for ids in torch.randperm(n, device=self.device).split(size):
                dist = self.actor_critic.distribution(obs[ids])
                logp = dist.log_prob(actions[ids]).sum(-1)
                ratio = (logp - old_logp[ids]).exp()
                surrogate = -torch.minimum(
                    ratio * weighted[ids],
                    ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * weighted[ids],
                )
                policy = surrogate.mean()
                value = self.actor_critic.value(states[ids])
                vclip = values[ids] + (value - values[ids]).clamp(-cfg.clip, cfg.clip)
                value_error = torch.maximum(
                    (value - returns[ids]).square(), (vclip - returns[ids]).square()
                )
                if style_mask is not None:
                    mask = torch.stack((torch.ones_like(style_mask[ids]),
                                        torch.ones_like(style_mask[ids]), style_mask[ids]), -1)
                    value_error = value_error * mask
                    backward = obs[ids, 6] < 0
                    backward_losses.append((surrogate.detach() * backward).sum())
                vloss = value_error.mean()
                entropy = dist.entropy().sum(-1).mean()
                loss = policy + cfg.value_coef * vloss - cfg.entropy_coef * entropy
                if has_teacher:
                    from .memory import masked_mean

                    consistency = (dist.loc - teacher_mean[ids]).square().mean(-1)
                    loss = loss + cfg.teacher_coef * masked_mean(consistency, teacher_valid[ids])
                with torch.no_grad():
                    kl_per_sample = (
                        torch.log(dist.scale / old_std[ids])
                        + (old_std[ids].square() + (old_mean[ids] - dist.loc).square())
                        / (2 * dist.scale.square())
                        - 0.5
                    ).sum(-1)
                    # Mirrored behavior is a pushforward, not the old policy evaluated
                    # at the mirrored state. Its initial asymmetry must not collapse
                    # the learning rate before a single PPO update has occurred.
                    original = ids < len(x)
                    kl = (
                        kl_per_sample[original].mean()
                        if original.any()
                        else kl_per_sample.new_zeros(())
                    )
                    augmented_kl = kl_per_sample.mean()
                    # 2026-11-15 failure analysis §8.1: adapting the rate inside the minibatch loop let
                    # five epochs x four minibatches multiply it by up to 1.05**20 ~ 2.65 per
                    # iteration. Record the KL here and adjust once per iteration in `finish_kl`.
                    self._kl_accum.append(float(kl))
                self._step(loss, "ppo", self.actor_critic)
                with torch.no_grad():
                    self.actor_critic.log_std.clamp_(
                        min=math.log(cfg.min_std), max=math.log(2.0)
                    )
                stats.append(
                    torch.stack(
                        (
                            policy.detach(),
                            vloss.detach(),
                            entropy.detach(),
                            kl.detach(),
                            ((ratio - 1).abs() > cfg.clip).float().mean().detach(),
                            augmented_kl.detach(),
                        )
                    )
                )
        if stats:
            for key, value in zip(
                ("policy", "value", "entropy", "kl", "clip_fraction", "augmented_kl"),
                torch.stack(stats).mean(0),
            ):
                metrics["PPO/" + key] = value.item()
        # Adaptive learning rate, applied ONCE per iteration on the mean minibatch KL. The previous
        # per-minibatch rule could multiply the rate by 1.05**20 ~ 2.65 inside one iteration
        # (failure analysis 2026-11-15 §8.1), which is not a stable schedule.
        kl_accum = getattr(self, "_kl_accum", [])
        if kl_accum:
            mean_kl = sum(kl_accum) / len(kl_accum)
            lr = self.optimizers["ppo"].param_groups[0]["lr"]
            if mean_kl > cfg.desired_kl * 2:
                lr = max(1e-5, lr / 1.5)
            elif 0 < mean_kl < cfg.desired_kl / 2:
                lr = min(cfg.learning_rate, lr * 1.5)
            else:
                lr = min(cfg.learning_rate, lr * 1.02)
            for g in self.optimizers["ppo"].param_groups:
                g["lr"] = lr * g.get("lr_scale", 1.0)
            self._kl_accum = []
        metrics["PPO/lr"] = self.optimizers["ppo"].param_groups[0]["lr"]
        if backward_losses:
            count = 2 * cfg.epochs * (x[:, 6] < 0).sum().clamp_min(1)
            metrics["Loss/backward_policy"] = (torch.stack(backward_losses).sum() / count).item()
        return metrics

    def update_prediction(self, batch):
        cfg = self.cfg
        t, n = batch["observation"].shape[:2]
        stats = []
        has_teacher = "teacher_valid" in batch and bool(batch["teacher_valid"].any())
        for _ in range(cfg.auxiliary_epochs):
            for ids in torch.randperm(n, device=self.device).split(
                cfg.auxiliary_env_batch
            ):
                h = batch["initial_hidden"][ids].detach()
                chunk = getattr(cfg, "tbptt_steps", t)
                for start in range(0, t, chunk):
                    stop = min(start + chunk, t)
                    zs = []
                    vs = []
                    lvs = []
                    rear_maps = []
                    teacher_actions = []
                    for k in range(start, stop):
                        if k:
                            h = h.masked_fill(batch["done"][k - 1, ids, None], 0)
                        hist, depth = self.inputs(batch["observation"][k, ids].float())
                        z, v, h, lv = self.perception(hist, depth, h)
                        zs.append(z)
                        vs.append(v)
                        lvs.append(lv)
                        if "rear" in batch:
                            rear_maps.append(self.perception.rear_decoder(self.perception.rear_head(h)))
                        if has_teacher:
                            teacher_actions.append(self.actor_critic.forward_original(
                                torch.cat((hist[:, -1], z, v), -1)
                            ))
                    target = {
                        key: batch[key][start:stop, ids]
                        for key in (
                            "hb",
                            "hf",
                            "hb_valid",
                            "hf_valid",
                            "next_proprio",
                            "next_valid",
                            "velocity",
                        )
                    }
                    loss, parts = self.perception.prediction_loss(
                        torch.stack(zs), torch.stack(lvs), torch.stack(vs), target, cfg
                    )
                    if rear_maps:
                        from .memory import memory_loss

                        extra_loss, extra_parts = memory_loss(
                            torch.stack(rear_maps),
                            torch.stack(teacher_actions) if has_teacher else None,
                            batch, ids, cfg,
                            slice(start, stop),
                        )
                        loss = loss + extra_loss
                        parts.update(extra_parts)
                    # Consistency differentiates through the original actor into perception.
                    # Only the prediction optimizer owns and updates the perception parameters.
                    self._step(loss, "prediction", self.perception)
                    if teacher_actions:
                        self.optimizers["ppo"].zero_grad(set_to_none=True)
                    h = h.detach()
                    stats.append({k: v.detach().item() for k, v in parts.items()})
        return (
            {"Prediction/" + k: sum(s[k] for s in stats) / len(stats) for k in stats[0]}
            if stats
            else {}
        )

    def update_foothold(self, targets):
        losses = []
        for _ in range(self.cfg.mini_batches):
            sample = targets.sample(self.cfg.foothold_batch_size)
            if sample is None:
                break
            loss = self.foothold.nll(*sample)
            self._step(loss, "foothold", self.foothold)
            losses.append(loss.detach().item())
        return {
            "Foothold/nll": sum(losses) / len(losses) if losses else 0.0,
            "Foothold/labels_seen": targets.seen,
        }

    def update_discriminators(self, batch):
        fake = batch["amp_policy"].flatten(0, 1)
        real = batch["amp_reference"].flatten(0, 1)
        groups = batch["groups"].flatten()
        valid = batch.get(
            "amp_valid", torch.ones_like(batch["groups"], dtype=torch.bool)
        ).flatten()
        disc = self.discriminators
        metrics = {"AMP/valid_fraction": valid.float().mean().item()}
        if self.cfg.discriminator_replay_size > 0:
            disc.push_replay(fake[valid], groups[valid])
            metrics["AMP/replay_fraction"] = float(
                disc.replay_mask.float().mean().item()
            )
        for g, head in enumerate(disc.heads):
            selected = ((groups == g) & valid).nonzero(as_tuple=False).flatten()
            if not len(selected):
                continue
            # Normalize over real + current fake only (the replay is already normalized data's source,
            # so mixing it into the running statistics would double count stale batches).
            disc.update_normalization(torch.cat((fake[selected], real[selected])), g)
            replay = disc.sample_replay(g, len(selected))
            losses = []
            for ids in selected[
                torch.randperm(len(selected), device=self.device)
            ].split(max(1, math.ceil(len(selected) / self.cfg.mini_batches))):
                # Bound memory independently of the rollout size.
                ids = ids[:4096]
                p_cur = disc.normalize(fake[ids], g).detach()
                p = p_cur if replay is None else torch.cat((p_cur, disc.normalize(replay, g).detach()))
                r = disc.normalize(real[ids], g).detach().requires_grad_(True)
                rp, fp = head(r), head(p)
                grad = torch.autograd.grad(rp.sum(), r, create_graph=True)[0]
                loss = (
                    0.5 * ((rp - 1).square().mean() + (fp + 1).square().mean())
                    + self.cfg.discriminator_gradient_penalty
                    * grad.square().sum(-1).mean()
                )
                self._step(loss, "discriminators", disc)
                losses.append(loss.detach().item())
            metrics[f"AMP/discriminator_{g}"] = sum(losses) / len(losses)
        return metrics

    def update(self, batch, targets):
        # Sanitise the stored rollout once. A single non-finite observation (physics blow-up on one
        # env) propagates into every branch and produced the "Non-finite prediction loss" crash.
        for key, value in batch.items():
            if torch.is_tensor(value) and value.is_floating_point():
                if not torch.isfinite(value).all():
                    batch[key] = torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0)
        # No optimizer steps happen inside collection. PPO sees the exact stored actor inputs.
        metrics = self.update_ppo(batch)
        metrics.update(self.update_prediction(batch))
        metrics.update(self.update_foothold(targets))
        metrics.update(self.update_discriminators(batch))
        skipped = getattr(self, "skipped", {})
        for key, count in skipped.items():
            metrics[f"Train/skipped_{key}"] = float(count)
        return metrics
