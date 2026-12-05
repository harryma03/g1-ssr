"""SSR Sec. 3.2 adapted to SuperMimic's differentiable actor updates.

Only simulator transitions supervise the [256, 128] ELU predictor. Targets are the
first sustained future contact of a currently swinging foot, in the source
root's gravity-aligned yaw frame. No target crosses a reset or replay boundary.
Unlike PPO SSR, BPTT needs a smooth support indicator. Gaussian quadrature and a
sigmoid surrogate provide input gradients through a frozen predictor. Neither
this model nor the privileged heightmap becomes a policy/export input.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from ..mdp import INV_DIM, invariant_features, unflatten_state
from ..networks import RunningNorm, mlp
from ..rotations import mv, yaw_mat


def first_contact(contact, done, swinging, sustained=2):
    """(B,T,2) post-step contacts -> first valid landing index and (B,2) mask.

    A contact must last ``sustained`` steps. A terminal transition and everything
    after it are invalid, including timeout transitions (conservative censoring).
    Unobserved landings are censored, never replaced by the window's last frame.
    """
    if not 1 <= sustained <= contact.shape[1]:
        raise ValueError("invalid sustained contact window")
    alive = (~done).int().cumprod(1).bool()
    valid = (contact.bool() & alive[..., None]).unfold(1, sustained, 1).all(-1)
    found = valid.any(1) & swinging.bool()
    index = valid.int().argmax(1)
    return index, found


def local_xy(world, root_p, root_R):
    return mv(yaw_mat(root_R).transpose(-1, -2)[:, None], world - root_p[:, None])[..., :2]


def gaussian_nll(mu, sigma, target, mask):
    # Isotropic TWO-dimensional Gaussian: 2 log(sigma), not log(sigma).
    error2 = (mu - target).square().sum(-1)
    loss = error2 / (2 * sigma.square()) + 2 * sigma.log()
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def action_second_difference(a, previous, previous2):
    return (a - 2 * previous + previous2).square().mean(-1)


def support_terrain_columns(generator):
    """Match the generator's curriculum / proportion-based column assignment.

    SSR disables flat-sole guidance on slopes (Appendix A.3). This concerns the
    geometric reward only; slope transitions can still supervise the predictor.
    """
    names = list(generator.sub_terrains)
    if generator.curriculum:
        indices = range(len(names))
    else:
        weights = np.array([s.proportion for s in generator.sub_terrains.values()])
        cumulative = (weights / weights.sum()).cumsum()
        indices = np.searchsorted(cumulative, np.arange(generator.num_cols) / generator.num_cols + .001, side="right")
    return ["slope" not in names[i].lower() for i in indices]


class FootholdPredictor(nn.Module):
    def __init__(self, input_dim, sigma_min=0.015, sigma_max=0.25):
        super().__init__()
        if not 0 < sigma_min < sigma_max:
            raise ValueError("require 0 < foothold_sigma_min < foothold_sigma_max")
        self.norm = RunningNorm(input_dim)
        self.net = mlp(input_dim, [256, 128], 6)
        self.sigma_min, self.sigma_max = sigma_min, sigma_max

    def forward(self, features):
        out = self.net(self.norm(features)).reshape(-1, 2, 3)
        sigma = self.sigma_min + (self.sigma_max - self.sigma_min) * out[..., 2].sigmoid()
        return out[..., :2], sigma


class SoleSupport:
    def __init__(self, scanner, cfg, device):
        self.scanner, self.cfg = scanner, cfg
        length, width, spacing = (cfg[f"foothold_patch_{k}"] for k in ("length", "width", "resolution"))
        if min(length, width, spacing, cfg["foothold_softness"], cfg["foothold_reward_variance"]) <= 0:
            raise ValueError("sole dimensions, softness and reward variance must be positive")
        x = torch.linspace(-length / 2, length / 2, math.ceil(length / spacing) + 1, device=device)
        y = torch.linspace(-width / 2, width / 2, math.ceil(width / spacing) + 1, device=device)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        # 前掌支撑：裁掉脚后跟（人类上窄台阶时脚跟本就悬空，0.20 m 踏面上全脚掌无解）。
        keep = xx >= float(cfg["foothold_patch_heel_cut"])
        if not bool(keep.any()):
            raise ValueError("foothold_patch_heel_cut leaves no support points")
        self.patch = torch.stack((xx[keep], yy[keep], torch.zeros_like(xx[keep])), -1)
        nodes = torch.tensor([-math.sqrt(3), 0, math.sqrt(3)], device=device)
        xx, yy = torch.meshgrid(nodes, nodes, indexing="ij")
        self.nodes = torch.stack((xx.flatten(), yy.flatten()), -1)
        weights = torch.tensor([1 / 6, 2 / 3, 1 / 6], device=device)
        self.weights = (weights[:, None] * weights[None, :]).flatten()

    def deficiency(self, centers, rotations, *, imagined=False, hard=False):
        """Sole centers (B,K,3), orientations (B,K,3,3) -> unsupported fractions.

        Actual soles use the full foot orientation and each patch point's height;
        imagined soles use the highest terrain point, as in SSR Eq. 2. Missing
        terrain/out-of-map queries are unsupported rather than a flat safe floor.
        """
        # Matmul avoids materializing a (B,K,patch,3,3) broadcast product for
        # the large BPTT batch (horizon * policy minibatch).
        points = centers[..., None, :] + (rotations @ self.patch.T).transpose(-1, -2)
        shape = points.shape[:-1]
        z = self.scanner.ground_height(points[..., :2].reshape(points.shape[0], -1, 2)).reshape(shape)
        ny, nx = self.scanner.heights.shape[-2:]
        xy = points[..., :2]
        inside = ((xy[..., 0] >= self.scanner.x0) & (xy[..., 0] <= self.scanner.x0 + (nx - 1) * self.scanner.res)
                  & (xy[..., 1] >= self.scanner.y0) & (xy[..., 1] <= self.scanner.y0 + (ny - 1) * self.scanner.res))
        valid = inside & (z > -50)
        height = z.amax(-1, keepdim=True) if imagined else points[..., 2]
        gap = height - z
        tolerance = self.cfg["foothold_height_tolerance"]
        support = (gap < tolerance).float() if hard else torch.sigmoid((tolerance - gap) / self.cfg["foothold_softness"])
        return 1 - (support * valid).mean(-1)

    def expected_deficiency(self, mu_world, sigma, foot_R):
        # Freeze uncertainty for the actor: it must move the mean, not inflate
        # the predicted variance to escape a bad foothold. Nodes are isotropic.
        xy = mu_world[..., None, :] + sigma.detach()[..., None, None] * self.nodes
        centers = torch.cat((xy, torch.zeros_like(xy[..., :1])), -1)
        B, F, Q, _ = centers.shape
        rotations = yaw_mat(foot_R)[:, :, None].expand(-1, -1, Q, -1, -1)
        rho = self.deficiency(centers.reshape(B, F * Q, 3), rotations.reshape(B, F * Q, 3, 3), imagined=True)
        return (rho.reshape(B, F, Q) * self.weights).sum(-1)


class FootholdGuidance:
    """Training-only owner; checkpoint separately from the deployable actor."""

    def __init__(self, mdp, cfg, device):
        self.mdp, self.cfg, self.device = mdp, cfg, device
        if cfg["foothold_future_steps"] < cfg["foothold_contact_steps"] or cfg["foothold_contact_steps"] < 1:
            raise ValueError("invalid foothold contact horizon")
        if cfg["buffer_steps"] < cfg["foothold_future_steps"]:
            raise ValueError("replay buffer must cover foothold_future_steps")
        if mdp.scanner.res > cfg["foothold_patch_resolution"] + 1e-8:
            raise ValueError("foothold guidance requires --agent.heightmap-resolution <= foothold_patch_resolution (0.025)")
        if cfg["foothold_foot_patch_resolution"] < mdp.scanner.res - 1e-8:
            raise ValueError(
                "foothold_foot_patch_resolution must be >= the heightmap resolution "
                f"({mdp.scanner.res} m); a finer per-foot patch only interpolates the same map"
            )
        self.foot_patch = self.foot_patch_offsets(cfg, device) if cfg["foothold_foot_patch"] else torch.zeros(0, 2)
        self.use_foot_velocity = bool(cfg["foothold_foot_velocity"])
        self.patch_dim = 2 * self.foot_patch.shape[0]
        self.input_dim = self.feature_dim(cfg, mdp)
        self.model = FootholdPredictor(self.input_dim, cfg["foothold_sigma_min"], cfg["foothold_sigma_max"]).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg["foothold_lr"])
        self.support = SoleSupport(mdp.scanner, cfg, device)
        self.updates = 0
        self.validation_error = float("inf")
        self.validation_updates = -1

    @staticmethod
    def feature_dim(cfg, mdp) -> int:
        """Predictor input dimension for ``cfg`` on this scanner (without/with the per-foot terms)."""
        points = 2 * FootholdGuidance.foot_patch_offsets(cfg, "cpu").shape[0] if cfg["foothold_foot_patch"] else 0
        return INV_DIM + mdp.scanner.num_rays + 29 * 2 + 3 + 4 + 6 + points + 6 * int(cfg["foothold_foot_velocity"])

    @staticmethod
    def foot_patch_offsets(cfg, device):
        """(P, 2) per-foot terrain lattice around the sole center, in the source root yaw frame [m].

        SSR's privileged state carries a 10 x 5 height map per foot sampled every 2.5 cm. The same
        sampling is used here, but the lattice reaches ahead of the foot: at 0.45-1.0 m/s the contact
        of the current swing is tens of centimetres in front of the sole, which a sole-sized map
        cannot resolve. Only the predictor sees this map (training-only head).
        """
        res = float(cfg["foothold_foot_patch_resolution"])
        x = torch.arange(-float(cfg["foothold_foot_patch_backward"]), float(cfg["foothold_foot_patch_forward"]) + res * .5, res,
                         device=device)
        y = torch.arange(-float(cfg["foothold_foot_patch_lateral"]), float(cfg["foothold_foot_patch_lateral"]) + res * .5, res,
                         device=device)
        xx, yy = torch.meshgrid(x, y, indexing="ij")
        return torch.stack((xx.flatten(), yy.flatten()), -1)

    def _feet(self, S):
        """Sole centers, foot rotations and sole-center velocities (world frame, from the differentiable FK)."""
        p, R, V, W = self.mdp.kin.forward(*S)
        p, R, V, W = p[:, 1:3], R[:, 1:3], V[:, 1:3], W[:, 1:3]
        offset = p.new_tensor([self.cfg["foothold_center_x"], 0., -self.mdp.params["feet_at_plane"]["height_offset"]])
        center = p + mv(R, offset)
        return center, R, V + torch.cross(W, center - p, dim=-1)

    def soles(self, S):
        feet, R, _ = self._feet(S)
        return feet, R

    def foot_height_patch(self, S, feet):
        """(B, 2 * P) terrain heights under and ahead of each sole at the per-foot patch resolution.

        Heights are measured from the root exactly like ``mdp.scan`` (``root z - terrain z``, clipped
        at the scanner's max distance), so the term does not encode the terrain's absolute elevation.
        The lattice is expressed in the source root yaw frame, the frame of the supervised target.
        """
        p = S[0]
        H = yaw_mat(S[1])[..., :2, :2]
        # World offset -> source yaw frame (row-vector convention: v_b = v_w @ H = H^T v_w).
        local = torch.matmul(feet[..., :2] - p[:, None, :2], H).unsqueeze(2) + self.foot_patch.view(1, 1, -1, 2)
        xy = p[:, None, None, :2] + torch.matmul(local, H.transpose(-1, -2)[:, None])
        ground = self.mdp.scanner.ground_height(xy.reshape(xy.shape[0], -1, 2))
        return torch.clamp(p[:, 2:3] - ground, max=self.mdp.scanner.max_distance)

    def foot_velocity_features(self, S, V):
        """(B, 6) per-foot linear velocities in the source root yaw frame [m/s]."""
        return mv(yaw_mat(S[1]).transpose(-1, -2)[:, None], V).flatten(1)

    def features(self, S, a, a_prev, cmd, timers, velocity=None):
        """Predictor input at ``S``; ``velocity`` overrides the pose-derived command.

        Training passes the command parameters ``cmd`` and derives the command from the
        state (the ``PoseVelocityCommand`` of the task). Play-time visualization passes the
        command the policy observes instead, because the teleop task publishes the sticks in
        the same 3-dim slot without a target point. The layout is identical either way.

        Besides the task's 10 cm height scan this includes SSR's per-foot 2.5 cm height maps
        (:meth:`foot_height_patch`) and the per-foot velocities, both in the source yaw frame.
        """
        feet, _, V = self._feet(S)
        relative = mv(yaw_mat(S[1]).transpose(-1, -2)[:, None], feet - S[0][:, None])
        velocity = self.mdp.velocity_command(S, cmd) if velocity is None else velocity
        parts = [invariant_features(S), self.mdp.scan(S), a, a_prev, velocity, timers, relative.flatten(1)]
        if self.patch_dim:
            parts.append(self.foot_height_patch(S, feet))
        if self.use_foot_velocity:
            parts.append(self.foot_velocity_features(S, V))
        return torch.cat(parts, -1)

    @torch.no_grad()
    def sample(self, buffer, envs):
        B, T = self.cfg["foothold_batch"], self.cfg["foothold_future_steps"]
        pool = envs if isinstance(envs, torch.Tensor) else torch.arange(*envs, device=self.device)
        if buffer.size < T or pool.numel() == 0:
            return None
        age = torch.randint(buffer.size - T + 1, (B,), device=self.device)
        env = pool[torch.randint(pool.numel(), (B,), device=self.device)]
        rows = buffer._row(age[:, None] + torch.arange(T, device=self.device))
        data = buffer.data
        r0 = rows[:, 0]
        S = unflatten_state(data["s"][r0, env])
        timers = data["timers"][r0, env]
        # Instantaneous contact timers, NOT the max force over sensor history.
        contact = data["timers1"][rows, env[:, None], 2:] > 0
        index, mask = first_contact(contact, data["done"][rows, env[:, None]], timers[:, :2] > 0,
                                    self.cfg["foothold_contact_steps"])
        landing_rows = rows.gather(1, index)
        S_land = unflatten_state(data["s1"][landing_rows, env[:, None]].reshape(B * 2, -1))
        feet, _ = self.soles(S_land)
        target_world = feet.reshape(B, 2, 2, 3)[:, torch.arange(2), torch.arange(2)]
        target = local_xy(target_world, S[0], S[1])
        features = self.features(S, data["a"][r0, env], data["a_prev"][r0, env], data["cmd"][r0, env], timers)
        return features, target, mask

    def update(self, buffer):
        batch = self.sample(buffer, buffer.train_envs)
        if batch is None or not batch[2].any():
            return {}
        x, target, mask = batch
        self.model.norm.update(x[mask.any(-1)])
        mu, sigma = self.model(x)
        loss = gaussian_nll(mu, sigma, target, mask)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        if torch.isfinite(grad):
            self.optimizer.step()
            self.updates += 1
        return {"foothold/nll": float(loss.detach()), "foothold/valid_fraction": float(mask.float().mean()),
                "foothold/train_error_m": float((mu.detach() - target).norm(dim=-1)[mask].mean()),
                "foothold/sigma_m": float(sigma.detach()[mask].mean())}

    @torch.no_grad()
    def validate(self, buffer):
        batch = self.sample(buffer, buffer.holdout_envs)
        if batch is None or batch[2].sum() < 32:
            self.validation_error = float("inf")
            return {"foothold/validation_valid": 0.}
        x, target, mask = batch
        mu, sigma = self.model(x)
        error = (mu - target).norm(dim=-1)
        self.validation_error = float(error[mask].mean())
        self.validation_updates = self.updates
        return {"foothold/validation_valid": float(mask.sum()), "foothold/heldout_error_m": self.validation_error,
                "foothold/heldout_2sigma_coverage": float((error[mask] <= 2 * sigma[mask]).float().mean()),
                "foothold/guidance_scale": self.scale()}

    def scale(self):
        c = self.cfg
        fresh = 0 <= self.updates - self.validation_updates <= 2 * c["log_interval"]
        if not fresh or self.validation_error > c["foothold_max_error_m"]:
            return 0.
        return max(0., min(1., (self.updates - c["foothold_warmup_updates"]) / max(1, c["foothold_ramp_updates"])))

    def reward(self, S, a, a_prev, cmd, timers, eligible):
        feet, foot_R = self.soles(S)
        stance = (timers[:, 2:] / self.mdp.dt).clamp(0, 1).detach()
        rho_stance = self.support.deficiency(feet, foot_R)
        scale = self.scale()
        # if scale > 0:
        #     mu, sigma = self.model(self.features(S, a, a_prev, cmd, timers))
        #     H = yaw_mat(S[1])[..., :2, :2]
        #     world = S[0][:, None, :2] + mv(H[:, None], mu)
        #     rho_swing = self.support.expected_deficiency(world, sigma, foot_R)
        # else:
        #     rho_swing = torch.zeros_like(rho_stance)
        
        if scale > 0:
            mu, sigma = self.model(self.features(S, a, a_prev, cmd, timers))
            H = yaw_mat(S[1])[..., :2, :2]
            world = S[0][:, None, :2] + mv(H[:, None], mu)
            rho_swing = self.support.expected_deficiency(world, sigma, foot_R)
            # 侧向跨步惩罚：预测落点相对当前脚的横向位移（与踏面宽度无关）
            feet_local = mv(H.transpose(-1, -2)[:, None], feet[..., :2] - S[0][:, None, :2])   # (B,2,2)
            lat_step = mu[..., 1] - feet_local[..., 1]                                        # (B,2)
           
            # stray = (lat_step / self.cfg["foothold_lateral_step_scale"]).pow(2)
            # foothold.py, reward() 里
            excess = (lat_step.abs() - self.cfg["foothold_lateral_step_deadband"]).clamp(min=0.0)
            stray = (excess / self.cfg["foothold_lateral_step_scale"]).pow(2)
            # 落点抬升：q 分不清"台阶前的平地"和"踏面"（两者 rho 都约 0），
            # 于是策略学会"落在台阶前"。这里直接奖励"落在更高的地形上"，
            # 只与台阶级高有关、与踏面宽度无关；乘 q_swing 避免往墙顶/箱沿落刷分。
            h_land = self.mdp.scanner.ground_height(world[..., :2])            # (B,2)
            h_now = self.mdp.scanner.ground_height(feet[..., :2])              # (B,2)
            rise = (h_land - h_now).clamp(0.0, self.cfg["foothold_rise_max"])
            r_rise = self.cfg["foothold_rise_coef"] * rise                     # (B,2)，乘 q_swing 放在下面
        else:
            rho_swing = torch.zeros_like(rho_stance)
            stray = torch.zeros_like(rho_stance)
            r_rise = torch.zeros_like(rho_stance)
        # Stance support is geometric and needs no predictor warm-up. Swing is
        # separately gated by held-out accuracy, curriculum, and update ramp.

        var = self.cfg["foothold_reward_variance"]
        # The swing branch may use a sharper kernel than the stance branch: sharpening only the landing
        # term forces precise placement near a step edge without making "standing on a step edge" (the
        # stance branch) more expensive than it already is.
        var_sw = float(self.cfg.get("foothold_reward_variance_swing", var))
        q_stance = torch.exp(-rho_stance.square() / var)                 # (B,2) 每只脚
        q_swing = torch.exp(-rho_swing.square() / var_sw)                # (B,2)
        # Command gate: with no motion command the swing branch must pay nothing, otherwise standing
        # still can be farmed by lifting a foot ("marching in place") for +foothold per swing.
        vc = self.mdp.velocity_command(S, cmd)
        move = ((torch.linalg.vector_norm(vc[..., :2], dim=-1) > 0.15) | (vc[..., 2].abs() > 0.15)).float()
        sw = (scale * eligible[:, 1:2] * move[:, None])                   # (B,1) 摆动分支门控
        b_st = self.cfg["foothold_reward_baseline"]            # 1.0 → 平站=0
        b_sw = self.cfg["foothold_reward_baseline_swing"]      # 0.3 → 落点差要扣分
        # per_foot = stance * (q_stance - b_st) + (1 - stance) * sw * (q_swing - b_sw)
        # return per_foot.sum(-1) * eligible[:, 0] * self.cfg["foothold_reward_coef"] * self.mdp.dt
        per_foot = stance * (q_stance - b_st) + (1 - stance) * sw * (
            (q_swing - b_sw)
            - self.cfg["foothold_lateral_step_coef"] * stray
            + r_rise * q_swing          # 只奖励"落在高处且支撑好"的落点
        )
        return per_foot.sum(-1) * eligible[:, 0] * self.cfg["foothold_reward_coef"] * self.mdp.dt


    def state_dict(self):
        return {"model": self.model.state_dict(), "optimizer": self.optimizer.state_dict(), "updates": self.updates}

    def load_state_dict(self, state):
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.updates = state["updates"]
        # Revalidate on new replay data before enabling guidance after a resume.
        self.validation_error, self.validation_updates = float("inf"), -1
