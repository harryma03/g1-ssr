"""Per-term reward budget of the parkour-stairs task, measured *before* spending GPU hours.

The parkour task's reward group is inherited and then extended by three passes
(``_rebalance_rewards_for_ppo``, ``_add_stairs_foothold_rewards``, ``_add_gait_quality_rewards``), so
the per-step budget is only knowable by running the environment. A negative per-step total teaches
"die fast", and a single term above ~30% of the absolute budget starves the others -- both failure
modes were measured the hard way in earlier runs, hence this instrument.

It steps the real training environment with random actions (no policy, no GPU-heavy rollout) and
prints, for every reward term: mean contribution per step (already ``raw * weight``, dt-scaled the same
way PPO sees it), share of the absolute budget, and the total.

Usage::

    MUJOCO_GL=egl python scripts/stairs/reward_budget_probe.py --envs 32 --steps 200
    python scripts/stairs/reward_budget_probe.py --actions zero --steps 100   # standing behaviour
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

TASK = "Instinct-Parkour-Target-Amp-Stairs-G1-v0"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default=TASK)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--actions", choices=("random", "zero"), default="random")
    ap.add_argument("--sigma", type=float, default=0.3)
    ap.add_argument("--top", type=int, default=0, help="only print this many terms (0 = all)")
    ap.add_argument("--checkpoint", default=None,
                    help="measure the budget *under a trained policy* (the training distribution)")
    args = ap.parse_args(argv)

    import torch

    import instinct_mj.tasks  # noqa: F401
    from instinct_mj.tasks.registry import (
        load_env_cfg,
        load_env_cls,
        load_instinct_rl_cfg,
        load_runner_cls,
        load_vecenv_cls,
    )

    cfg = load_env_cfg(args.task, play=False)
    cfg.scene.num_envs = args.envs
    cfg.episode_length_s = 20.0
    # deterministic rewards: the probe measures the reward stack, not the robustness model
    for group in getattr(cfg, "observations", {}).values():
        for term in getattr(group, "terms", {}).values():
            params = getattr(term, "params", None)
            if isinstance(params, dict):
                params.pop("noise", None)
                params.pop("robust", None)
    cfg.events.pop("push_robot", None)

    env = load_env_cls(args.task)(cfg=cfg, device=args.device, render_mode=None)
    action_dim = int(env.action_manager.total_action_dim)
    print(f"[probe] task={args.task} envs={env.num_envs} action_dim={action_dim}")

    reset_out = env.reset()
    obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    del obs

    policy = None
    vec_env = None
    if args.checkpoint:
        agent_cfg = load_instinct_rl_cfg(args.task)
        vec_env = load_vecenv_cls(args.task)(
            env,
            policy_group=agent_cfg.policy_observation_group,
            critic_group=agent_cfg.critic_observation_group,
        )
        from instinct_rl.runners import OnPolicyRunner

        runner_cls = load_runner_cls(args.task) or OnPolicyRunner
        runner = runner_cls(vec_env, agent_cfg.to_dict(), log_dir=None, device=args.device)
        runner.load(args.checkpoint)
        policy = runner.get_inference_policy(device=args.device)
        reset_out = vec_env.reset()
        obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out

    dt = float(env.step_dt)
    sums: dict[str, float] = {}
    total = 0.0
    steps = 0
    episodes_done = 0
    for _ in range(args.steps):
        if policy is not None:
            with torch.no_grad():
                actions = policy(obs)
            out = vec_env.step(actions)
            obs = out[0]
        else:
            if args.actions == "zero":
                actions = torch.zeros(env.num_envs, action_dim, device=env.device)
            else:
                actions = torch.randn(env.num_envs, action_dim, device=env.device) * args.sigma
            out = env.step(actions)
        # MultiRewardManager keeps ``raw_value * weight`` (no dt) per term, grouped by reward group.
        for group, terms in env.reward_manager._termwise_reward_buf.items():
            for name, value in terms.items():
                key = name if group == "rewards" else f"{group}/{name}"
                sums[key] = sums.get(key, 0.0) + float(value.detach().double().mean()) * dt
        reward_out = out[1]
        if isinstance(reward_out, dict):
            task_rewards = reward_out.get("rewards", next(iter(reward_out.values())))
            total += float(task_rewards.sum(dim=-1).mean())
        elif torch.is_tensor(reward_out):
            total += float(reward_out.sum(dim=-1).mean())
        steps += 1
        dones = None
        if isinstance(out, tuple):
            for item in out[2:4]:
                if torch.is_tensor(item) and item.dtype == torch.bool and item.shape == (env.num_envs,):
                    dones = item if dones is None else (dones | item)
        if dones is not None:
            episodes_done += int(dones.sum())

    per_step = {k: v / max(steps, 1) for k, v in sums.items()}
    abs_budget = sum(abs(v) for v in per_step.values()) or 1e-9
    order = sorted(per_step, key=lambda k: abs(per_step[k]), reverse=True)
    print(f"\n[probe] mean per-step total = {total / max(steps, 1):+.5f}   "
          f"(dt = {dt:.3f})   terminations/step = {episodes_done / max(steps, 1) / env.num_envs:.3f}")
    print(f"{'term':34s} {'mean/step':>11s} {'share':>7s}")
    for shown, name in enumerate(order):
        if args.top and shown >= args.top:
            break
        print(f"{name:34s} {per_step[name]:+11.5f} {abs(per_step[name]) / abs_budget * 100:6.1f}%")
    positives = sum(v for v in per_step.values() if v > 0.0)
    negatives = sum(v for v in per_step.values() if v < 0.0)
    print(f"\n[probe] positives {positives:+.5f}/step   negatives {negatives:+.5f}/step   "
          f"ratio {positives / max(abs(negatives), 1e-9):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
