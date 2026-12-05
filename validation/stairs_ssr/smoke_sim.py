"""Bounded simulator integration check; writes only to a caller-selected temporary directory.

Run with the project interpreter, --device cuda:0. This is not a training launch.
"""

import argparse
from pathlib import Path

import torch

import instinct_mj.tasks  # noqa: F401 -- register task factories
from instinct_mj.tasks.registry import (
    load_env_cfg,
    load_env_cls,
    load_instinct_rl_cfg,
    load_runner_cls,
    load_vecenv_cls,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    task = "Instinct-stairs-Teleop-PPO-G1-V0"
    cfg = load_env_cfg(task)
    cfg.scene.num_envs = 4
    cfg.scene.terrain.terrain_generator.num_rows = 2
    cfg.scene.terrain.max_init_terrain_level = 1
    cfg.scene.terrain.terrain_generator.use_cache = False
    agent = load_instinct_rl_cfg(task)
    agent.num_steps_per_env = 8
    agent.ssr.epochs = 1
    agent.ssr.mini_batches = 2
    agent.ssr.auxiliary_env_batch = 2
    agent.ssr.foothold_replay_size = 128
    agent.ssr.contact_horizon = 8
    env = load_env_cls(task)(cfg, device=args.device)
    wrapped = load_vecenv_cls(task)(env)
    try:
        runner = load_runner_cls(task)(
            wrapped, agent.to_dict(), log_dir=args.output, device=args.device
        )
        batch = runner.collect()
        for k, v in batch.items():
            assert torch.isfinite(v).all(), k
        print("SMOKE_SHAPES", {k: tuple(v.shape) for k, v in batch.items()}, flush=True)
        metrics = runner.alg.update(batch, runner.targets)
        assert all(torch.isfinite(torch.tensor(x)) for x in metrics.values())
        path = Path(args.output) / "smoke.pt"
        runner.current_learning_iteration = 1
        runner.save(path)
        before = {name: len(opt.state) for name, opt in runner.alg.optimizers.items()}
        runner.load(path)
        assert before == {
            name: len(opt.state) for name, opt in runner.alg.optimizers.items()
        }
        assert runner.current_learning_iteration == 1
        obs, info = wrapped.get_observations()
        policy = runner.get_inference_policy()
        action = policy(obs)
        assert action.shape == (4, 29) and torch.isfinite(action).all()
        # Exercise a pure timeout and a simultaneous fall+timeout through real
        # partial resets, including observation histories and pending contact labels.
        runner._observations = info["observations"]
        history = obs[:, :768].reshape(4, 8, 96).clone()
        manager = env.termination_manager
        compute = manager.compute

        def forced_boundaries():
            compute()
            manager._terminated_buf[:] = False
            manager._truncated_buf[:] = False
            manager._truncated_buf[:2] = True
            manager._terminated_buf[1] = True
            return manager.dones

        try:
            manager.compute = forced_boundaries
            after, _, record = runner.rollout_step(obs, info["observations"]["critic"])
        finally:
            manager.compute = compute
        assert record["done"].tolist() == [True, True, False, False]
        assert record["terminated"].tolist() == [False, True, False, False]
        assert not runner.hidden[:2].any() and not runner.targets.pending[:, :2].any()
        assert not env.episode_length_buf[:2].any()
        torch.testing.assert_close(record["next_proprio"][:, 67:96], record["action"])
        torch.testing.assert_close(
            after[:, :768].reshape(4, 8, 96)[2:, :-1], history[2:, 1:]
        )
        runner.learn(1)
        assert runner.current_learning_iteration == 2
        assert (Path(args.output) / "model_2.pt").is_file()
        print("SMOKE_OK", metrics, "optimizer_states", before, flush=True)
    finally:
        wrapped.close()


if __name__ == "__main__":
    main()
