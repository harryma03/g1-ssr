"""Start or resume all courses of the G1 bidirectional SSR task."""

import argparse
from dataclasses import replace
from pathlib import Path


TASK = "Instinct-stairs-Bidirectional-SSR-G1-v0"
DEFAULT_NUM_ENVS = 4096


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        help="original SSR checkpoint (pretrained) or bidirectional checkpoint (resume)")
    parser.add_argument("--mode", choices=("scratch", "pretrained", "resume"),
                        help="defaults to scratch or is inferred from the checkpoint format")
    parser.add_argument("--num-envs", type=int, help="defaults to 4096 or the saved count on resume")
    parser.add_argument("--max-iterations", type=int, default=30000,
                        help="target total iterations, including those already completed on resume")
    parser.add_argument("--num-steps-per-env", type=int)
    parser.add_argument("--ppo-rollout-steps", type=int)
    parser.add_argument("--memory-sequence-length", type=int)
    parser.add_argument("--memory-sequences-per-update", type=int)
    parser.add_argument("--memory-micro-batch", type=int)
    parser.add_argument("--memory-burn-in-steps", type=int)
    parser.add_argument("--memory-update-interval", type=int, help="auxiliary update interval in PPO rollouts")
    parser.add_argument("--legacy-training", action="store_true",
                        help="use the previous base/rear-map architecture for a scratch baseline")
    parser.add_argument("--episode-length-s", type=float)
    parser.add_argument("--gru-hidden-dim", type=int)
    parser.add_argument("--rear-latent-dim", type=int)
    parser.add_argument("--rear-map-shape", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--rear-map-coef", type=float)
    parser.add_argument("--auxiliary-env-batch", type=int)
    parser.add_argument("--device")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--log-interval", type=int, default=1,
                        help="print reward and throughput metrics every N PPO updates")
    parser.add_argument("--solver-iterations", type=int)
    parser.add_argument("--ls-iterations", type=int)
    parser.add_argument("--nconmax", type=int)
    parser.add_argument("--njmax", type=int)
    parser.add_argument("--solver-diagnostics", action="store_true",
                        help="measure physics limits, startup contacts, time and memory")
    args = parser.parse_args(argv)
    if (args.num_envs is not None and args.num_envs < 2) or args.max_iterations < 1:
        parser.error("use at least 2 environments and 1 training iteration")
    if args.num_steps_per_env is not None and args.num_steps_per_env < 1:
        parser.error("--num-steps-per-env must be positive")
    if args.log_interval < 1:
        parser.error("--log-interval must be positive")
    if args.episode_length_s is not None and args.episode_length_s <= 0:
        parser.error("--episode-length-s must be positive")
    for name in ("solver_iterations", "ls_iterations", "nconmax", "njmax"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if args.checkpoint is None:
        if args.mode in ("pretrained", "resume"):
            parser.error(f"--mode {args.mode} requires --checkpoint")
        args.mode = "scratch"
    else:
        if args.mode == "scratch":
            parser.error("--mode scratch does not accept --checkpoint")
        args.checkpoint = args.checkpoint.expanduser().resolve()
        if not args.checkpoint.is_file():
            parser.error(f"checkpoint does not exist: {args.checkpoint}")
    return args


def training_config(args, config_type, resume=None):
    cfg = config_type.from_task(TASK)
    agent = cfg.agent
    unified = (resume["ssr_config"].get("unified_terrain", False) if resume is not None
               else args.mode == "scratch" and not args.legacy_training)
    if unified:
        from instinct_mj.rl.stairs_ssr.config import TERRAIN_SHAPE
        from instinct_mj.tasks.stairs.config.g1.bidirectional_ssr_cfg import configure_unified_training

        configure_unified_training(cfg.env)
        agent.ppo_rollout_steps = 32
        agent.memory_micro_batch = 8
        agent.ssr = replace(agent.ssr, unified_terrain=True, rear_map_shape=TERRAIN_SHAPE,
                            amp_num_groups=3, tbptt_steps=128)
    if resume is not None:
        agent.ssr = type(agent.ssr)(**resume["ssr_config"])
        agent.bidirectional_curriculum = type(agent.bidirectional_curriculum)(
            **resume["curriculum_config"]
        )
        agent.num_steps_per_env = resume["rollout_steps"]
        cfg.env.episode_length_s = resume.get("episode_length_s", cfg.env.episode_length_s)
    agent.ssr_checkpoint = str(args.checkpoint) if args.checkpoint else None
    agent.ssr_mode = args.mode
    memory_options = (
        "ppo_rollout_steps", "memory_sequence_length", "memory_sequences_per_update",
        "memory_micro_batch", "memory_burn_in_steps", "memory_update_interval",
    )
    for key in memory_options:
        value = getattr(args, key, None)
        if value is None and resume is not None:
            value = resume.get("memory_config", {}).get(key)
        if value is not None:
            setattr(agent, key, value)
    agent.solver_diagnostics = args.solver_diagnostics
    if args.solver_iterations is not None:
        cfg.env.sim.mujoco.iterations = args.solver_iterations
    if args.ls_iterations is not None:
        cfg.env.sim.mujoco.ls_iterations = args.ls_iterations
    if args.nconmax is not None:
        cfg.env.sim.nconmax = args.nconmax
    if args.njmax is not None:
        cfg.env.sim.njmax = args.njmax
    agent.max_iterations = args.max_iterations
    agent.log_interval = getattr(args, "log_interval", 1)
    if getattr(args, "seed", None) is not None:
        agent.seed = args.seed
    if args.num_steps_per_env is not None:
        agent.num_steps_per_env = args.num_steps_per_env
    if args.episode_length_s is not None:
        cfg.env.episode_length_s = args.episode_length_s
    if getattr(agent, "ppo_rollout_steps", None) is not None:
        if args.num_steps_per_env is not None and args.num_steps_per_env != agent.ppo_rollout_steps:
            raise ValueError("--num-steps-per-env and --ppo-rollout-steps must match when both are supplied")
        agent.num_steps_per_env = agent.ppo_rollout_steps
    updates = {}
    for key in ("gru_hidden_dim", "rear_latent_dim", "rear_map_shape",
                "rear_map_coef", "auxiliary_env_batch"):
        value = getattr(args, key)
        if value is not None:
            updates[key] = value
    if unified:
        if args.rear_map_shape is not None and tuple(args.rear_map_shape) != TERRAIN_SHAPE:
            raise ValueError("Unified training requires a 22 x 11 terrain map")
        updates["tbptt_steps"] = agent.memory_sequence_length
    agent.ssr = replace(agent.ssr, **updates)
    num_envs = args.num_envs or (resume or {}).get("num_envs", DEFAULT_NUM_ENVS)
    return replace(cfg, num_envs=num_envs, device=args.device)


def main(argv=None):
    args = parse_args(argv)
    from instinct_mj.rl.stairs_ssr.bidirectional import BidirectionalSSRRunner
    from instinct_mj.scripts.instinct_rl.train import TrainConfig, launch_training

    resume = None
    if args.checkpoint is not None:
        import torch

        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        mode = BidirectionalSSRRunner.checkpoint_mode(checkpoint.get("format"))
        if args.mode is not None and args.mode != mode:
            raise SystemExit(f"--mode {args.mode} conflicts with checkpoint mode {mode}")
        args.mode = mode
        if mode == "resume":
            resume = {key: checkpoint[key] for key in ("ssr_config", "curriculum_config", "rollout_steps")}
            resume["memory_config"] = checkpoint.get("memory_config", {})
            resume["num_envs"] = checkpoint.get("num_envs", len(checkpoint["role_rank"]))
            if "episode_length_s" in checkpoint:
                resume["episode_length_s"] = checkpoint["episode_length_s"]
        del checkpoint
    cfg = training_config(args, TrainConfig, resume)
    launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
