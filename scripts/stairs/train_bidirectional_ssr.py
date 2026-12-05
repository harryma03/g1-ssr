"""Start or resume all courses of the G1 bidirectional SSR task."""

import argparse
from dataclasses import replace
from pathlib import Path


TASK = "Instinct-stairs-Bidirectional-SSR-G1-v0"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True,
                        help="original SSR checkpoint or bidirectional training checkpoint")
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--max-iterations", type=int, default=10000,
                        help="target total iterations, including those already completed on resume")
    parser.add_argument("--num-steps-per-env", type=int)
    parser.add_argument("--episode-length-s", type=float)
    parser.add_argument("--gru-hidden-dim", type=int)
    parser.add_argument("--rear-latent-dim", type=int)
    parser.add_argument("--rear-map-shape", type=int, nargs=2, metavar=("X", "Y"))
    parser.add_argument("--rear-map-coef", type=float)
    parser.add_argument("--auxiliary-env-batch", type=int)
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    if args.num_envs < 2 or args.max_iterations < 1:
        parser.error("use at least 2 environments and 1 training iteration")
    if args.num_steps_per_env is not None and args.num_steps_per_env < 1:
        parser.error("--num-steps-per-env must be positive")
    if args.episode_length_s is not None and args.episode_length_s <= 0:
        parser.error("--episode-length-s must be positive")
    args.checkpoint = args.checkpoint.expanduser().resolve()
    if not args.checkpoint.is_file():
        parser.error(f"checkpoint does not exist: {args.checkpoint}")
    return args


def training_config(args, config_type, resume=None):
    cfg = config_type.from_task(TASK)
    agent = cfg.agent
    if resume is not None:
        agent.ssr = type(agent.ssr)(**resume["ssr_config"])
        agent.bidirectional_curriculum = type(agent.bidirectional_curriculum)(
            **resume["curriculum_config"]
        )
        agent.num_steps_per_env = resume["rollout_steps"]
        cfg.env.episode_length_s = resume.get("episode_length_s", cfg.env.episode_length_s)
    agent.ssr_checkpoint = str(args.checkpoint)
    agent.max_iterations = args.max_iterations
    if args.num_steps_per_env is not None:
        agent.num_steps_per_env = args.num_steps_per_env
    if args.episode_length_s is not None:
        cfg.env.episode_length_s = args.episode_length_s
    updates = {}
    for key in ("gru_hidden_dim", "rear_latent_dim", "rear_map_shape",
                "rear_map_coef", "auxiliary_env_batch"):
        value = getattr(args, key)
        if value is not None:
            updates[key] = value
    agent.ssr = replace(agent.ssr, **updates)
    return replace(cfg, num_envs=args.num_envs, device=args.device)


def main(argv=None):
    args = parse_args(argv)
    import torch
    from instinct_mj.scripts.instinct_rl.train import TrainConfig, launch_training

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
    resume = checkpoint if checkpoint.get("format") == "g1-stairs-ssr-bidirectional-v1" else None
    cfg = training_config(args, TrainConfig, resume)
    del checkpoint, resume
    launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
