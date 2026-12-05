"""Left/right mirror-consistency audit for the SSR heightmap heads (Hb / Hf).

Two independent checks, because they answer different questions:

**(A) decoder equivariance (code correctness).**
The equivariant decoders must satisfy ``foot_decoder(M_latent z) == mirror_map(foot_decoder z)``
exactly, where ``mirror_map`` swaps the two feet **and** flips the foot's lateral (y) axis -- the same
convention as ``symmetry.Mirror.critic`` (``reshape(..., 2, 10, 5).flip((-3, -1))``). The projection in
``EquivariantLinear`` should make this hold to floating-point precision; a failure means the output
permutation (``arange(100).reshape(2,10,5).flip((0,2))``) or the projector is wrong.

**(B) scene symmetry of the trained model (physical symmetry).**
Mirror the *scene* (proprio fully mirrored, depth image flipped horizontally) and push it through the
perception stack. A perfect visual model would produce the mirrored map. Nothing in training enforces
this -- the PPO mirror augmentation acts on the *actor input latent*, not on the images -- so a nonzero
error here is exactly the model's left/right asymmetry, and it shows up as the +-2.5 cm per-foot bias
measured at the spawn point.

The privileged ground truth is mirrored too, as a baseline: it is asymmetric only because the two feet
never sit in perfectly symmetric poses.

Usage::

    python scripts/stairs/check_mirror_consistency.py \
        --checkpoint-file <run>/model_1000.pt [--steps 40] [--terrain-type stairs_down]
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path

import numpy as np
import torch

import instinct_mj.tasks  # noqa: F401  (registers the tasks)
from instinct_mj.rl.stairs_ssr.runner import StairsSSRRunner
from instinct_mj.tasks.registry import (
    load_env_cfg,
    load_env_cls,
    load_instinct_rl_cfg,
    load_vecenv_cls,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_stairs import _pin_cell  # noqa: E402

DEFAULT_TASK = "Instinct-stairs-Teleop-PPO-G1-V0"


def mirror_map(x: torch.Tensor, dim_feet: int = -3, dim_y: int = -1) -> torch.Tensor:
    """Swap the feet axis and flip the lateral axis (``Mirror.critic``'s convention)."""
    return x.flip((dim_feet, dim_y))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint-file", required=True)
    ap.add_argument("--task", default=DEFAULT_TASK)
    ap.add_argument("--terrain-type", default="stairs_down")
    ap.add_argument("--terrain-level", type=int, default=0)
    ap.add_argument("--spawn-distance", type=float, default=0.35)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)

    cfg = load_env_cfg(args.task)
    cfg.scene.num_envs = 1
    raw = load_env_cls(args.task)(cfg=cfg, device=args.device, render_mode=None)
    env = load_vecenv_cls(args.task)(raw)
    agent = load_instinct_rl_cfg(args.task)
    runner = StairsSSRRunner(
        env,
        {"ssr": dataclasses.asdict(agent.ssr), "policy": agent.policy, "algorithm": agent.algorithm},
        log_dir="/tmp/mirror_audit",
        device=args.device,
    )
    runner.load(args.checkpoint_file, load_optimizer=False)
    policy = runner.get_inference_policy(device=args.device)

    _pin_cell(raw, args.terrain_type, args.terrain_level, args.spawn_distance)
    obs, _ = env.get_observations()
    term = env.unwrapped.command_manager.get_term("base_velocity")

    m = runner.alg.mirror
    perc = runner.alg.perception
    hf_order = torch.argsort(torch.arange(100).reshape(2, 10, 5).flip((0, 2)).flatten())
    hidden = torch.zeros(1, 256, device=args.device)
    hidden_m = torch.zeros(1, 256, device=args.device)

    acc = {"A": [], "B": [], "gt": [], "bias_l": [], "bias_r": []}
    for _ in range(args.steps):
        with torch.no_grad():
            for i in range(3):
                term.command[:, i] = 0.0  # stand still at the spawn point
            reset = (env.unwrapped.episode_length_buf == 0)[:, None]
            hidden = hidden * (~reset)
            hidden_m = hidden_m * (~reset)
            history, depth = runner.alg.inputs(obs)

            latent, _v, hidden, _lv = perc(history, depth, hidden)
            zf = latent.split(16, -1)[0]
            pred = perc.foot_decoder(zf)[:, hf_order].reshape(1, 2, 10, 5)

            # (A) decoder equivariance: mirror the latent, decode, compare with mirror(map)
            zf_m = m.latent(zf)
            pred_dec = perc.foot_decoder(zf_m)[:, hf_order].reshape(1, 2, 10, 5)
            acc["A"].append((pred_dec - mirror_map(pred)).abs().cpu())

            # (B) scene symmetry: mirror proprio per frame + flip the depth image horizontally
            hist_m = m.proprio(history.reshape(1, 8, 96)).reshape(1, 8, 96)
            depth_m = torch.flip(depth, dims=[-1])
            latent_b, _vb, hidden_m, _lvb = perc(hist_m, depth_m, hidden_m)
            zb = latent_b.split(16, -1)[0]
            pred_b = perc.foot_decoder(zb)[:, hf_order].reshape(1, 2, 10, 5)
            acc["B"].append((pred_b - mirror_map(pred)).abs().cpu())

            # ground-truth baseline asymmetry
            st = env.unwrapped.ssr_state()
            gt = st["hf"].reshape(1, 2, 10, 5).float().cpu()
            acc["gt"].append((mirror_map(gt) - gt).abs().cpu())
            acc["bias_l"].append(float(pred[0, 0].mean() - gt[0, 0].mean()))
            acc["bias_r"].append(float(pred[0, 1].mean() - gt[0, 1].mean()))

        obs, _r, _d, _i = env.step(policy(obs))

    def summarize(key, label, unit=100.0):
        a = torch.cat(acc[key]).flatten()
        print(
            f"{label:38s} RMS {a.pow(2).mean().sqrt().item() * unit:6.2f} cm   "
            f"max {a.max().item() * unit:6.2f} cm   mean {a.mean().item() * unit:6.2f} cm"
        )

    print(f"\n== Hf mirror-consistency audit: {Path(args.checkpoint_file).parent.name} ==")
    print(f"site: {args.terrain_type} level {args.terrain_level}, spawn {args.spawn_distance} m, "
          f"standing, {args.steps} steps\n")
    # sanity: the quantities being compared must be non-trivial
    _p = torch.cat(acc["A"]).flatten()
    _gt = torch.cat(acc["gt"]).flatten()
    print(f"sanity: |mirror(map) - map| = {_gt.mean().item()*100 if _gt.numel() else float('nan'):.2f} cm "
          f"(GT asymmetry)  | (A) raw max = {_p.max().item():.3e}")
    summarize("A", "(A) decoder equivariance")
    summarize("B", "(B) scene symmetry (vision path)")
    summarize("gt", "GT left/right asymmetry (baseline)")
    print(
        f"\nper-foot mean label bias: left {np.mean(acc['bias_l']) * 100:+.2f} cm   "
        f"right {np.mean(acc['bias_r']) * 100:+.2f} cm   (support tolerance is 2.5 cm)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
