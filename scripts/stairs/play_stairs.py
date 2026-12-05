"""Play the stairs task with the robot starting on the flat ground in front of the first step.

Same experience as::

    .venv/bin/instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 \
        --checkpoint-file <run>/model_37500.pt --num-envs 1 --export-onnx True --use-onnx True \
        --gamepad True --viewer native --gamepad-max-lin-x 0.8 --no-obs-noise True \
        --terrain-seed 0 --terrain-type pyramid_stairs_inv --terrain-level 1 --foothold-viz True

but for the **stairs** task, and with one extra thing the stock play script cannot do: placing the
spawn point on the flat platform *in front of* the staircase instead of on the middle of the cell.

Why the spawn point matters
---------------------------
The terrain generator puts the spawn origin on the **centre platform** of each cell (2.5 m across for
the stairs terrains). The first riser is therefore ~1.25 m ahead of the robot, and a play episode
begins with 1.25 m of flat walking before anything stair-like happens. This script shifts the origin
of the pinned cell outward along +x by ``platform_half − --spawn-distance`` so the robot starts
``--spawn-distance`` metres (default 0.35 m) before the first riser, already on the flat tread, facing
the stairs (+x). The shift is applied to ``terrain_origins`` for the pinned cell, so it also survives
resets (the pinned-cell freeze re-applies the same origin).

Task ids
--------
``Instinct-stairs-Teleop-SuperMimic-G1-Play-v0`` is the default. The training task id works too
(its play cfg is the same teleop one).

Examples
--------
::

    # teleop with a trained checkpoint, starting 35 cm before the first step of the AMP stair (level 0)
    python scripts/stairs/play_stairs.py \
        --checkpoint-file logs/instinct_rl/g1_stairs_supermimic/<run>/model_50000.pt \
        --gamepad --viewer native --gamepad-max-lin-x 0.8

    # ONNX export first, then run with ONNX (matches the parkour workflow)
    python scripts/stairs/play_stairs.py --checkpoint-file <ckpt> --export-onnx --max-steps 0
    python scripts/stairs/play_stairs.py --checkpoint-file <ckpt> --use-onnx --gamepad --viewer native

    # watch the steepest stair, no gamepad (policy follows the velocity command term)
    python scripts/stairs/play_stairs.py --checkpoint-file <ckpt> --terrain-type stairs_down \
        --terrain-level 9 --viewer native

    # start from the cell centre instead (old behaviour) / further back
    python scripts/stairs/play_stairs.py --checkpoint-file <ckpt> --spawn-mode center
    python scripts/stairs/play_stairs.py --checkpoint-file <ckpt> --spawn-distance 0.8

Notes
-----
* Boolean flags accept an optional value (``--gamepad True`` works as well as ``--gamepad``), so the
  parkour command line above can be copied almost verbatim; the terrain names differ:
  ``stairs_up`` / ``stairs_down`` / ``flat`` (``up`` / ``down`` are accepted substrings).
* ``--foothold-viz`` needs the run to have been trained with ``--agent.foothold-enabled True`` (the
  predictor lives in ``supermimic_state_<it>.pt`` next to the checkpoint).
* Everything else (gamepad mapping, ONNX, viewer, foothold visualisation) is the stock play loop; this
  script only builds the same ``PlayConfig`` and shifts the spawn.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

DEFAULT_TASK = "Instinct-stairs-Teleop-SuperMimic-G1-Play-v0"


# ---------------------------------------------------------------------------------------------------
# spawn placement
# ---------------------------------------------------------------------------------------------------
def _flag(text: str | None) -> bool:
    """``--flag`` / ``--flag True`` / ``--flag False`` -> bool."""
    if text is None:
        return True
    return str(text).strip().lower() in ("1", "true", "yes", "on")


def apply_foot_spawn(env, cfg, distance_m: float) -> None:
    """Shift the pinned cell's spawn origin so the robot starts ``distance_m`` before the first riser.

    The generator's origin is the centre of the cell's flat platform, and the staircase starts at
    ``platform_half`` (``platform_width / 2``) along +x. Shifting ``terrain.terrain_origins[level,
    column]`` (not only ``scene.env_origins``) is what makes the shift survive resets: the pinned-cell
    freeze recomputes ``scene.env_origins`` from ``terrain_origins`` on every reset.

    Args:
      env: The freshly built environment (before the vec-env wrapper).
      cfg: The play config (only ``terrain_type``/``terrain_level``/``terrain_pin_all`` are read).
      distance_m: Distance in front of the first riser to spawn at (m). ``0`` keeps the centre.
    """
    import torch

    terrain = getattr(env.scene, "terrain", None)
    origins = getattr(terrain, "terrain_origins", None) if terrain is not None else None
    if origins is None:
        print("[spawn] terrain has no generated map: spawn offset skipped", file=sys.stderr)
        return
    if cfg.terrain_type is None:
        print(
            "[spawn] no --terrain-type given: the cell is random, so the staircase position is unknown; "
            "spawn offset skipped",
            file=sys.stderr,
        )
        return

    generator_cfg = terrain.cfg.terrain_generator
    names = list(generator_cfg.sub_terrains)
    ids = (
        torch.arange(env.num_envs, device=env.device)
        if getattr(cfg, "terrain_pin_all", False)
        else torch.zeros(1, dtype=torch.long, device=env.device)
    )
    levels = terrain.terrain_levels[ids].tolist()
    columns = terrain.terrain_types[ids].tolist()

    cells = sorted(set(zip(levels, columns)))
    for level, column in cells:
        sub_cfg = generator_cfg.sub_terrains[names[int(column)]]
        platform_width = float(getattr(sub_cfg, "platform_width", 0.0))
        if platform_width <= 0.0:
            print(f"[spawn] column {names[int(column)]} has no platform; offset skipped", file=sys.stderr)
            continue
        platform_half = platform_width / 2.0
        shift = platform_half - max(0.0, float(distance_m))
        if shift <= 0.0:
            print(
                f"[spawn] --spawn-distance {distance_m:.2f} m >= platform half {platform_half:.2f} m: "
                "the robot would start on the steps; offset skipped",
                file=sys.stderr,
            )
            continue
        delta = torch.tensor([shift, 0.0, 0.0], device=origins.device, dtype=origins.dtype)
        origins[level, column] = origins[level, column] + delta
        print(
            f"[spawn] cell (row {level}, column {column} = {names[int(column)]}): platform half "
            f"{platform_half:.2f} m, spawn shifted +{shift:.2f} m in x -> "
            f"{distance_m:.2f} m before the first riser"
        )

    # Recompute every env's origin from the (now shifted) map so no env keeps a stale copy.
    if cells:
        env.scene.env_origins[:] = origins[terrain.terrain_levels, terrain.terrain_types]


# ---------------------------------------------------------------------------------------------------
# CLI -> PlayConfig
# ---------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = ap.add_argument_group("checkpoint")
    g.add_argument("--checkpoint-file", default=None, help="path to model_<it>.pt")
    g.add_argument("--load-run", default=None, help="run directory (uses its latest checkpoint)")
    g.add_argument("--agent", default="trained", choices=["trained", "zero", "random"])
    g.add_argument("--export-onnx", nargs="?", const="True", default=None, help="export the policy to ONNX and exit")
    g.add_argument("--use-onnx", nargs="?", const="True", default=None, help="play the exported ONNX policy")
    g.add_argument("--onnx-model-dir", default=None)
    g.add_argument("--onnx-output-dir", default=None)

    g = ap.add_argument_group("env / viewer")
    g.add_argument("--task", default=DEFAULT_TASK)
    g.add_argument("--num-envs", type=int, default=1)
    g.add_argument("--device", default=None)
    g.add_argument("--viewer", default="native", choices=["auto", "native", "viser", "none"])
    g.add_argument(
        "--no-obs-noise", nargs="?", const="True", default="True", help="disable observation noise (default on)"
    )
    g.add_argument("--no-terminations", nargs="?", const="True", default=None)
    g.add_argument("--fast-terrain", nargs="?", const="True", default=None, help="skip the terrain edge cylinders")
    g.add_argument("--max-steps", type=int, default=None)
    g.add_argument("--video", nargs="?", const="True", default=None)
    g.add_argument("--video-dir", default=None)

    g = ap.add_argument_group("terrain / spawn")
    g.add_argument("--terrain-type", default="stairs_up", help="stairs_up | stairs_down | flat (substring ok)")
    g.add_argument("--terrain-level", type=int, default=0, help="difficulty row 0..rows-1 (0 = the AMP stair)")
    g.add_argument("--terrain-seed", type=int, default=0, help="fixed seed for a reproducible map")
    g.add_argument("--terrain-rows", type=int, default=None, help="override the number of difficulty rows")
    g.add_argument("--terrain-pin-all", nargs="?", const="True", default=None)
    g.add_argument(
        "--spawn-mode",
        default="front",
        choices=["front", "center"],
        help="front = on the flat ground before the first step",
    )
    g.add_argument("--spawn-distance", type=float, default=0.35, help="metres before the first riser (default 0.35)")

    g = ap.add_argument_group("teleop / foothold")
    g.add_argument("--gamepad", nargs="?", const="True", default=None)
    g.add_argument("--gamepad-device", default="/dev/input/js0")
    g.add_argument("--gamepad-max-lin-x", type=float, default=0.8)
    g.add_argument("--gamepad-max-lin-y", type=float, default=0.0)
    g.add_argument("--gamepad-max-yaw", type=float, default=1.0)
    g.add_argument("--foothold-viz", nargs="?", const="True", default=None)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from instinct_mj.scripts.instinct_rl import play as play_mod
    from instinct_mj.scripts.instinct_rl.play import PlayConfig

    cfg = PlayConfig(
        agent=args.agent,
        checkpoint_file=args.checkpoint_file,
        load_run=args.load_run,
        num_envs=args.num_envs,
        device=args.device,
        viewer=args.viewer,
        max_steps=args.max_steps,
        video=_flag(args.video) if args.video is not None else False,
        video_dir=args.video_dir,
        export_onnx=_flag(args.export_onnx) if args.export_onnx is not None else False,
        use_onnx=_flag(args.use_onnx) if args.use_onnx is not None else False,
        onnx_model_dir=args.onnx_model_dir,
        onnx_output_dir=args.onnx_output_dir,
        no_obs_noise=_flag(args.no_obs_noise),
        no_terminations=_flag(args.no_terminations) if args.no_terminations is not None else False,
        gamepad=_flag(args.gamepad) if args.gamepad is not None else False,
        gamepad_device=args.gamepad_device,
        gamepad_max_lin_x=args.gamepad_max_lin_x,
        gamepad_max_lin_y=args.gamepad_max_lin_y,
        gamepad_max_yaw=args.gamepad_max_yaw,
        fast_terrain=_flag(args.fast_terrain) if args.fast_terrain is not None else False,
        terrain_seed=args.terrain_seed,
        terrain_rows=args.terrain_rows,
        terrain_type=args.terrain_type,
        terrain_level=args.terrain_level,
        terrain_pin_all=_flag(args.terrain_pin_all) if args.terrain_pin_all is not None else False,
        foothold_viz=_flag(args.foothold_viz) if args.foothold_viz is not None else False,
    )

    # Hook the spawn placement right after the stock pinning of the (terrain type, level) cell.
    original_pin = play_mod._pin_spawn_terrain
    distance = 0.0 if args.spawn_mode == "center" else float(args.spawn_distance)

    def pin_then_place(env, play_cfg):
        original_pin(env, play_cfg)
        if distance > 0.0:
            apply_foot_spawn(env, play_cfg, distance)
        else:
            print("[spawn] --spawn-mode center: the robot starts on the cell's centre platform")

    play_mod._pin_spawn_terrain = pin_then_place
    try:
        play_mod.run_play(args.task, cfg)
    finally:
        play_mod._pin_spawn_terrain = original_pin
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
