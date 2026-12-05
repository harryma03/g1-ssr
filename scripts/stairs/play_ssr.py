"""Play a G1 **SSR** stairs checkpoint (``G1SSRActorCritic`` + ``StairsSSRRunner``) with the gamepad.

Which checkpoints this script is for
------------------------------------
The ``logs/instinct_rl/g1_stairs_ssr/<run>/model_<it>.pt`` files of the SSR adaptation
(``--agent.run-name ssr_g1_v*``), i.e. the task ``Instinct-stairs-Teleop-PPO-G1-V0`` whose env is
``instinct_mj.rl.stairs_ssr.env:StairsSSREnv`` and whose runner is
``instinct_mj.rl.stairs_ssr.runner:StairsSSRRunner``. The checkpoint carries
``format == "g1-stairs-ssr-v1"`` (startup fails with an explicit message if you point it at a
SuperMimic / TR-Net PPO checkpoint -- those networks and observations are incompatible).

What this script adds over ``instinct-play``
--------------------------------------------
1. **Spawn placement**: the terrain generator puts the spawn origin on the centre of the cell's
   flat platform, so a stock play episode starts ~1.25 m before the first riser. Like
   ``play_stairs.py``, this script shifts the pinned cell origin so the robot starts
   ``--spawn-distance`` metres (default 0.35 m) before the first step, on the flat tread.
2. **Trained teleop range**: the teleop command term floors the forward command at 0.45 m/s, while
   the stairs columns were trained on 0.20-0.55 m/s. The stick is mapped linearly into
   ``[0, --gamepad-max-lin-x]`` with a ``--teleop-min-lin-x`` floor (default 0.20) instead.
3. **Foothold visualization** (``--foothold-viz``, on by default): see below.
4. **Weights-only load**: ``log_dir=None`` makes the SSR runner skip optimizers / curriculum
   restore, so a 194 MB checkpoint is not unpacked into optimizer state.

Why ``--use-onnx`` / the SuperMimic ``--foothold-viz`` are not offered
---------------------------------------------------------------------
The generic play pipeline routes ONNX playback through the *SuperMimic parkour* contract (a
``depth_image`` term + ``encoder_configs.depth_encoder``). The SSR task has neither: its policy
observation is ``proprio_history`` (8x96) + one 36x36 sparse-depth frame (2064 dims) and its network
is recurrent (256-d hidden). The SSR runner exports its own contract instead::

    python scripts/stairs/play_ssr.py --checkpoint-file <ckpt> --export-onnx --export-only
    # -> <run>/exported/ssr_policy.onnx  +  ssr_contract.json
    #    inputs: proprio_history (B,8,96), depth (B,1,36,36), hidden_in (B,256)
    #    outputs: action, hidden_out, height_base, height_feet, velocity

The recurrent hidden state is kept inside the returned policy and zeroed whenever an environment
resets (``episode_length_buf == 0``), so the stock viewer loop needs no special handling.

Foothold visualization
----------------------
SSR has no ``ssr_state_*.pt`` sidecar. Its imagined foothold is the ``FootholdModel`` that the
training loop feeds into the ``foothold`` reward channel: 399-d privileged state + 29-d action ->
per-foot landing point ``mu`` (query-time root-yaw frame) and an isotropic ``sigma``. This script
evaluates the same head once per control step on the live state (pre-step, exactly like
``StairsSSRRunner.rollout_step``) and draws, for both feet, the predicted landing point (orange =
left, cyan = right), its 2-sigma disc on the terrain, and an arrow from the current ankle. The first
prediction is also printed.

Examples
--------
::

    # hand-played on the down-stairs flight (level 0) with the gamepad
    python scripts/stairs/play_ssr.py \
        --checkpoint-file logs/instinct_rl/g1_stairs_ssr/2026-11-15_17-28-35_ssr_g1_v10/model_6000.pt \
        --terrain-type stairs_down --terrain-level 0 \
        --gamepad --viewer native --gamepad-max-lin-x 0.55

    # no gamepad: the policy follows the velocity command term
    python scripts/stairs/play_ssr.py --checkpoint-file <ckpt> --viewer native

    # export the deployment ONNX contract and exit
    python scripts/stairs/play_ssr.py --checkpoint-file <ckpt> --export-onnx --export-only

    # start from the cell centre instead of the platform edge
    python scripts/stairs/play_ssr.py --checkpoint-file <ckpt> --spawn-mode center

Notes
-----
* The SSR play env keeps the training walls, the sparse-640 depth camera, the ``lateral_drift`` /
  ``climb_progress`` rewards and all terminations (``pelvis_low`` catches kneel/sit collapses).
* ``instinct-play <same task>`` also runs (it is generic) but starts on the cell centre and has no
  foothold drawing; it must not be given ``--use-onnx`` / ``--foothold-viz`` for this task.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _path in (os.path.join(REPO_ROOT, "src"), os.path.dirname(os.path.abspath(__file__))):
    if _path not in sys.path:
        sys.path.insert(0, _path)

DEFAULT_TASK = "Instinct-stairs-Teleop-PPO-G1-Play-v0"
CHECKPOINT_FORMAT = "g1-stairs-ssr-v1"


def _flag(text: str | None) -> bool:
    """``--flag`` / ``--flag True`` / ``--flag False`` -> bool."""
    if text is None:
        return True
    return str(text).strip().lower() in ("1", "true", "yes", "on")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    g = ap.add_argument_group("checkpoint")
    g.add_argument("--checkpoint-file", required=True, help="path to the SSR model_<it>.pt")
    g.add_argument("--task", default=DEFAULT_TASK, help="SSR play task id (default: %(default)s)")
    g.add_argument("--export-onnx", nargs="?", const=True, default=None, help="export the ONNX deployment contract")
    g.add_argument("--export-only", nargs="?", const=True, default=None, help="export and exit")
    g.add_argument("--export-dir", default=None, help="ONNX output directory (default: <run>/exported)")

    g = ap.add_argument_group("env / viewer")
    g.add_argument("--num-envs", type=int, default=1)
    g.add_argument("--device", default=None)
    g.add_argument("--viewer", default="native", choices=["auto", "native", "viser", "none"])
    g.add_argument("--no-obs-noise", nargs="?", const=True, default=True, help="disable observation noise (default on)")
    g.add_argument("--no-terminations", nargs="?", const=True, default=None)
    g.add_argument("--fast-terrain", nargs="?", const=True, default=None, help="skip the terrain edge cylinders")
    g.add_argument("--max-steps", type=int, default=None)
    g.add_argument("--video", nargs="?", const=True, default=None)
    g.add_argument("--video-dir", default=None)
    g.add_argument("--video-length", type=int, default=400)

    g = ap.add_argument_group("terrain / spawn")
    g.add_argument("--terrain-type", default="stairs_up", help="stairs_up | stairs_down | flat (substring ok)")
    g.add_argument("--terrain-level", type=int, default=0, help="difficulty row 0..rows-1")
    g.add_argument("--terrain-seed", type=int, default=0, help="fixed seed for a reproducible map")
    g.add_argument("--terrain-rows", type=int, default=None, help="override the number of difficulty rows")
    g.add_argument("--terrain-pin-all", nargs="?", const=True, default=None)
    g.add_argument("--spawn-mode", default="front", choices=["front", "center"],
                   help="front = on the flat ground before the first step")
    g.add_argument("--spawn-distance", type=float, default=0.35, help="metres before the first riser")

    g = ap.add_argument_group("teleop")
    g.add_argument("--gamepad", nargs="?", const=True, default=None)
    g.add_argument("--gamepad-device", default="/dev/input/js0")
    g.add_argument("--gamepad-max-lin-x", type=float, default=0.55,
                   help="max forward command (m/s); the stairs task trained on 0.20-0.55 m/s")
    g.add_argument("--gamepad-max-lin-y", type=float, default=0.0)
    g.add_argument("--gamepad-max-yaw", type=float, default=1.0)
    g.add_argument("--teleop-min-lin-x", type=float, default=0.20,
                   help="command floor once the stick leaves the deadband (default 0.20; the teleop "
                        "cfg's own 0.45 exceeds the stairs training range 0.20-0.55)")
    g.add_argument("--print-command", nargs="?", const=True, default=True,
                   help="print the published velocity command while the gamepad is active")

    g = ap.add_argument_group("visualization")
    g.add_argument("--foothold-viz", nargs="?", const=True, default=None,
                   help="draw the imagined landing point of both feet (default: on unless --viewer none)")
    g.add_argument("--map-cloud", nargs="?", const=True, default=None,
                   help="draw the predicted heightmaps as 3D point clouds in the viewer: Hb (18x10=180 "
                        "points, root frame) and Hf (2x10x5=100 points, foot frames), next to the "
                        "privileged ground-truth clouds (default: on unless --viewer none)")
    g.add_argument("--map-cloud-stride", type=int, default=1,
                   help="draw every Nth cell of each cloud (1 = all 180+100 points; raise it if the "
                        "viewer gets slow)")
    g.add_argument("--map-window", nargs="?", const=True, default=None,
                   help="additionally open the 2D matplotlib image of the same maps (prediction | GT | "
                        "error); off by default")
    g.add_argument("--map-viz-every", type=int, default=2,
                   help="refresh the map window every N control steps (default: %(default)s)")
    g.add_argument("--map-viz-gt", nargs="?", const=True, default=True,
                   help="also show the privileged ground-truth maps and the error (default: on)")
    g.add_argument("--map-viz-save", default=None,
                   help="write the first rendered map frame to this PNG and keep going")
    return ap


def _viewer_backend(viewer: str) -> str:
    if viewer != "auto":
        return viewer
    return "native" if (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")) else "viser"


def _checkpoint_format(path: str) -> str | None:
    """Read only the ``format`` entry (weights_only) so a wrong checkpoint fails before the env build."""
    import torch

    try:
        state = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - foreign payloads fail here, not on the format field
        return None
    return state.get("format") if isinstance(state, dict) else None


def _override_env_cfg(env_cfg, args, backend: str, cfg) -> None:
    """Play-time overrides that must happen before the environment is built."""
    from instinct_mj.scripts.instinct_rl.play import (
        _disable_headless_debug_visualization,
        _disable_obs_corruption,
    )

    if cfg.no_obs_noise:
        _disable_obs_corruption(env_cfg)
    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = int(cfg.num_envs)
    if cfg.no_terminations:
        env_cfg.terminations = {}
        print("[play-ssr] all terminations disabled: the robot will never reset by itself.")
    if cfg.fast_terrain:
        terrain_cfg = getattr(getattr(env_cfg, "scene", None), "terrain", None)
        if terrain_cfg is not None and getattr(terrain_cfg, "virtual_obstacles", None):
            terrain_cfg.virtual_obstacles = {}
    terrain_cfg = getattr(getattr(env_cfg, "scene", None), "terrain", None)
    generator_cfg = getattr(terrain_cfg, "terrain_generator", None)
    if generator_cfg is not None:
        if cfg.terrain_seed is not None:
            generator_cfg.seed = int(cfg.terrain_seed)
        if cfg.terrain_rows is not None:
            generator_cfg.num_rows = int(cfg.terrain_rows)

    # The teleop term floors the forward command at 0.45 m/s; the stairs columns were trained on
    # 0.20-0.55 m/s, so map the stick linearly into the trained range instead.
    commands = getattr(env_cfg, "commands", None)
    cmd_cfg = commands.get("base_velocity") if isinstance(commands, dict) else None
    if cmd_cfg is not None and hasattr(cmd_cfg, "min_lin_x") and hasattr(cmd_cfg, "ranges"):
        bidirectional = getattr(cmd_cfg, "allow_backward", False)
        cmd_cfg.min_lin_x = 0.0 if bidirectional else float(args.teleop_min_lin_x)
        cmd_cfg.ranges.lin_vel_x = (-0.35 if bidirectional else 0.0, float(args.gamepad_max_lin_x))
        cmd_cfg.ranges.ang_vel_z = (-float(args.gamepad_max_yaw), float(args.gamepad_max_yaw))
        print(
            f"[play-ssr] teleop command: vx {cmd_cfg.ranges.lin_vel_x} m/s (floor {cmd_cfg.min_lin_x}), "
            f"yaw {cmd_cfg.ranges.ang_vel_z} rad/s"
        )

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if backend != "native" or not has_display:
        _disable_headless_debug_visualization(env_cfg)


def _build_env(args, cfg, device, backend: str):
    """Env cfg -> built env -> pinned cell + spawn shift -> (optional video) -> vec env."""
    from mjlab.utils.wrappers import VideoRecorder

    from instinct_mj.scripts.instinct_rl.play import _pin_spawn_terrain
    from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_vecenv_cls
    from play_stairs import apply_foot_spawn

    env_cfg = load_env_cfg(args.task, play=True)
    _override_env_cfg(env_cfg, args, backend, cfg)

    env = load_env_cls(args.task)(
        cfg=env_cfg, device=device, render_mode="rgb_array" if cfg.video else None
    )
    # Pin the (terrain type, level) cell and shift the spawn *before* the first reset: the pin's
    # freeze hook is what keeps both across episode resets.
    _pin_spawn_terrain(env, cfg)
    if args.spawn_mode == "front" and args.spawn_distance > 0.0:
        apply_foot_spawn(env, cfg, float(args.spawn_distance))
    else:
        print("[play-ssr] --spawn-mode center: the robot starts on the cell's centre platform.")

    if cfg.video:
        video_dir = cfg.video_dir or os.path.join(os.path.dirname(cfg.checkpoint_file), "videos", "play_ssr")
        env = VideoRecorder(
            env,
            video_folder=video_dir,
            step_trigger=lambda step: step == 0,
            video_length=cfg.video_length,
            disable_logger=True,
            name_prefix="stairs_ssr",
        )
        print(f"[play-ssr] recording to {video_dir}")

    vec_env = load_vecenv_cls(args.task)(env, policy_group="policy", critic_group="critic")
    return env, vec_env


def _build_policy(args, vec_env, device):
    """Rebuild the SSR networks from the task's agent cfg and load the checkpoint (weights only)."""
    from instinct_mj.tasks.registry import load_instinct_rl_cfg, load_runner_cls

    agent_cfg = load_instinct_rl_cfg(args.task)
    runner_cls = load_runner_cls(args.task)
    if runner_cls is None:
        raise SystemExit("[play-ssr] the task has no runner_entry_point; cannot rebuild the SSR networks")
    # ``log_dir=None`` -> ``StairsSSRRunner.load`` restores weights only (no optimizers/curriculum).
    train_cfg = agent_cfg.to_dict()
    if args.bidirectional:
        import torch

        state = torch.load(args.checkpoint_file, map_location="cpu", weights_only=True)
        train_cfg["ssr"] = state["ssr_config"]
        del state
    runner = runner_cls(vec_env, train_cfg, log_dir=None, device=device)
    runner.load(args.checkpoint_file)
    print(
        f"[play-ssr] loaded {args.checkpoint_file} "
        f"(iteration {getattr(runner, 'current_learning_iteration', '?')})"
    )
    return runner, runner.get_inference_policy(device=device)


class SSRFootholdViz:
    """Draw the SSR foothold predictor's imagined landing point per foot.

    Mirrors the training-time query: ``FootholdModel(state, action)`` with the 399-d privileged state
    (the ``critic`` observation) and the action about to be applied. ``mu`` lives in the query-time
    root-yaw frame, so the world point is ``root_xy + R(yaw) @ mu`` -- the same conversion the dense
    guidance reward uses.
    """

    FOOT_NAMES = ("left", "right")
    COLORS = ((1.0, 0.55, 0.1), (0.1, 0.75, 1.0))
    LIFT = 0.004

    def __init__(self, env, runner, device):
        from instinct_mj.rl.stairs_ssr import mdp as ssr_mdp
        from instinct_mj.rl.stairs_ssr.terrain import geometry, rotate_xy

        self.env = env
        self.device = device
        self.mdp = ssr_mdp
        self.geometry = geometry
        self.rotate_xy = rotate_xy
        self.model = runner.alg.foothold
        self.model.eval()
        names = list(env.scene["robot"].body_names)
        self.body_ids = [names.index(n) for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.prediction: dict | None = None
        self._reported = False
        self._broken = False
        print(
            "[play-ssr] foothold visualization on: orange = left, cyan = right, disc = 2 sigma. "
            "The terrain heightmap is built on first use (cached afterwards)...",
            flush=True,
        )

    def update(self, actions) -> None:
        """Predict once per control step; a visualization bug must never stop the play loop."""
        if self._broken:
            return
        try:
            self._update(actions)
        except Exception as exc:  # noqa: BLE001 - the drawing is optional, the rollout is not
            self._broken = True
            self.prediction = None
            print(
                f"[play-ssr] foothold visualization disabled after an error: {type(exc).__name__}: {exc}",
                flush=True,
            )

    def _update(self, actions) -> None:
        import numpy as np
        import torch

        env = self.env
        with torch.no_grad():
            state = self.mdp.privileged(env)  # (N, 399) == the critic observation
            act = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
            if act.ndim == 1:
                act = act[None]
            mean, sigma = self.model(state, act)  # (N, 2, 2) local xy, (N, 2)
            data = self.mdp.physical(env)
            world = data["root"][:, None, :2] + self.rotate_xy(mean, data["yaw"][:, None])
            # ``TerrainGeometry.sample`` returns ``(heights, valid)``: outside the cached heightmap
            # (or on a miss) the height is 0 and the mask is False, so fall back to the root height
            # and mark the point as not drawable.
            z, valid = self.geometry(env).sample(world)
            z = torch.where(valid, z, data["root"][:, None, 2])
            feet = env.scene["robot"].data.body_link_pos_w[:, self.body_ids]
            self.prediction = {
                "points": torch.cat((world, z[..., None]), -1).double().cpu().numpy(),
                "sigma": sigma.double().cpu().numpy(),
                "feet": feet[:, :, :3].double().cpu().numpy(),
                "valid": valid.cpu().numpy(),
            }
        if not self._reported:
            p = self.prediction
            print(
                "[play-ssr] first foothold prediction: "
                + ", ".join(
                    f"{self.FOOT_NAMES[f]} {np.round(p['points'][0, f], 3)} "
                    f"(sigma {p['sigma'][0, f]:.3f} m)"
                    for f in range(2)
                ),
                flush=True,
            )
            self._reported = True

    def clear(self) -> None:
        self.prediction = None

    def debug_vis(self, visualizer) -> None:
        import numpy as np

        prediction = self.prediction
        if prediction is None:
            return
        for env_idx in visualizer.get_env_indices(prediction["points"].shape[0]):
            for foot in range(2):
                if not bool(prediction["valid"][env_idx, foot]):
                    continue  # outside the sampled heightmap: the drawn z would be meaningless
                color = self.COLORS[foot]
                point = prediction["points"][env_idx, foot]
                sigma = float(prediction["sigma"][env_idx, foot])
                center = point + np.array([0.0, 0.0, self.LIFT])
                label = f"ssr_foothold_{self.FOOT_NAMES[foot]}_{env_idx}"
                visualizer.add_ellipsoid(
                    center=center,
                    size=np.array([2 * sigma, 2 * sigma, 0.002]),
                    mat=np.eye(3),
                    color=(color[0], color[1], color[2], 0.22),
                    label=label + "_2sigma",
                )
                visualizer.add_sphere(
                    center=center + np.array([0.0, 0.0, 0.08]),
                    radius=0.02,
                    color=(color[0], color[1], color[2], 1.0),
                    label=label + "_marker",
                )
                visualizer.add_arrow(
                    start=prediction["feet"][env_idx, foot] + np.array([0.0, 0.0, 0.03]),
                    end=center,
                    color=(color[0], color[1], color[2], 0.6),
                    width=0.006,
                    label=label + "_arrow",
                )


class SSRHeightmapViz:
    """Live 2D view of the SSR **predicted** heightmaps next to the privileged ground truth.

    The two privileged maps of this task are

    * ``Hb`` -- 18 x 10 = **180** cells over ``x in [-0.5, 1.2] m``, ``y in [-0.45, 0.45] m``
      (0.10 m grid) in the root-yaw frame, label ``ground_z - root_z``;
    * ``Hf`` -- **10 x 5 = 50** cells per foot over ``x in [-0.103, 0.103] m``, ``y in [-0.036, 0.036] m``
      (0.023 x 0.018 m grid) in the foot-yaw frame, label ``ground_z - sole_z``.

    ``Perception.base_decoder`` / ``foot_decoder`` emit those cells in the network's canonical order
    (``arange(180).reshape(18,10).flip(-1)`` and ``arange(100).reshape(2,10,5).flip((0,2))``), so the
    prediction is un-permuted back into the physical grid before drawing, while the ground truth from
    ``terrain.TerrainGeometry.labels`` is already in physical order.

    The recurrent hidden state is maintained here exactly like the play policy does: zeroed on every
    episode reset. A visualization error must never stop the rollout, so ``update`` swallows exceptions
    and disables itself once.
    """

    def __init__(
        self,
        env,
        runner,
        device,
        every: int = 2,
        show_gt: bool = True,
        save_path=None,
        window: bool = False,
        stride: int = 1,
    ):
        import numpy as np
        import torch

        self.np, self.torch = np, torch
        self.env = env
        self.device = device
        self.every = max(1, int(every))
        self.show_gt = bool(show_gt)
        self.save_path = save_path
        self.alg = runner.alg
        self.perception = runner.alg.perception
        self.hidden = torch.zeros(env.num_envs, self.perception.hidden_dim, device=device)
        self.rear_shape = getattr(self.alg.cfg, "rear_map_shape", None)
        self.step_count = 0
        self.saved = False
        self.hb_order = torch.argsort(torch.arange(180).reshape(18, 10).flip(-1).flatten())
        self.hf_order = torch.argsort(torch.arange(100).reshape(2, 10, 5).flip((0, 2)).flatten())
        self.fig = None
        self.images = None
        self.window = bool(window)
        self.stride = max(1, int(stride))
        self.cloud = None
        self._broken = False
        # cell centres of both privileged maps, in their own frames (physical order)
        gx, gy = torch.meshgrid(
            torch.linspace(-0.5, 1.2, 18, device=device),
            torch.linspace(-0.45, 0.45, 10, device=device),
            indexing="ij",
        )
        self.hb_offset = torch.stack((gx, gy), -1).reshape(18, 10, 2)
        fx, fy = torch.meshgrid(
            torch.linspace(-0.103, 0.103, 10, device=device),
            torch.linspace(-0.036, 0.036, 5, device=device),
            indexing="ij",
        )
        self.hf_offset = torch.stack((fx, fy), -1).reshape(10, 5, 2)
        print(
            "[play-ssr] heightmap visualization on: row 1 = Hb (18x10, 1.7x0.9 m @0.10 m), "
            "row 2 = Hf (both feet, 0.206x0.072 m per foot @0.023/0.018 m); "
            "columns = prediction | ground truth | error",
            flush=True,
        )

    # ---------------------------------------------------------------- computation
    def _predict(self, obs):
        torch = self.torch
        with torch.no_grad():
            reset = (self.env.episode_length_buf == 0)[:, None]
            self.hidden = self.hidden * (~reset)
            history, depth = self.alg.inputs(obs)
            latent, _vel, hidden, _logvar = self.perception(history, depth, self.hidden)
            self.hidden = hidden
            zf, zb, _mu = latent.split(16, -1)
            hb = self.perception.base_decoder(zb)[:, self.hb_order].reshape(-1, 18, 10)
            hf = self.perception.foot_decoder(zf)[:, self.hf_order].reshape(-1, 2, 10, 5)
        return hb, hf

    def update(self, obs) -> None:
        if self._broken:
            return
        self.step_count += 1
        try:
            prediction = self._predict(obs)
            if self.step_count % self.every == 0:
                self._update(prediction)
        except Exception as exc:  # noqa: BLE001 - drawing is optional, the rollout is not
            self._broken = True
            print(
                f"[play-ssr] heightmap visualization disabled after an error: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    def _update(self, prediction) -> None:
        np = self.np
        hb_pred, hf_pred = prediction
        state = self.env.ssr_state()
        hb_gt = state["hb"].reshape(-1, 18, 10)
        hf_gt = state["hf"].reshape(-1, 2, 10, 5)
        hb_p = hb_pred[0].float().cpu().numpy()
        hb_g = hb_gt[0].float().cpu().numpy()
        hf_p = hf_pred[0].float().cpu().numpy()
        hf_g = hf_gt[0].float().cpu().numpy()
        # both feet side by side: (10, 10)
        hf_p2 = np.concatenate([hf_p[0], hf_p[1]], axis=1)
        hf_g2 = np.concatenate([hf_g[0], hf_g[1]], axis=1)
        self._store_cloud(hb_pred, hf_pred, hb_gt, hf_gt, state)
        if self.window or self.save_path:
            rear = None
            if self.rear_shape:
                import torch
                from instinct_mj.rl.stairs_ssr.terrain import geometry

                with torch.no_grad():
                    r = self.perception.rear_decoder(self.perception.rear_head(self.hidden[:1]))
                    g, valid, _ = geometry(self.env).rear_labels(
                        state["root"][:1], state["yaw"][:1], self.rear_shape
                    )
                    rear = (r.reshape(self.rear_shape).cpu().numpy(),
                            g.masked_fill(~valid, torch.nan).reshape(self.rear_shape).cpu().numpy())
            self._render(hb_p, hb_g, hf_p2, hf_g2, rear)


    # ---------------------------------------------------------------- 3D point clouds
    def _store_cloud(self, hb_pred, hf_pred, hb_gt, hf_gt, state) -> None:
        """World-space points for the predicted and the privileged maps of env 0."""
        torch = self.torch
        from instinct_mj.rl.stairs_ssr.terrain import rotate_xy

        data = self.env.ssr_state()
        root, yaw = data["root"][0], data["yaw"][0]
        sole, foot_yaw = data["sole"][0], data["foot_yaw"][0]
        hb_valid = data["hb_valid"][0].reshape(18, 10)
        hf_valid = data["hf_valid"][0].reshape(2, 10, 5)
        # Hb: root-yaw frame, z = root_z + label
        hb_xy_p = root[:2] + rotate_xy(self.hb_offset.reshape(-1, 2), yaw)
        hb_xy_g = hb_xy_p
        hb_z_p = root[2] + hb_pred[0].reshape(-1)
        hb_z_g = root[2] + hb_gt[0].reshape(-1).to(hb_z_p.device)
        # Hf: per-foot yaw frame, z = sole_z + label
        hf_xy_p, hf_z_p, hf_xy_g, hf_z_g = [], [], [], []
        for foot in range(2):
            off = self.hf_offset.reshape(-1, 2)
            xy = sole[foot, :2] + rotate_xy(off, foot_yaw[foot])
            hf_xy_p.append(xy)
            hf_xy_g.append(xy)
            hf_z_p.append(sole[foot, 2] + hf_pred[0, foot].reshape(-1))
            hf_z_g.append(sole[foot, 2] + hf_gt[0, foot].reshape(-1).to(hf_z_p[0].device))
        valid_hb = hb_valid.reshape(-1).bool()
        valid_hf = hf_valid.reshape(2, -1).reshape(-1).bool()
        st = self.stride
        self.cloud = {
            "hb_p": torch.stack((hb_xy_p[valid_hb][::st, 0], hb_xy_p[valid_hb][::st, 1],
                                 hb_z_p[valid_hb][::st]), -1).double().cpu().numpy(),
            "hb_g": torch.stack((hb_xy_g[valid_hb][::st, 0], hb_xy_g[valid_hb][::st, 1],
                                 hb_z_g[valid_hb][::st]), -1).double().cpu().numpy(),
        }
        xy_p = torch.cat(hf_xy_p, 0)[valid_hf]
        xy_g = torch.cat(hf_xy_g, 0)[valid_hf]
        self.cloud["hf_p"] = torch.stack((xy_p[::st, 0], xy_p[::st, 1],
                                          torch.cat(hf_z_p, 0)[valid_hf][::st]), -1).double().cpu().numpy()
        self.cloud["hf_g"] = torch.stack((xy_g[::st, 0], xy_g[::st, 1],
                                          torch.cat(hf_z_g, 0)[valid_hf][::st]), -1).double().cpu().numpy()
        if not getattr(self, "_cloud_reported", False):
            print(
                "[play-ssr] map point clouds: Hb {} pred / {} gt, Hf {} pred / {} gt "
                "(orange=Hb pred, purple=Hb gt, cyan=Hf pred, green=Hf gt)".format(
                    len(self.cloud["hb_p"]), len(self.cloud["hb_g"]),
                    len(self.cloud["hf_p"]), len(self.cloud["hf_g"]),
                ),
                flush=True,
            )
            self._cloud_reported = True

    def debug_vis(self, visualizer) -> None:
        """Draw both clouds with the viewer's 3D primitives (called every rendered frame)."""
        cloud = self.cloud
        if cloud is None:
            return
        style = (
            ("hb_p", self.COLOR_HB_PRED, 0.011, 0.004),
            ("hb_g", self.COLOR_HB_GT, 0.008, 0.010),
            ("hf_p", self.COLOR_HF_PRED, 0.007, 0.004),
            ("hf_g", self.COLOR_HF_GT, 0.005, 0.010),
        )
        for key, color, radius, lift in style:
            points = cloud[key]
            for point in points:
                visualizer.add_sphere(
                    center=point + (0.0, 0.0, lift),
                    radius=radius,
                    color=(color[0], color[1], color[2], 0.85),
                )

    COLOR_HB_PRED = (1.0, 0.55, 0.10)
    COLOR_HB_GT = (0.55, 0.25, 0.85)
    COLOR_HF_PRED = (0.10, 0.80, 1.00)
    COLOR_HF_GT = (0.15, 0.85, 0.35)

    # ---------------------------------------------------------------- drawing
    def _ensure_figure(self):
        import matplotlib

        if self.fig is not None:
            return
        matplotlib.use("Agg" if self.save_path else "TkAgg", force=True)
        import matplotlib.pyplot as plt

        self.plt = plt
        self.fig, axes = plt.subplots(3 if self.rear_shape else 2, 3,
                                      figsize=(11.0, 9.0 if self.rear_shape else 6.4))
        self.fig.suptitle(
            "SSR predicted heightmaps | privileged ground truth | error   "
            "(row 1: Hb 18x10 root frame, row 2: Hf left|right foot frame)"
        )
        self.images = {}
        for j, key in enumerate(("hb_p", "hb_g", "hb_e")):
            ax = axes[0, j]
            im = ax.imshow(self.np.zeros((18, 10)), origin="lower", aspect="auto", cmap="viridis")
            ax.set_xlabel("y cell (0.1 m)", fontsize=7)
            ax.set_ylabel("x cell (0.1 m)", fontsize=7)
            self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            self.images[key] = im
        for j, key in enumerate(("hf_p", "hf_g", "hf_e")):
            ax = axes[1, j]
            im = ax.imshow(self.np.zeros((10, 10)), origin="lower", aspect="auto", cmap="viridis")
            ax.set_xlabel("y cell (0.023/0.018 m), left | right", fontsize=7)
            ax.set_ylabel("x cell", fontsize=7)
            self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
            self.images[key] = im
        self.axes = axes
        if self.rear_shape:
            for ax, key in zip(axes[2], ("rear_p", "rear_g", "rear_e")):
                im = ax.imshow(self.np.zeros(self.rear_shape), origin="lower", aspect="auto")
                self.fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
                self.images[key] = im
        self.plt.ion()
        self.plt.show(block=False)

    def _render(self, hb_p, hb_g, hf_p, hf_g, rear=None) -> None:
        np = self.np
        if not (self.window or self.save_path):
            return
        self._ensure_figure()
        panels = (
            ("hb_p", hb_p, "Hb prediction"),
            ("hb_g", hb_g, "Hb ground truth"),
            ("hb_e", np.abs(hb_p - hb_g), "|Hb error|"),
            ("hf_p", hf_p, "Hf prediction (L|R)"),
            ("hf_g", hf_g, "Hf ground truth (L|R)"),
            ("hf_e", np.abs(hf_p - hf_g), "|Hf error|"),
        )
        if rear is not None:
            pred, truth = rear
            panels += (("rear_p", pred, "Rear prediction"), ("rear_g", truth, "Rear ground truth"),
                       ("rear_e", np.abs(pred - truth), "|Rear error|"))
        for key, data, title in panels:
            im = self.images[key]
            im.set_data(data)
            lo, hi = float(np.nanmin(data)), float(np.nanmax(data))
            im.set_clim(lo, hi if hi > lo else lo + 1e-3)
            if key.endswith("_e"):
                im.axes.set_title(f"{title}  rms {np.sqrt(np.nanmean(data ** 2)) * 100:.1f} cm", fontsize=8)
            else:
                im.axes.set_title(f"{title}  min {lo:+.3f} max {hi:+.3f} m", fontsize=8)
        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()
        if self.save_path and not self.saved:
            self.fig.savefig(self.save_path, dpi=110, bbox_inches="tight")
            print(f"[play-ssr] wrote the first map frame to {self.save_path}", flush=True)
            self.saved = True

    def close(self) -> None:
        if self.fig is not None:
            try:
                self.plt.close(self.fig)
            except Exception:  # noqa: BLE001
                pass
            self.fig = None


class _VizAdapter:
    """``env.manager_visualizers`` entry: ``ManagerBasedRlEnv.update_visualizers`` calls ``debug_vis``."""

    def __init__(self, viz: SSRFootholdViz):
        self.viz = viz

    def debug_vis(self, visualizer) -> None:
        self.viz.debug_vis(visualizer)


def _export_onnx(runner, cfg, args) -> None:
    """Write ``ssr_policy.onnx`` + ``ssr_contract.json`` (the SSR deployment contract)."""
    export_dir = args.export_dir or os.path.join(os.path.dirname(cfg.checkpoint_file), "exported")
    os.makedirs(export_dir, exist_ok=True)
    try:
        runner.export_as_onnx(None, export_model_dir=export_dir)
    except Exception as exc:  # noqa: BLE001 - onnx / torch versions differ between machines
        raise SystemExit(f"[play-ssr] ONNX export failed: {type(exc).__name__}: {exc}") from exc
    print(f"[play-ssr] exported the SSR ONNX contract to {export_dir}")
    for name in ("ssr_policy.onnx", "ssr_contract.json"):
        path = os.path.join(export_dir, name)
        if os.path.isfile(path):
            print(f"[play-ssr]   {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def _build_gamepad(cfg, vec_env, viewer_env):
    """Attach an Xbox controller to the vector env (returns the controller or ``None``)."""
    if not cfg.gamepad:
        return None
    from instinct_mj.scripts.instinct_rl.play import _warn_if_gamepad_has_no_effect
    from instinct_mj.utils.xbox_controller import XboxController, XboxControllerCfg

    gamepad = XboxController(
        XboxControllerCfg(
            device=cfg.gamepad_device,
            max_lin_x=cfg.gamepad_max_lin_x,
            max_lin_y=cfg.gamepad_max_lin_y,
            max_yaw=cfg.gamepad_max_yaw,
        )
    )
    viewer_env.gamepad = gamepad
    print(
        f"[play-ssr] Xbox teleop on {cfg.gamepad_device}: left stick vx/vy, right stick yaw, "
        "A = stop, X = reset, B = pause."
    )
    _warn_if_gamepad_has_no_effect(vec_env)
    return gamepad


def _install_command_print(viewer_env, vec_env, gamepad) -> None:
    """Print (stick -> published command) every 50 control steps so the operator sees the mapping."""
    raw_get_observations = viewer_env.get_observations
    term = vec_env.unwrapped.command_manager.get_term("base_velocity")
    counter = {"n": 0}

    def get_observations_and_print():
        obs = raw_get_observations()
        counter["n"] += 1
        if counter["n"] % 50 == 0:
            stick = gamepad.command_vector()
            cmd = term.vel_command_b[0]
            print(
                f"[teleop] stick ({stick[0]:+.2f}, {stick[1]:+.2f}, {stick[2]:+.2f}) -> command "
                f"({float(cmd[0]):+.2f}, {float(cmd[1]):+.2f}, {float(cmd[2]):+.2f})",
                flush=True,
            )
        return obs

    viewer_env.get_observations = get_observations_and_print


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    # ``MUJOCO_GL`` must be set before mujoco is imported (the whole stack imports it).
    backend = _viewer_backend(args.viewer)
    if backend == "native":
        os.environ["MUJOCO_GL"] = "glfw"
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")

    checkpoint = os.path.abspath(os.path.expanduser(args.checkpoint_file))
    if not os.path.isfile(checkpoint):
        raise SystemExit(f"[play-ssr] checkpoint not found: {checkpoint}")
    fmt = _checkpoint_format(checkpoint)
    args.bidirectional = fmt == "g1-stairs-ssr-bidirectional-v1"
    if fmt != CHECKPOINT_FORMAT and not args.bidirectional:
        raise SystemExit(
            f"[play-ssr] {checkpoint} is not an SSR checkpoint (format={fmt!r}, expected {CHECKPOINT_FORMAT!r}).\n"
            "  SuperMimic runs -> scripts/stairs/play_stairs.py; TR-Net PPO runs -> `instinct-play`."
        )
    args.checkpoint_file = checkpoint
    if args.bidirectional and args.task == DEFAULT_TASK:
        args.task = "Instinct-stairs-Bidirectional-SSR-G1-Play-v0"

    from mjlab.utils.torch import configure_torch_backends
    from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

    import instinct_mj.tasks  # noqa: F401  (register the tasks)
    from instinct_mj.scripts.instinct_rl.play import (
        PlayConfig,
        _ViewerEnvAdapter,
        _force_viewer_realtime_1x,
        _patch_world_free_camera,
        _resolve_device,
        _resolve_rollout_steps,
        _run_headless_rollout,
        _warn_if_command_needs_gamepad,
    )

    configure_torch_backends()
    device = _resolve_device(args.device)
    cfg = PlayConfig(
        checkpoint_file=checkpoint,
        num_envs=args.num_envs,
        device=device,
        viewer=args.viewer,
        max_steps=args.max_steps,
        video=_flag(args.video) if args.video is not None else False,
        video_length=args.video_length,
        video_dir=args.video_dir,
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
        foothold_viz=False,
        use_onnx=False,
    )

    env, vec_env = _build_env(args, cfg, device, backend)
    viewer_env = _ViewerEnvAdapter(vec_env)
    if not cfg.gamepad:
        _warn_if_command_needs_gamepad(vec_env)

    runner, policy = _build_policy(args, vec_env, device)

    do_viz = _flag(args.foothold_viz) if args.foothold_viz is not None else (backend != "none")
    if do_viz:
        viz = SSRFootholdViz(env.unwrapped, runner, device)
        env.unwrapped.manager_visualizers["ssr_foothold"] = _VizAdapter(viz)
        viewer_env.foothold_viz = viz

    do_cloud = _flag(args.map_cloud) if args.map_cloud is not None else (backend != "none")
    want_window = _flag(args.map_window) if args.map_window is not None else False
    do_map_viz = do_cloud or want_window or bool(args.map_viz_save)
    map_viz = None
    if do_map_viz:
        map_viz = SSRHeightmapViz(
            env.unwrapped,
            runner,
            device,
            every=args.map_viz_every,
            show_gt=_flag(args.map_viz_gt),
            save_path=args.map_viz_save,
            window=want_window,
            stride=args.map_cloud_stride,
        )
        if do_cloud:
            env.unwrapped.manager_visualizers["ssr_height_cloud"] = _VizAdapter(map_viz)
        # The adapter's step() already handles the foothold prediction; wrap it once more so the
        # heightmap window sees the freshly stepped observation (it needs the *current* policy obs).
        _inner_step = viewer_env.step

        def _step_with_maps(actions):
            out = _inner_step(actions)
            try:
                obs_now = viewer_env.get_observations()
                map_viz.update(obs_now)
            except Exception as exc:  # noqa: BLE001 - never break the rollout for a plot
                print(f"[play-ssr] map viz skipped: {type(exc).__name__}: {exc}", flush=True)
            return out

        viewer_env.step = _step_with_maps

    if args.export_onnx or args.export_only:
        _export_onnx(runner, cfg, args)
        if args.export_only:
            viewer_env.close()
            return 0

    gamepad = _build_gamepad(cfg, vec_env, viewer_env)
    if gamepad is not None and _flag(args.print_command):
        _install_command_print(viewer_env, vec_env, gamepad)

    rollout_steps = _resolve_rollout_steps(cfg)
    if backend == "native":
        viewer = NativeMujocoViewer(viewer_env, policy)
        _patch_world_free_camera(viewer)
        _force_viewer_realtime_1x(viewer)
        if gamepad is not None:
            gamepad.on_reset = viewer.request_reset
            gamepad.on_toggle_pause = viewer.request_toggle_pause
        viewer.run(num_steps=rollout_steps)
    elif backend == "viser":
        viewer = ViserPlayViewer(viewer_env, policy)
        _force_viewer_realtime_1x(viewer)
        if gamepad is not None:
            gamepad.on_reset = viewer.request_reset
            gamepad.on_toggle_pause = viewer.request_toggle_pause
        viewer.run(num_steps=rollout_steps)
    elif backend == "none":
        _run_headless_rollout(viewer_env, policy, num_steps=rollout_steps)
    else:
        raise SystemExit(f"[play-ssr] unsupported viewer backend {backend!r}")

    viewer_env.close()
    if map_viz is not None:
        map_viz.close()
    if gamepad is not None:
        gamepad.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
