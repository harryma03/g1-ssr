"""Play Instinct-RL policies on mjlab tasks."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import mjlab
import torch
import tyro
from instinct_rl.runners import OnPolicyRunner
from mjlab.scripts._cli import maybe_print_top_level_help
from mjlab.utils.torch import configure_torch_backends
from mjlab.utils.wrappers import VideoRecorder
from mjlab.viewer import NativeMujocoViewer, ViserPlayViewer

import instinct_mj.tasks  # noqa: F401
from instinct_mj.rl import InstinctRlVecEnvWrapper
from instinct_mj.tasks.registry import (
    list_tasks,
    load_env_cfg,
    load_env_cls,
    load_instinct_rl_cfg,
    load_runner_cls,
    load_vecenv_cls,
)


@dataclass(frozen=True)
class PlayConfig:
    agent: Literal["zero", "random", "trained"] = "trained"
    checkpoint_file: str | None = None
    load_run: str | None = None
    checkpoint_pattern: str | None = None
    num_envs: int | None = None
    device: str | None = None
    viewer: Literal["auto", "native", "viser", "none"] = "auto"
    max_steps: int | None = None
    video: bool = False
    video_length: int = 400
    video_dir: str | None = None
    video_height: int | None = None
    video_width: int | None = None
    export_onnx: bool = False
    onnx_output_dir: str | None = None
    use_onnx: bool = False
    onnx_model_dir: str | None = None
    no_resume: bool = False
    no_terminations: bool = False
    no_obs_noise: bool = False
    """Disable observation noise (``enable_corruption``) for play.

    The task configs turn corruption on for training, so play feeds the policy freshly
    sampled proprio/depth noise every step, which shows up as jitter. Turning it off
    gives a smoother, repeatable rollout (mjlab documents ``enable_corruption`` as
    "True during training, False during evaluation").
    """
    gamepad: bool = False
    """Enable Xbox gamepad teleop (reads ``/dev/input/js0`` via the Linux joystick API, no extra deps).

    Mapping (body frame): left stick Y -> vx, left stick X -> vy, right stick X -> yaw rate.
    Hold A = emergency stop, press X = reset env, press B = toggle pause (viewer modes).
    Run ``python -m instinct_mj.utils.xbox_controller`` for a live axis/button calibration probe.
    """
    gamepad_device: str = "/dev/input/js0"
    """Joystick device node for ``--gamepad`` (e.g. ``/dev/input/js1`` for a second controller)."""
    gamepad_max_lin_x: float = 1.0
    """Maximum forward/backward velocity command (m/s) from the left stick Y."""
    gamepad_max_lin_y: float = 0.5
    """Maximum lateral velocity command (m/s) from the left stick X."""
    gamepad_max_yaw: float = 1.0
    """Maximum yaw-rate command (rad/s) from the right stick X."""
    fast_terrain: bool = False
    """Skip the terrain virtual obstacles (edge cylinders) when building the scene.

    They only feed the ``volume_points_penetration`` reward term, which play does not need, and their extraction costs
    1-2 minutes on the parkour terrains.
    """
    terrain_seed: int | None = None
    """Pin the terrain generator seed (default: the task cfg, which is usually a random seed per launch).

    A fixed seed makes the terrain reproducible, which also makes the virtual-obstacle edge cache
    (``~/.cache/instinct_mj/terrain_edge_cache``) hit on the next launch instead of re-extracting the edges.
    """
    terrain_rows: int | None = None
    """Number of difficulty rows of the generated terrain (default: the task cfg; the play cfg uses 4, training uses 10).

    The robot spawn level is a row index, so ``--terrain-level`` can only reach ``terrain_rows - 1``. Raise this
    (e.g. ``--terrain-rows 10``) to spawn on the harder stair levels; the build time and the memory of the
    terrain grow with the number of cells. In curriculum mode the generator derives the columns from the
    sub-terrains, so ``num_cols`` is not used here.
    """
    terrain_type: str | None = None
    """Spawn the first environment on this terrain column: a sub-terrain name or a column index.

    Names are the keys of ``scene.terrain.terrain_generator.sub_terrains`` (a unique substring is enough), e.g.
    ``pyramid_stairs``, ``pyramid_stairs_high``, ``pyramid_stairs_inv`` (descending), ``pyramid_stairs_inv_high``,
    ``square_gaps``, ``boxes``, ``mesh_boxes``, ``perlin_rough``, ``perlin_rough_stand``, ``hf_pyramid_slope_inv``.
    The available columns and their indices are printed at startup. Default: a random cell, as in training.
    """
    terrain_level: int | None = None
    """Spawn the first environment on this difficulty row (0-based; 0 = easiest, ``terrain_rows - 1`` = hardest)."""
    terrain_pin_all: bool = False
    """Apply ``--terrain-type`` / ``--terrain-level`` to every env instead of only env 0.

    The teleop task drives env 0 only, and several envs on the same cell would spawn on top of each other, so the
    default pins env 0 only and leaves the others on their random cells.
    """
    foothold_viz: bool = False
    """Draw the SSR foothold predictor's imagined landing point of both feet (training-only head).

    The predictor is not part of ``model_*.pt`` / the ONNX export: SuperMimic training with
    ``--agent.foothold-enabled True`` stores it in ``supermimic_state_<it>.pt`` next to the
    checkpoint. Play rebuilds the analytic SuperMimic MDP at the run's heightmap resolution,
    restores that predictor and evaluates it once per control step on the live state, exactly
    like ``ParkourSuperMimicRunner.collect`` (state, applied action, previous action, feet
    timers and the velocity command the policy observes). Drawn per foot: the predicted sole
    center of the next sustained contact (orange = left, cyan = right; bright = swinging,
    faint = stance), its footprint colored by the imagined support (green = supported,
    red = unsupported), the 2-sigma position uncertainty, and an arrow from a swinging foot.
    The policy input is untouched, so this only costs a predictor forward pass per step plus
    the one-time heightmap build. Press ``R`` in the native viewer to toggle debug geometry.
    """
    foothold_state_file: str | None = None
    """Sidecar ``supermimic_state_<it>.pt`` used by ``--foothold-viz``.

    Default: derived from ``--checkpoint-file`` (``model_<it>.pt`` -> ``supermimic_state_<it>.pt``
    in the same run directory, else the newest sidecar there).
    """


class _ViewerEnvAdapter:
    """Adapter so mjlab viewers can consume instinct_rl vec envs."""

    def __init__(self, vec_env: InstinctRlVecEnvWrapper, gamepad=None):
        self._vec_env = vec_env
        self.gamepad = gamepad
        self.foothold_viz = None
        """Optional ``foothold_viz.FootholdViz``: predicts before each step, draws in the viewer."""
        self.num_envs = vec_env.num_envs

    @property
    def device(self):
        return self._vec_env.device

    @property
    def cfg(self):
        return self._vec_env.cfg

    @property
    def unwrapped(self):
        return self._vec_env.unwrapped

    def get_observations(self):
        if self.gamepad is not None:
            self.gamepad.update()
            self.gamepad.apply_to_env(self._vec_env)
        obs, _ = self._vec_env.get_observations()
        return obs

    def step(self, actions):
        if self.foothold_viz is not None:
            # Pre-step state, like ParkourSuperMimicRunner.collect (the prediction uses S_t, a_t, a_{t-1}).
            self.foothold_viz.update(actions)
        return self._vec_env.step(actions)

    def reset(self):
        if self.foothold_viz is not None:
            self.foothold_viz.clear()
        return self._vec_env.reset()

    def close(self):
        return self._vec_env.close()


def _resolve_device(device: str | None) -> str:
    if device is not None:
        return device
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _resolve_viewer_backend(viewer: str) -> str:
    if viewer != "auto":
        return viewer
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return "native" if has_display else "viser"


def _disable_headless_debug_visualization(env_cfg) -> None:
    """Disable GUI-dependent debug visualizations for headless play runs."""
    scene = getattr(env_cfg, "scene", None)
    if scene is not None:
        sensors = getattr(scene, "sensors", ())
        for sensor_cfg in sensors:
            if getattr(sensor_cfg, "debug_vis", None) is not None:
                if getattr(sensor_cfg, "reference_entity_name", None) is not None:
                    continue
                sensor_cfg.debug_vis = False

    commands = getattr(env_cfg, "commands", None)
    if isinstance(commands, dict):
        for command_cfg in commands.values():
            if getattr(command_cfg, "debug_vis", None) is not None:
                command_cfg.debug_vis = False

    observations = getattr(env_cfg, "observations", None)
    if isinstance(observations, dict):
        for group_cfg in observations.values():
            if group_cfg is None:
                continue
            terms = getattr(group_cfg, "terms", None)
            if not isinstance(terms, dict):
                continue
            for term_cfg in terms.values():
                params = getattr(term_cfg, "params", None)
                if isinstance(params, dict) and "debug_vis" in params:
                    params["debug_vis"] = False


def _resolve_rollout_steps(cfg: PlayConfig) -> int | None:
    if cfg.max_steps is not None:
        return cfg.max_steps
    if cfg.viewer == "none":
        return cfg.video_length if cfg.video else 300
    return None


def _force_viewer_realtime_1x(viewer) -> None:
    """Set viewer playback speed to 1x at startup."""
    multipliers = list(getattr(viewer, "SPEED_MULTIPLIERS", ()))
    if len(multipliers) == 0:
        return
    if 1.0 in multipliers:
        speed_index = multipliers.index(1.0)
    else:
        speed_index = min(range(len(multipliers)), key=lambda i: abs(multipliers[i] - 1.0))
    viewer._speed_index = int(speed_index)
    viewer._time_multiplier = float(multipliers[speed_index])


def _patch_world_free_camera(viewer: NativeMujocoViewer) -> None:
    cfg = getattr(viewer, "cfg", None)
    if cfg is None or not hasattr(cfg, "OriginType"):
        return
    if cfg.origin_type != cfg.OriginType.WORLD:
        return
    if not hasattr(viewer, "_setup_camera") or not hasattr(viewer, "_set_camera_world"):
        return

    original_setup_camera = viewer._setup_camera

    def _wrapped_setup_camera() -> None:
        original_setup_camera()
        if getattr(viewer, "viewer", None) is not None:
            viewer._set_camera_world()

    viewer._setup_camera = _wrapped_setup_camera

def _disable_obs_corruption(env_cfg) -> None:
    """Turn off observation noise for play (see ``PlayConfig.no_obs_noise``)."""
    observations = getattr(env_cfg, "observations", None)
    if not isinstance(observations, dict):
        return
    disabled = []
    for group_name, group_cfg in observations.items():
        if group_cfg is not None and getattr(group_cfg, "enable_corruption", False):
            group_cfg.enable_corruption = False
            disabled.append(group_name)
    if disabled:
        print(f"[INFO] Observation noise disabled for: {', '.join(disabled)}")


def _warn_if_command_needs_gamepad(vec_env: InstinctRlVecEnvWrapper) -> None:
    """Explain why a stick-driven task just stands there when ``--gamepad`` is off."""
    command_manager = getattr(vec_env.unwrapped, "command_manager", None)
    if command_manager is None:
        return
    for name in getattr(command_manager, "active_terms", ()) or ():
        term = command_manager.get_term(name)
        if term is not None and hasattr(term, "set_teleop_command"):
            print(
                f"[WARNING] Command term '{name}' is driven by the gamepad, but --gamepad is off. "
                "Run with --gamepad True, otherwise the robot keeps a zero command."
            )
            return


def _warn_if_gamepad_has_no_effect(vec_env: InstinctRlVecEnvWrapper) -> None:
    """Warn when the task's command term recomputes itself, ignoring the sticks."""
    command_manager = getattr(vec_env.unwrapped, "command_manager", None)
    if command_manager is None:
        return
    for name in getattr(command_manager, "active_terms", ()) or ():
        term = command_manager.get_term(name)
        if term is None or hasattr(term, "set_teleop_command"):
            continue
        if type(term).__name__ == "PoseVelocityCommand":
            print(
                f"[WARNING] Command term '{name}' is a PoseVelocityCommand: it recomputes the command "
                "from the sampled target point on every step, so the gamepad sticks are overwritten "
                "and have no effect. Use a teleop task instead "
                "(e.g. Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0)."
            )
            return


def _build_dummy_policy(agent_mode: str, action_shape: tuple[int, ...], device: str):
    if agent_mode == "zero":

        def zero_policy(_obs: torch.Tensor) -> torch.Tensor:
            return torch.zeros(action_shape, device=device)

        return zero_policy

    def random_policy(_obs: torch.Tensor) -> torch.Tensor:
        return 2.0 * torch.rand(action_shape, device=device) - 1.0

    return random_policy


def _resolve_checkpoint(
    task_id: str,
    cfg: PlayConfig,
    agent_cfg,
) -> Path:
    if cfg.checkpoint_file is not None:
        checkpoint = Path(cfg.checkpoint_file).expanduser().resolve()
        if not checkpoint.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
        if checkpoint.stat().st_size == 0:
            raise ValueError(
                f"Checkpoint is empty (0 bytes): {checkpoint}\n"
                "  The run was interrupted (crash / kill) while writing it, so there is nothing to load.\n"
                "  Point --checkpoint-file at a non-empty model_<it>.pt of that run (or an earlier run)."
            )
        return checkpoint

    log_root_path = Path("logs") / "instinct_rl" / agent_cfg.experiment_name
    run_regex = cfg.load_run if cfg.load_run not in (None, "") else agent_cfg.load_run
    if run_regex in (None, ""):
        run_regex = ".*"
    checkpoint_regex = cfg.checkpoint_pattern if cfg.checkpoint_pattern is not None else agent_cfg.load_checkpoint
    if checkpoint_regex in (None, ""):
        checkpoint_regex = "model_.*.pt"

    if not log_root_path.exists():
        raise ValueError(f"Log path does not exist: {log_root_path}")

    candidate_runs: list[Path] = []
    for run in log_root_path.iterdir():
        if not run.is_dir():
            continue
        if run.name == "wandb_checkpoints":
            continue
        # Keep play artifacts out of auto checkpoint lookup by default.
        if run_regex == ".*" and run.name == "_play":
            continue
        if re.match(run_regex, run.name):
            candidate_runs.append(run)

    if len(candidate_runs) == 0:
        raise ValueError(f"No run directories found in {log_root_path} matching '{run_regex}'")
    candidate_runs.sort()

    for run_path in reversed(candidate_runs):
        checkpoints = [
            file.name
            for file in run_path.iterdir()
            if file.is_file()
            and file.stat().st_size > 0  # skip 0-byte checkpoints of interrupted saves
            and re.match(checkpoint_regex, file.name)
        ]
        if len(checkpoints) == 0:
            continue
        checkpoints.sort(key=lambda name: f"{name:0>15}")
        checkpoint = run_path / checkpoints[-1]
        print(f"[INFO] Auto-selected checkpoint for {task_id}: {checkpoint}")
        return checkpoint

    raise ValueError(
        "No checkpoint file found in matching runs.\n"
        f"  log_path: {log_root_path}\n"
        f"  run_regex: {run_regex}\n"
        f"  checkpoint_regex: {checkpoint_regex}"
    )


def _resolve_foothold_state_file(*, cfg: PlayConfig, checkpoint: Path | None) -> Path:
    """Locate the ``supermimic_state_<it>.pt`` sidecar that holds the foothold predictor."""
    if cfg.foothold_state_file is not None:
        path = Path(cfg.foothold_state_file).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Foothold sidecar not found: {path}")
        return path

    if checkpoint is None:
        raise ValueError(
            "`--foothold-viz` needs `--checkpoint-file` (the sidecar is derived from it) or an explicit "
            "`--foothold-state-file`."
        )

    match = re.match(r"^model_(.+)\.pt$", checkpoint.name)
    if match is not None:
        expected = checkpoint.parent / f"supermimic_state_{match.group(1)}.pt"
        if expected.is_file() and expected.stat().st_size > 0:
            return expected

    sidecars = sorted(
        (path for path in checkpoint.parent.glob("supermimic_state_*.pt") if path.stat().st_size > 0),
        key=lambda path: path.name,
    )
    if not sidecars:
        raise FileNotFoundError(
            f"No supermimic_state_*.pt next to {checkpoint}.\n"
            "  The future-contact predictor is saved only by SuperMimic training runs started with\n"
            "  `--agent.foothold-enabled True`; older runs and plain PPO runs have none."
        )
    print(
        f"[WARNING] {checkpoint.name} has no matching sidecar; using the newest one {sidecars[-1].name} "
        "(the predictor and the policy then come from different iterations)."
    )
    return sidecars[-1]


def _terrain_column_table(generator_cfg) -> tuple[list[str], dict[int, int], dict[int, int]]:
    """Sub-terrain names, the ``sub-terrain index -> column`` map and its inverse of the generated terrain."""
    from instinct_mj.tasks.parkour.mdp.commands.pose_velocity_command import compute_column_sub_terrains

    names = list(generator_cfg.sub_terrains.keys())
    column_of_sub: dict[int, int] = {}
    sub_of_column: dict[int, int] = {}
    for column, sub_index in enumerate(compute_column_sub_terrains(generator_cfg).tolist()):
        column_of_sub.setdefault(int(sub_index), column)
        sub_of_column.setdefault(column, int(sub_index))
    return names, column_of_sub, sub_of_column


def _resolve_terrain_column(spec: str, names: list[str], column_of_sub: dict[int, int], num_cols: int) -> int:
    """``--terrain-type`` value -> column index (integer, exact name, or unique case-insensitive substring)."""
    text = spec.strip()
    if text.lstrip("+-").isdigit():
        column = int(text)
        if not 0 <= column < num_cols:
            raise ValueError(f"`--terrain-type {spec}`: column index must be in [0, {num_cols - 1}].")
        return column
    exact = [i for i, name in enumerate(names) if name.lower() == text.lower()]
    matches = exact or [i for i, name in enumerate(names) if text.lower() in name.lower()]
    if len(matches) != 1:
        available = ", ".join(f"{column_of_sub.get(i, -1)}:{name}" for i, name in enumerate(names))
        reason = "unknown" if not matches else "ambiguous"
        raise ValueError(f"`--terrain-type {spec}` is {reason}. Available columns (index:name): {available}")
    sub_index = matches[0]
    if sub_index not in column_of_sub:
        raise ValueError(f"`--terrain-type {spec}`: sub-terrain '{names[sub_index]}' has no generated column.")
    return column_of_sub[sub_index]


def supports_supermimic_play_extras(task_id: str) -> bool:
    """Whether ``--use-onnx`` / ``--foothold-viz`` apply to this task.

    Both are features of the **SuperMimic parkour task family**: an ONNX export of the MoE actor with
    the depth encoder, and the SSR future-contact head that lives in ``supermimic_state_<it>.pt``.
    The stairs task (``Instinct-stairs-*``) uses the same runner, the same policy/observation groups
    and the same foothold head -- it is the parkour task with a different terrain and reference
    mixture -- so the same code path applies. The check used to be ``"Parkour" in task_id``, which
    rejected the stairs task purely because of its name.
    """
    return "Parkour" in task_id or task_id.startswith("Instinct-stairs-")


def _pin_spawn_terrain(env, cfg: PlayConfig) -> None:
    """Move env 0 (or every env with ``--terrain-pin-all``) onto a fixed (terrain type, level) cell.

    The parkour play task spawns every robot on a random sub-terrain cell; pinning rewrites the terrain
    assignment and ``scene.env_origins``, which ``reset_root_state_uniform`` uses as the spawn position. Must run
    before the first ``reset()`` (i.e. before the vec-env wrapper is created) to affect the spawn.
    """
    if cfg.terrain_type is None and cfg.terrain_level is None:
        return

    terrain = getattr(env.scene, "terrain", None)
    origins = getattr(terrain, "terrain_origins", None) if terrain is not None else None
    if origins is None:
        print("[WARNING] --terrain-type/--terrain-level ignored: this task has no generated terrain.")
        return

    names, column_of_sub, sub_of_column = _terrain_column_table(terrain.cfg.terrain_generator)
    num_rows, num_cols = origins.shape[:2]
    print("[INFO] Terrain columns (index:name): " + ", ".join(f"{col}:{names[sub]}" for col, sub in sorted(sub_of_column.items())))
    print(f"[INFO] Terrain rows (difficulty levels): 0..{num_rows - 1}")

    column = _resolve_terrain_column(cfg.terrain_type, names, column_of_sub, num_cols) if cfg.terrain_type is not None else None
    if cfg.terrain_level is not None and not 0 <= cfg.terrain_level < num_rows:
        raise ValueError(
            f"`--terrain-level {cfg.terrain_level}` is out of range: this terrain has rows 0..{num_rows - 1}.\n"
            "  The play cfg uses 4 rows; pass `--terrain-rows` (e.g. 10) to reach harder stair levels."
        )

    ids = (
        torch.arange(env.num_envs, device=env.device)
        if cfg.terrain_pin_all
        else torch.zeros(1, dtype=torch.long, device=env.device)
    )
    if column is not None:
        terrain.terrain_types[ids] = column
    if cfg.terrain_level is not None:
        terrain.terrain_levels[ids] = int(cfg.terrain_level)
    env.scene.env_origins[:] = origins[terrain.terrain_levels, terrain.terrain_types]
    _freeze_pinned_cell(env, ids, column, cfg.terrain_level, origins)

    # The command term clamps its velocity ranges / random-velocity flags by terrain type.
    command_manager = getattr(env, "command_manager", None)
    for name in getattr(command_manager, "active_terms", ()) or ():
        term = command_manager.get_term(name)
        if term is not None and hasattr(term, "assign_velocity_ranges"):
            term.assign_velocity_ranges()

    for env_id in ids.tolist():
        column_id = int(terrain.terrain_types[env_id])
        level_id = int(terrain.terrain_levels[env_id])
        name = names[sub_of_column[column_id]] if column_id in sub_of_column else f"column {column_id}"
        print(
            f"[INFO] env {env_id} spawns on {name} (column {column_id}), level {level_id}, "
            f"origin {env.scene.env_origins[env_id].tolist()}"
        )


def _freeze_pinned_cell(env, ids, column: int | None, level: int | None, origins) -> None:
    """Keep the pinned envs on their cell across resets: the reset event and the curriculum both re-draw cells.

    ``TerrainEntity.randomize_env_origins`` (a ``mode="reset"`` event) and ``update_env_origins`` (the parkour
    curriculum, called when an episode ends) move envs to other cells/rows; without this hook a pinned demo cell
    drifts after the first fall. The hooks re-apply the pinned assignment and recompute ``scene.env_origins``;
    a dimension that was not pinned (e.g. only ``--terrain-type``) stays free.
    """
    terrain = env.scene.terrain

    def restore_after(original):
        def wrapped(*args, **kwargs):
            original(*args, **kwargs)
            if column is not None:
                terrain.terrain_types[ids] = column
            if level is not None:
                terrain.terrain_levels[ids] = int(level)
            env.scene.env_origins[ids] = origins[terrain.terrain_levels[ids], terrain.terrain_types[ids]]

        return wrapped

    terrain.randomize_env_origins = restore_after(terrain.randomize_env_origins)
    terrain.update_env_origins = restore_after(terrain.update_env_origins)
    pinned = ids.tolist()
    print(f"[INFO] Pinned cell is frozen for env(s) {pinned} (survives X-reset / curriculum moves).")


def _resolve_video_dir(
    *,
    cfg: PlayConfig,
    task_id: str,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.video_dir is not None:
        return Path(cfg.video_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "videos" / "play"
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / task_id / "videos" / "play"


def _resolve_onnx_output_dir(
    *,
    cfg: PlayConfig,
    task_id: str,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.onnx_output_dir is not None:
        return Path(cfg.onnx_output_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "exported"
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / task_id / "exported"


def _resolve_onnx_model_dir(
    *,
    cfg: PlayConfig,
    agent_cfg,
    checkpoint: Path | None,
) -> Path:
    if cfg.onnx_model_dir is not None:
        return Path(cfg.onnx_model_dir).expanduser().resolve()
    if checkpoint is not None:
        return checkpoint.parent / "exported"
    if cfg.load_run:
        load_run = Path(cfg.load_run).expanduser()
        if load_run.is_absolute():
            return load_run.resolve() / "exported"
        return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / cfg.load_run / "exported"
    run_name = str(getattr(agent_cfg, "run_name", "") or "")
    return Path("logs") / "instinct_rl" / agent_cfg.experiment_name / f"{run_name}_play" / "exported"


def _build_parkour_onnx_policy(
    *,
    vec_env: InstinctRlVecEnvWrapper,
    agent_cfg,
    model_dir: Path,
):
    from instinct_rl.utils.utils import get_subobs_by_components, get_subobs_size

    from instinct_mj.tasks.parkour.scripts.onnxer import load_parkour_onnx_model

    encoder_path = model_dir / "0-depth_encoder.onnx"
    actor_path = model_dir / "actor.onnx"
    missing_files = [str(path) for path in (encoder_path, actor_path) if not path.exists()]
    if missing_files:
        missing_lines = "\n".join(f"  - {path}" for path in missing_files)
        raise FileNotFoundError(f"Missing ONNX model files:\n{missing_lines}")

    obs_segments = vec_env.get_obs_format()["policy"]
    if "depth_image" not in obs_segments:
        raise ValueError("Parkour ONNX inference requires `depth_image` in policy observations.")

    depth_components = agent_cfg.policy.encoder_configs.depth_encoder.component_names

    proprio_components = [
        "base_lin_vel",
        "base_ang_vel",
        "projected_gravity",
        "velocity_commands",
        "joint_pos",
        "joint_vel",
        "actions",
    ]
    return load_parkour_onnx_model(
        model_dir=str(model_dir),
        get_subobs_func=lambda obs: get_subobs_by_components(
            obs,
            depth_components,
            obs_segments,
            temporal=True,
        ),
        depth_shape=obs_segments["depth_image"],
        proprio_slice=slice(
            0,
            get_subobs_size(obs_segments, proprio_components),
        ),
    )


def _export_policy_to_onnx(
    *,
    runner,
    vec_env: InstinctRlVecEnvWrapper,
    task_id: str,
    export_dir: Path,
) -> None:
    export_dir.mkdir(parents=True, exist_ok=True)
    observations, _ = vec_env.get_observations()
    runner.export_as_onnx(obs=observations, export_model_dir=str(export_dir))

    metadata = {
        "task_id": task_id,
        "obs_format": vec_env.get_obs_format(),
        "num_actions": vec_env.num_actions,
        "num_rewards": vec_env.num_rewards,
    }
    metadata_path = export_dir / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[INFO] Exported ONNX artifacts to: {export_dir}")


def _run_headless_rollout(
    env: _ViewerEnvAdapter,
    policy,
    *,
    num_steps: int | None,
) -> None:
    steps = num_steps if num_steps is not None else 300
    observations = env.get_observations()
    for _ in range(steps):
        with torch.no_grad():
            actions = policy(observations)
            observations, _, _, _ = env.step(actions)
        if env.gamepad is not None and env.gamepad.consume_reset_request():
            print("[INFO] Gamepad reset requested; resetting env...")
            observations = env.reset()


def run_play(task_id: str, cfg: PlayConfig) -> None:
    vecenv_cls = load_vecenv_cls(task_id)
    if vecenv_cls is None:
        raise ImportError(
            "InstinctRlVecEnvWrapper is unavailable. Please install runtime deps:\n"
            '  pip install -e "git+https://github.com/mujocolab/mjlab.git#egg=mjlab"\n'
            '  pip install -e "git+https://github.com/project-instinct/instinct_rl.git#egg=instinct_rl"'
        )
    configure_torch_backends()
    viewer_backend = _resolve_viewer_backend(cfg.viewer)
    # Native viewer should use glfw; headless/video paths should use egl.
    if viewer_backend == "native":
        os.environ["MUJOCO_GL"] = "glfw"
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")

    env_cfg = load_env_cfg(task_id, play=True)
    if cfg.no_obs_noise:
        _disable_obs_corruption(env_cfg)
    agent_cfg = load_instinct_rl_cfg(task_id)
    device = _resolve_device(cfg.device)
    checkpoint: Path | None = None

    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if viewer_backend != "native" or not has_display:
        _disable_headless_debug_visualization(env_cfg)

    if cfg.num_envs is not None:
        env_cfg.scene.num_envs = cfg.num_envs
    if cfg.video_height is not None:
        env_cfg.viewer.height = cfg.video_height
    if cfg.video_width is not None:
        env_cfg.viewer.width = cfg.video_width
    if cfg.no_terminations:
        env_cfg.terminations = {}
        print("[INFO] All terminations are disabled for play.")
    if cfg.fast_terrain:
        terrain_cfg = getattr(getattr(env_cfg, "scene", None), "terrain", None)
        if terrain_cfg is not None and getattr(terrain_cfg, "virtual_obstacles", None):
            terrain_cfg.virtual_obstacles = {}
            print("[INFO] --fast-terrain: terrain virtual obstacles disabled (only the penetration reward uses them).")
    if cfg.terrain_seed is not None:
        terrain_cfg = getattr(getattr(env_cfg, "scene", None), "terrain", None)
        generator_cfg = getattr(terrain_cfg, "terrain_generator", None)
        if generator_cfg is None:
            print("[WARNING] --terrain-seed ignored: the task has no terrain generator.")
        else:
            generator_cfg.seed = int(cfg.terrain_seed)
            print(f"[INFO] --terrain-seed: terrain generator seed pinned to {cfg.terrain_seed}.")
    if cfg.terrain_rows is not None:
        terrain_cfg = getattr(getattr(env_cfg, "scene", None), "terrain", None)
        generator_cfg = getattr(terrain_cfg, "terrain_generator", None)
        if generator_cfg is None:
            print("[WARNING] --terrain-rows ignored: the task has no terrain generator.")
        else:
            generator_cfg.num_rows = int(cfg.terrain_rows)
            print(
                f"[INFO] --terrain-rows: {generator_cfg.num_rows} difficulty rows "
                f"(levels 0..{generator_cfg.num_rows - 1})."
            )

    if cfg.use_onnx and not supports_supermimic_play_extras(task_id):
        raise ValueError("`--use-onnx` only supports the SuperMimic parkour / stairs tasks.")
    if cfg.use_onnx and cfg.agent != "trained":
        raise ValueError("`--use-onnx` only supports `--agent trained`.")
    if cfg.foothold_viz and not supports_supermimic_play_extras(task_id):
        raise ValueError(
            "`--foothold-viz` only supports the SuperMimic parkour / stairs tasks: the SSR future-contact "
            "predictor is a SuperMimic head of that task family."
        )

    if cfg.agent == "trained":
        if cfg.no_resume:
            if cfg.export_onnx:
                raise ValueError("`--no-resume` cannot be combined with `--export-onnx`.")
            if not cfg.use_onnx:
                raise ValueError("`--no-resume` with `--agent trained` requires `--use-onnx True`.")
            print("[INFO] No-resume mode is enabled. Skip checkpoint loading and use ONNX policy.")
        else:
            checkpoint = _resolve_checkpoint(task_id, cfg, agent_cfg)
    elif cfg.export_onnx:
        raise ValueError("`--export-onnx` only supports `--agent trained`.")

    env_cls = load_env_cls(task_id)
    env = env_cls(
        cfg=env_cfg,
        device=device,
        render_mode="rgb_array" if cfg.video else None,
    )
    _pin_spawn_terrain(env, cfg)
    if cfg.video:
        video_dir = _resolve_video_dir(
            cfg=cfg,
            task_id=task_id,
            agent_cfg=agent_cfg,
            checkpoint=checkpoint,
        )
        env = VideoRecorder(
            env,
            video_folder=video_dir,
            step_trigger=lambda step: step == 0,
            video_length=cfg.video_length,
            disable_logger=True,
            name_prefix=task_id.replace("/", "_"),
        )
        print(f"[INFO] Recording play video to: {video_dir}")

    vec_env = vecenv_cls(
        env,
        policy_group=agent_cfg.policy_observation_group,
        critic_group=agent_cfg.critic_observation_group,
    )

    viewer_env = _ViewerEnvAdapter(vec_env)

    if cfg.foothold_viz:
        from instinct_mj.rl.supermimic.parkour.foothold_viz import FootholdViz, attach_foothold_visualizer

        state_file = _resolve_foothold_state_file(cfg=cfg, checkpoint=checkpoint)
        print(f"[INFO] Foothold visualization: restoring the SSR predictor from {state_file}")
        viewer_env.foothold_viz = FootholdViz(vec_env.unwrapped, str(state_file), device)
        attach_foothold_visualizer(vec_env.unwrapped, viewer_env.foothold_viz)

    gamepad = None
    if cfg.gamepad:
        from instinct_mj.utils.xbox_controller import XboxController, XboxControllerCfg

        gamepad = XboxController(
            XboxControllerCfg(
                device=cfg.gamepad_device,
                max_lin_x=cfg.gamepad_max_lin_x,
                max_lin_y=cfg.gamepad_max_lin_y,
                max_yaw=cfg.gamepad_max_yaw,
            )
        )
        print(
            f"[INFO] Xbox gamepad teleop enabled ({cfg.gamepad_device}). "
            "Left stick: vx/vy, right stick X: yaw. A = stop, X = reset, B = pause."
        )
        viewer_env.gamepad = gamepad
        _warn_if_gamepad_has_no_effect(vec_env)
    else:
        _warn_if_command_needs_gamepad(vec_env)

    if cfg.agent in {"zero", "random"}:
        policy = _build_dummy_policy(cfg.agent, (vec_env.num_envs, vec_env.num_actions), device)
    else:
        runner = None
        if checkpoint is not None or cfg.export_onnx:
            runner_cls = load_runner_cls(task_id) or OnPolicyRunner
            agent_cfg_dict = agent_cfg.to_dict()
            runner = runner_cls(
                vec_env,
                agent_cfg_dict,
                log_dir=None,
                device=device,
            )

        if checkpoint is not None:
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            runner.load(str(checkpoint))
            print(f"[INFO] Loaded checkpoint: {checkpoint}")

        if cfg.export_onnx:
            if checkpoint is None:
                raise RuntimeError("checkpoint must be provided when export_onnx is enabled.")
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            onnx_output_dir = _resolve_onnx_output_dir(
                cfg=cfg,
                task_id=task_id,
                agent_cfg=agent_cfg,
                checkpoint=checkpoint,
            )
            _export_policy_to_onnx(
                runner=runner,
                vec_env=vec_env,
                task_id=task_id,
                export_dir=onnx_output_dir,
            )

        if cfg.use_onnx:
            onnx_model_dir = _resolve_onnx_model_dir(
                cfg=cfg,
                agent_cfg=agent_cfg,
                checkpoint=checkpoint,
            )
            policy = _build_parkour_onnx_policy(
                vec_env=vec_env,
                agent_cfg=agent_cfg,
                model_dir=onnx_model_dir,
            )
            print(f"[INFO] Loaded ONNX policy from: {onnx_model_dir}")
        else:
            if runner is None:
                raise RuntimeError("Runner is not initialized.")
            policy = runner.get_inference_policy(device=device)

    rollout_steps = _resolve_rollout_steps(cfg)

    if viewer_backend == "native":
        viewer = NativeMujocoViewer(viewer_env, policy)
        _patch_world_free_camera(viewer)
        _force_viewer_realtime_1x(viewer)
        if gamepad is not None:
            gamepad.on_reset = viewer.request_reset
            gamepad.on_toggle_pause = viewer.request_toggle_pause
        viewer.run(num_steps=rollout_steps)
    elif viewer_backend == "viser":
        viewer = ViserPlayViewer(viewer_env, policy)
        _force_viewer_realtime_1x(viewer)
        if gamepad is not None:
            gamepad.on_reset = viewer.request_reset
            gamepad.on_toggle_pause = viewer.request_toggle_pause
        viewer.run(num_steps=rollout_steps)
    elif viewer_backend == "none":
        _run_headless_rollout(
            viewer_env,
            policy,
            num_steps=rollout_steps,
        )
    else:
        raise RuntimeError(f"Unsupported viewer backend: {viewer_backend}")

    viewer_env.close()
    if gamepad is not None:
        gamepad.close()


def main() -> None:
    maybe_print_top_level_help("instinct-play")

    all_tasks = list_tasks()
    chosen_task, remaining_args = tyro.cli(
        tyro.extras.literal_type_from_choices(all_tasks),
        add_help=False,
        return_unknown_args=True,
        config=mjlab.TYRO_FLAGS,
    )

    args = tyro.cli(
        PlayConfig,
        args=remaining_args,
        default=PlayConfig(),
        prog=sys.argv[0] + f" {chosen_task}",
        config=mjlab.TYRO_FLAGS,
    )
    run_play(chosen_task, args)


if __name__ == "__main__":
    main()
