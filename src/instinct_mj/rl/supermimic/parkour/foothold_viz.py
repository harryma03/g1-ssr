"""Play-time visualization of the SSR foothold predictor (a training-only head).

``ParkourSuperMimicRunner`` writes the future-contact predictor to
``supermimic_state_<it>.pt`` (the ``foothold`` entry) and never to the deployable
``model_*.pt`` / ONNX. Play therefore rebuilds the SuperMimic analytic MDP at the run's
heightmap resolution, restores the predictor from that sidecar and evaluates it once per
control step on the live state. Drawn for both feet:

- the predicted sole center of the next sustained contact, in the frame of the training
  target (first future contact of a swinging foot, predicted in the source root's
  gravity-aligned yaw frame, see ``foothold.FootholdGuidance.sample``);
- the sole footprint there, colored by the imagined support (green = supported, red =
  unsupported): SSR Eq. 2 evaluated at the 2D Gauss-Hermite nodes of the predicted mean
  and standard deviation, i.e. exactly the term that gates the training reward;
- the 2-sigma uncertainty of the predicted position;
- for a swinging foot, an arrow from the current sole center to the prediction.

Nothing here is an input of the policy: the prediction only reads the simulator state, the
action history and the velocity command the policy observes, so play behavior is unchanged.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch

from ..rotations import mv, yaw_mat
from .config import ParkourSuperMimicRunnerCfg
from .foothold import FootholdGuidance
from .mdp import build_parkour_mdp
from .sim import ParkourSimReader

FOOT_NAMES = ("left", "right")
"""Foot order of ``SoleSupport`` / ``FootholdGuidance.soles`` (kinematics bodies 1:3)."""

FOOT_COLORS = ((1.0, 0.55, 0.1), (0.1, 0.75, 1.0))
"""Marker color of the left (orange) and right (cyan) foot."""

LIFT = 0.005
"""Offset [m] of the drawings above the terrain to avoid z-fighting."""


def landing_points(S, mu):
    """World sole centers of the predictions: source root position + yaw rotation of ``mu``.

    ``mu`` are the predictor's means in the source root's yaw frame (the frame of the
    supervised target, ``foothold.local_xy``), so this is the exact inverse of that
    conversion. ``S`` is the state the prediction was made from, ``mu`` is ``(B, 2, 2)``
    (envs, feet, xy) and the result is ``(B, 2, 2)`` in the world xy plane.
    """
    return S[0][:, None, :2] + mv(yaw_mat(S[1])[..., :2, :2][:, None], mu)


class FootholdViz:
    """Owns the restored predictor, the play-time inference and the debug drawing.

    Construction is the expensive part (the global terrain heightmap is built or loaded
    from the cache), so build one instance per play process and feed it every control
    step through :meth:`update`.
    """

    def __init__(self, env, state_file, device: str, cfg: dict | None = None):
        """Restore the predictor of the sidecar ``state_file`` for the live (unwrapped) env.

        Args:
          env: Unwrapped parkour env (``InstinctRlEnv``), the same task the run was
            trained with.
          state_file: ``supermimic_state_<it>.pt`` of the run; its ``cfg`` entry supplies
            the training hyperparameters (heightmap resolution, sole rectangle, ...).
          device: Torch device of the predictor.
          cfg: Optional overrides of the sidecar / default hyperparameters.
        """
        self.env, self.device = env, device
        state = torch.load(state_file, map_location=device, weights_only=False)
        if not isinstance(state, dict) or state.get("foothold") is None:
            raise ValueError(
                f"{state_file} has no `foothold` entry.\n"
                "  The predictor is saved only by SuperMimic training runs started with\n"
                "  `--agent.foothold-enabled True`; older runs and plain PPO runs have none."
            )
        self.cfg = {**dataclasses.asdict(ParkourSuperMimicRunnerCfg()), **(state.get("cfg") or {}), **(cfg or {})}
        resolution = float(self.cfg["heightmap_resolution"])
        patch_resolution = float(self.cfg["foothold_patch_resolution"])
        if resolution > patch_resolution + 1e-8:
            print(
                f"[WARNING] The predictor was trained with a {resolution} m heightmap, which is coarser than the "
                f"{patch_resolution} m sole patch; rebuilding the scan at {patch_resolution} m, so its height-scan "
                "input differs from training.",
                flush=True,
            )
            resolution = patch_resolution
        print(
            f"[INFO] Building the SuperMimic heightmap at {resolution} m for the foothold visualization "
            "(cached after the first launch)...",
            flush=True,
        )
        _, _, self.mdp = build_parkour_mdp(env, resolution, self.cfg["heightmap_cache_dir"], device, self.cfg)
        # Predictors trained before the per-foot maps existed have a smaller input: fall back to the
        # v1 features instead of refusing to draw, so old runs stay inspectable.
        sidecar_dim = int(state["foothold"]["model"]["norm.mean"].numel())
        if sidecar_dim != FootholdGuidance.feature_dim(self.cfg, self.mdp):
            self.cfg["foothold_foot_patch"], self.cfg["foothold_foot_velocity"] = False, False
            if sidecar_dim != FootholdGuidance.feature_dim(self.cfg, self.mdp):
                raise ValueError(
                    f"The sidecar predictor expects {sidecar_dim} inputs, this build produces "
                    f"{FootholdGuidance.feature_dim(self.cfg, self.mdp)} (even without the per-foot maps).\n"
                    "  The checkpoint predates a change of the height-scan / command layout."
                )
            print(
                "[INFO] This sidecar predictor predates the per-foot 2.5 cm terrain maps; visualizing it with the "
                "previous (v1) input.",
                flush=True,
            )
        self.guidance = FootholdGuidance(self.mdp, self.cfg, device)
        self.guidance.load_state_dict(state["foothold"])
        self.guidance.model.eval()
        self.reader = ParkourSimReader(env)
        self.command_name = self._find_command_term(env)
        self.patch = (float(self.cfg["foothold_patch_length"]), float(self.cfg["foothold_patch_width"]))
        self.prediction: dict[str, np.ndarray] | None = None
        self._reported = False
        print(
            f"[INFO] Foothold predictor restored ({self.guidance.updates} training updates, input "
            f"{self.guidance.model.net[0].in_features} dims). Left = orange, right = cyan; bright = swinging, "
            "faint = stance; footprint green = supported, red = unsupported; disc = 2 sigma. "
            "Press R in the native viewer to toggle all debug geometry.",
            flush=True,
        )

    @staticmethod
    def _find_command_term(env) -> str | None:
        """Name of the velocity command term (``base_velocity``), whose ``vel_command_b`` the policy observes."""
        manager = getattr(env, "command_manager", None)
        for name in getattr(manager, "active_terms", ()) or ():
            term = manager.get_term(name)
            if term is not None and hasattr(term, "vel_command_b"):
                return name
        return None

    def _velocity_command(self, num_envs: int) -> torch.Tensor:
        """(N, 3) body-frame velocity command the policy currently observes (zeros if the task has none)."""
        term = None if self.command_name is None else self.env.command_manager.get_term(self.command_name)
        if term is None:
            return torch.zeros(num_envs, 3, device=self.device)
        return term.vel_command_b

    @torch.no_grad()
    def update(self, actions) -> None:
        """Predict from the current (pre-step) state; call once per control step.

        The inputs follow ``ParkourSuperMimicRunner.collect``: the state ``S`` and the feet
        timers read before the step, ``actions`` the action applied by this step and the
        previous action from the action manager. The velocity command is the one in the
        command buffer, i.e. the vector the policy observes: for the teleop task that is
        the ramped stick command, whereas the training task derives the same vector from
        its pose target (``ParkourMDP.velocity_command``).
        """
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.float32)
        S = self.reader.state()
        timers = self.reader.feet_timers()
        features = self.guidance.features(
            S, actions, self.reader.last_action(), None, timers, velocity=self._velocity_command(actions.shape[0])
        )
        expected = self.guidance.model.net[0].in_features
        if features.shape[-1] != expected:
            raise RuntimeError(
                f"Foothold features have {features.shape[-1]} dims, the restored predictor expects {expected}.\n"
                "  The predictor was trained with another height-scan (heightmap_resolution) or command layout."
            )
        mu, sigma = self.guidance.model(features)
        xy = landing_points(S, mu)
        z = self.mdp.scanner.ground_height(xy)
        feet, foot_R = self.guidance.soles(S)
        support = 1 - self.guidance.support.expected_deficiency(xy, sigma, foot_R)
        self.prediction = {
            "points": torch.cat((xy, z[..., None]), -1).double().cpu().numpy(),
            "sigma": sigma.double().cpu().numpy(),
            "support": support.float().cpu().numpy(),
            "feet": feet.double().cpu().numpy(),
            "yaw": yaw_mat(foot_R).double().cpu().numpy(),
            "swing": (timers[:, :2] > 0).cpu().numpy(),
        }
        if not self._reported:
            p, i = self.prediction, 0
            print(
                "[INFO] First foothold prediction: "
                + ", ".join(
                    f"{FOOT_NAMES[foot]} {np.round(p['points'][i, foot], 3)} "
                    f"(sigma {p['sigma'][i, foot]:.3f} m, support {p['support'][i, foot]:.2f})"
                    for foot in range(2)
                ),
                flush=True,
            )
            self._reported = True

    def clear(self) -> None:
        """Drop the prediction (an env reset invalidates it)."""
        self.prediction = None

    def debug_vis(self, visualizer) -> None:
        """Draw the last prediction; called from ``env.update_visualizers`` by both viewers."""
        prediction = self.prediction
        if prediction is None:
            return
        for env_idx in visualizer.get_env_indices(prediction["points"].shape[0]):
            for foot in range(2):
                self._draw_foot(visualizer, prediction, env_idx, foot)

    def _draw_foot(self, visualizer, prediction: dict[str, np.ndarray], env_idx: int, foot: int) -> None:
        point = prediction["points"][env_idx, foot]
        sigma = float(prediction["sigma"][env_idx, foot])
        support = float(np.clip(prediction["support"][env_idx, foot], 0.0, 1.0))
        swing = bool(prediction["swing"][env_idx, foot])
        trace = 1.0 if swing else 0.3
        color = FOOT_COLORS[foot]
        label = f"foothold_{FOOT_NAMES[foot]}_{env_idx}"
        center = point + np.array([0.0, 0.0, LIFT])
        # Imagined sole support at the predicted contact (SSR Eq. 2): green good, red unsupported.
        visualizer.add_box(
            center=center,
            size=np.array([self.patch[0] / 2, self.patch[1] / 2, 0.004]),
            mat=prediction["yaw"][env_idx, foot],
            color=(1.0 - support, 0.25 + 0.75 * support, 0.1, 0.85 * trace),
            label=label,
        )
        visualizer.add_ellipsoid(
            center=center + np.array([0.0, 0.0, 0.004]),
            size=np.array([2 * sigma, 2 * sigma, 0.003]),
            mat=np.eye(3),
            color=(color[0], color[1], color[2], 0.15 * trace),
            label=label + "_2sigma",
        )
        visualizer.add_sphere(
            center=center + np.array([0.0, 0.0, 0.10]),
            radius=0.012,
            color=(color[0], color[1], color[2], trace),
            label=label + "_marker",
        )
        if swing:
            visualizer.add_arrow(
                start=prediction["feet"][env_idx, foot] + np.array([0.0, 0.0, 0.04]),
                end=point,
                color=(color[0], color[1], color[2], 0.5),
                width=0.008,
                label=label + "_arrow",
            )


class FootholdVizAdapter:
    """``env.manager_visualizers`` entry: ``ManagerBasedRlEnv.update_visualizers`` calls ``debug_vis``."""

    def __init__(self, viz: FootholdViz):
        self.viz = viz

    def debug_vis(self, visualizer) -> None:
        self.viz.debug_vis(visualizer)


def attach_foothold_visualizer(env, viz: FootholdViz) -> None:
    """Register the drawing on the unwrapped env (the native and the viser viewers both call it)."""
    visualizers = getattr(env, "manager_visualizers", None)
    if visualizers is None:
        raise AttributeError("the env has no `manager_visualizers`; cannot attach the foothold visualization")
    visualizers["foothold_predictor"] = FootholdVizAdapter(viz)
