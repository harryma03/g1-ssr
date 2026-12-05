"""Terrain-grouped AMP reference-motion buffer for the stairs task.

The stairs task must train each reference motion only on the terrain it was captured on:

* the original parkour clip (``parkour_motion_without_run_retargetted.npz``) on **flat** ground,
* the 24 up-stairs clips on **up-stairs**,
* the 44 down-stairs clips on **down-stairs**.

Stock ``AmassMotion`` samples one reference motion per environment from a single global
``motion_weights`` vector, so a robot standing on flat ground would still get up-stairs style
references (and vice versa). This subclass keeps that behaviour as the fallback but adds a
**per-environment group constraint**:

1. the selection yaml gains one additive key, ``motion_groups`` (one group name per entry of
   ``selected_files``), which labels each clip with the terrain it belongs to
   (``assets/motion_reference/stairs_amp_selection.yaml``, built by
   ``scripts/stairs/build_amp_selection.py``);
2. ``set_env_motion_group(env_ids, groups)`` records, per environment, which group it may sample
   from (``-1`` = unconstrained);
3. ``_sample_assigned_env_motion_selection`` masks the global weight vector with the environment's
   group and samples within it (``torch.multinomial`` semantics preserved: the weights stay the
   per-file probabilities, they are only restricted to the group and renormalised per row).

The group of an environment is refreshed by the ``resample_motion_by_terrain`` reset event
(``tasks/stairs/mdp/events.py``), which reads the env's terrain column *after* the terrain
curriculum/return sampler has picked it. Without that event the pairing would lag one episode
behind the terrain, because the stock motion-buffer reset runs earlier in the reset sequence
(``scene.reset`` happens before the ``mode="reset"`` events).

Nothing in the shared ``instinct_mj.motion_reference`` / ``instinct_mj.rl`` code is modified: this
module only subclasses ``AmassMotion`` / ``AmassMotionCfg``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import yaml

from instinct_mj.motion_reference.motion_files.amass_motion import AmassMotion

# NOTE: base the stairs motion cfg on the *parkour task's* ``AmassMotionCfg`` subclass, not on the
# generic ``AmassMotionCfgBase``: the parkour subclass carries the task-specific preprocessing
# defaults (``motion_start_from_middle_range=[0.0, 0.9]``, bilinear resampling to the 50 Hz control
# rate, ``ensure_link_below_zero_ground=False``, ``velocity_estimation_method="frontward"``).
# Inheriting them structurally (instead of retyping the values) is what guarantees that this task
# only changes the terrain and the reference mixture -- an earlier version created the buffer from
# the generic base and silently started every episode at the clip head without resampling.
from instinct_mj.tasks.parkour.config.g1.g1_parkour_target_amp_cfg import (
    AmassMotionCfg as ParkourAmassMotionCfg,
)

UNCONSTRAINED = -1
"""Per-env marker: this environment may sample from every reference motion (stock behaviour)."""


class TerrainGroupedAmassMotion(AmassMotion):
    """``AmassMotion`` whose per-env motion sampling can be restricted to one terrain group."""

    # ------------------------------------------------------------------------------------------------
    # loading
    # ------------------------------------------------------------------------------------------------
    def _refresh_motion_file_list(self):
        super()._refresh_motion_file_list()
        self._init_motion_groups()

    def _init_motion_groups(self) -> None:
        """Read ``motion_groups`` from the selection yaml and build the group masks."""
        key = self.cfg.motion_groups_key
        raw_groups: list | None = None
        path = self.cfg.filtered_motion_selection_filepath
        if path is not None:
            with open(path) as f:
                data = yaml.safe_load(f)
            raw_groups = data.get(key)
        if raw_groups is None:
            if self.cfg.require_motion_groups:
                raise ValueError(
                    f"The stairs task needs a {key!r} list in the AMP selection yaml ({path}); "
                    "build it with scripts/stairs/build_amp_selection.py."
                )
            # Degrade gracefully to stock behaviour: every file matches every env.
            self._motion_group_names: list[str] = []
            self._motion_group_ids = torch.full(
                (len(self._all_motion_files),), UNCONSTRAINED, dtype=torch.long, device=self.buffer_device
            )
            self._group_masks = torch.zeros((0, len(self._all_motion_files)), device=self.buffer_device)
            # NOTE: no `_ensure_env_motion_group()` here: `_refresh_motion_file_list` runs inside
            # `__init__`, before the manager assigns this buffer its env range, so `num_assigned_envs`
            # is not available yet. The per-env tensor is created lazily on first use.
            return

        if len(raw_groups) != len(self._all_motion_files):
            raise ValueError(
                f"{key!r} lists {len(raw_groups)} groups but {len(self._all_motion_files)} motion files were loaded "
                f"({path})."
            )
        # Deterministic name -> id mapping (sorted, so it does not depend on the file order).
        self._motion_group_names = sorted({str(g) for g in raw_groups})
        lookup = {name: index for index, name in enumerate(self._motion_group_names)}
        self._motion_group_ids = torch.tensor(
            [lookup[str(g)] for g in raw_groups], dtype=torch.long, device=self.buffer_device
        )
        # (G, F) float mask: row g selects the files of group g.
        group_ids_1d = torch.arange(len(self._motion_group_names), device=self.buffer_device).unsqueeze(1)
        self._group_masks = (self._motion_group_ids.unsqueeze(0) == group_ids_1d).float()
        # NOTE: no `_ensure_env_motion_group()` here, see the branch above.

    def _ensure_env_motion_group(self) -> None:
        if not hasattr(self, "_env_motion_group"):
            self._env_motion_group = torch.full(
                (self.num_assigned_envs,), UNCONSTRAINED, dtype=torch.long, device=self.buffer_device
            )

    # ------------------------------------------------------------------------------------------------
    # public helpers
    # ------------------------------------------------------------------------------------------------
    @property
    def motion_group_names(self) -> list[str]:
        """Group names in the order of their integer ids (empty when the yaml had no groups)."""
        return list(getattr(self, "_motion_group_names", []))

    @property
    def motion_group_ids(self) -> torch.Tensor:
        """(num_files,) group id of every loaded motion file (``-1`` when unlabeled)."""
        return self._motion_group_ids

    @property
    def env_motion_group(self) -> torch.Tensor:
        """(num_assigned_envs,) group id each env may sample from, ``-1`` = unconstrained."""
        self._ensure_env_motion_group()
        return self._env_motion_group

    def group_index(self, name: str) -> int:
        """Integer id of a group name; ``-1`` when the group does not exist in the selection table."""
        names = self.motion_group_names
        return names.index(str(name)) if str(name) in names else UNCONSTRAINED

    def set_env_motion_group(
        self,
        env_ids: Sequence[int] | torch.Tensor | None,
        groups: Sequence[int] | torch.Tensor,
    ) -> None:
        """Restrict the reference motions of ``env_ids`` to the given groups (``-1`` = no restriction).

        Only the *next* sampling call is affected: the motion itself is re-sampled by
        ``MotionReferenceManager.reset``, which the caller must trigger afterwards.
        """
        self._ensure_env_motion_group()
        assigned_ids = self.env_ids_to_assigned_ids(env_ids).to(self.buffer_device)
        groups_t = torch.as_tensor(groups, dtype=torch.long, device=self.buffer_device).reshape(-1)
        if groups_t.numel() != assigned_ids.numel():
            raise ValueError(f"got {groups_t.numel()} groups for {assigned_ids.numel()} environments")
        self._env_motion_group[assigned_ids] = groups_t

    def clear_env_motion_group(self) -> None:
        """Drop all per-env restrictions (back to the global ``motion_weights`` distribution)."""
        self._ensure_env_motion_group()
        self._env_motion_group.fill_(UNCONSTRAINED)

    # ------------------------------------------------------------------------------------------------
    # sampling
    # ------------------------------------------------------------------------------------------------
    def _sample_assigned_env_motion_selection(self, assigned_ids: Sequence[int] | torch.Tensor) -> None:
        """One motion per env, restricted to that env's group when it has one."""
        if len(assigned_ids) == 0:
            return
        self._ensure_env_motion_group()
        assigned_ids = torch.as_tensor(assigned_ids, dtype=torch.long, device=self.buffer_device)
        weights = self._motion_weights.to(self.buffer_device)  # (F,) global per-file probabilities
        env_groups = self._env_motion_group[assigned_ids]  # (M,)
        constrained = env_groups >= 0

        probs = weights.unsqueeze(0).expand(len(assigned_ids), -1)
        if self._group_masks.numel() > 0 and bool(constrained.any()):
            # (M, F): the global vector, zeroed outside the env's group.
            masked = self._group_masks[env_groups.clamp(min=0)] * weights.unsqueeze(0)
            # A group whose every file is weighted 0 must not sample from an all-zero row: fall back
            # to the global distribution for those rows.
            empty = masked.sum(-1) <= 0.0
            masked = torch.where(empty.unsqueeze(-1), weights.unsqueeze(0), masked)
            probs = torch.where(constrained.unsqueeze(-1), masked, probs)
        probs = probs / probs.sum(-1, keepdim=True).clamp(min=1e-12)

        # Inverse-CDF sample (``torch.multinomial`` is not batched; this is the same distribution).
        cdf = probs.cumsum(-1)
        u = torch.rand(len(assigned_ids), device=self.buffer_device) * cdf[:, -1]
        idx = (cdf < u.unsqueeze(-1)).sum(-1).clamp(max=probs.shape[-1] - 1)
        self._assigned_env_motion_selection[assigned_ids] = idx.to(self._assigned_env_motion_selection.dtype)


@dataclass(kw_only=True)
class TerrainGroupedAmassMotionCfg(ParkourAmassMotionCfg):
    """The parkour motion cfg (same preprocessing) plus the yaml key that labels each file's group."""

    class_type: type = TerrainGroupedAmassMotion

    motion_groups_key: str = "motion_groups"
    """Key of the selection yaml holding one group name per ``selected_files`` entry.

    The stock reader ignores unknown keys, so the same yaml stays usable by plain ``AmassMotion``."""

    require_motion_groups: bool = True
    """Raise when the selection yaml carries no ``motion_groups`` (guards against silently training
    with unpaired references)."""
