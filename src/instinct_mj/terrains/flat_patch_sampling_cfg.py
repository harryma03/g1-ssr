from __future__ import annotations

from dataclasses import dataclass

from mjlab.terrains import FlatPatchSamplingCfg as MjlabFlatPatchSamplingCfg


@dataclass
class FlatPatchSamplingCfg(MjlabFlatPatchSamplingCfg):
    """InstinctLab-compatible flat-patch sampling config.

    mjlab core declares ``patch_radius`` as a single ``float``, while InstinctLab
    semantics (kept by :class:`FiledTerrainGenerator`) allow a list of radii so
    that patches can be validated for several footprint sizes at once. InstinctMJ
    already normalizes list-style radii to their maximum before handing the config
    to mjlab's terrain generator, so only the *type annotation* needs to be
    widened here: without it, CLI schema builders (``tyro``) reject the list
    defaults and ``instinct-train`` fails with
    ``Default value [0.05, ...] with type list does not match type <class 'float'>``.
    """

    patch_radius: float | list[float] = 0.5
    """Radius of the flat-patch footprint in meters, or a list of radii to
    validate the same patch against multiple footprint sizes."""
