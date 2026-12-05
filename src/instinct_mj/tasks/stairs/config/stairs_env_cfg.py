"""Terrain generator for the ``Instinct-stairs-Teleop-SuperMimic-G1-V0`` task: flat / up-stairs / down-stairs only.

This module replaces the parkour task's ten-column mixed terrain
(``tasks/parkour/config/parkour_env_cfg.py``: perlin rough, square gaps, boxes, mesh boxes, slopes, ...)
with the three terrains the stairs task is allowed to train on:

======  ========================  ===========================================  ==========
column  sub-terrain name           geometry                                     proportion
======  ========================  ===========================================  ==========
0       ``flat``                  perfectly flat plane (no Perlin noise)        0.30
1       ``stairs_up``             *inverted* pyramid stairs, climbs outward     0.35
2       ``stairs_down``           pyramid stairs, descends outward              0.35
======  ========================  ===========================================  ==========

Reference-motion matching (30% / 35% / 35%)
-------------------------------------------
``FiledTerrainGeneratorCfg.curriculum=True`` makes the generator lay out **one column per
sub-terrain** (``num_cols`` is ignored) and distribute environments across those columns *by
proportion* (``_compute_env_origins_curriculum`` in mjlab's ``TerrainEntity``). The proportions above
therefore put 30% of the robots on flat ground, 35% on up-stairs and 35% on down-stairs -- exactly
the split of the AMP reference mixture built by ``scripts/stairs/build_amp_selection.py``
(``flat/up/down = 0.30/0.35/0.35``). The ``resample_motion_by_terrain`` reset event additionally
restricts each robot's reference motion to the group matching *its own* column, so flat clips are
only ever sampled for robots standing on flat ground.

Where "up" and "down" come from
-------------------------------
``perlin_pyramid_stairs_terrain`` writes concentric rings that are highest (or lowest) at the
**centre** platform and continue outward as a staircase; ``height_field_to_mesh`` puts the spawn
origin on that centre platform, and ``PoseVelocityCommand`` places the walking target ~3.7 m
outward (on the flat outer border). The robot therefore always walks *away from the centre* and
crosses the whole flight:

* ``PerlinInvertedPyramidStairsTerrainCfg`` (``inverted=True``, step height negative) -> the
  centre platform is the lowest point and the rings **rise** outward -> **up-stairs**.
* ``PerlinPyramidStairsTerrainCfg`` (``inverted=False``) -> the centre platform is the highest
  point and the rings **fall** outward -> **down-stairs**.

(This is the opposite of what the bare class names suggest, and matches the parkour task's
measured behaviour: ``pyramid_stairs_inv`` climbs, ``pyramid_stairs`` descends.)

Curriculum: easy = the stairs the AMP was captured on, hard = stairs the AMP has never seen
-------------------------------------------------------------------------------------------
Rows are the difficulty axis: row ``i`` of ``num_rows`` maps to
``difficulty = i / (num_rows - 1)`` and the stair generator interpolates

    step_height = step_height_range[0] + difficulty * (step_height_range[1] - step_height_range[0])

The AMP stair clips were measured (base-height plateaus and foot forward kinematics of the 68
``assets/motion_reference/stairs/*.npz`` clips) at a **rise of ~0.13 m and a tread of ~0.18-0.19 m**.

* level 0 (``step_height = 0.10 m``, tread ``0.30 m``) is the easiest, deliberately *gentler* than the
  reference stair (a 0.13 m riser on a 0.18-0.19 m tread) so that a policy can bootstrap alternating
  steps at all;
* higher levels raise the riser up to ``0.20 m`` at a fixed ``0.20 m`` tread (33 deg at level 0 ->
  45 deg at the top), i.e. staircases that do **not** appear anywhere in the AMP data.

Every level keeps the same tread, so what the curriculum changes is purely the stair *steepness*
beyond the reference distribution. The knobs below expose all of that without editing code.
"""

from __future__ import annotations

import copy
import os

from instinct_mj.terrains.flat_patch_sampling_cfg import FlatPatchSamplingCfg
from instinct_mj.terrains.height_field.hf_terrains_cfg import (
    PerlinInvertedPyramidStairsTerrainCfg,
    PerlinPlaneTerrainCfg,
    PerlinPyramidStairsTerrainCfg,
)
from instinct_mj.terrains.terrain_generator_cfg import FiledTerrainGeneratorCfg

# ---------------------------------------------------------------------------
# Knobs (environment variables, recorded in the run's params/env.yaml)
# ---------------------------------------------------------------------------

# Tread depth (the surface the foot stands on). The user's spec: 30 cm, i.e. comfortably deeper than the
# G1 sole (0.206 m) so a foot fits on a tread. (The AMP clips were captured on ~0.18-0.19 m treads; the
# wider tread makes the task learnable and is a deliberate deviation from the reference geometry.)
_STAIR_TREAD = float(os.environ.get("INSTINCT_STAIR_TREAD", "0.30"))

# Risers: 10 difficulty levels from 0.10 m to 0.20 m (== +1.1 cm per level, i.e. the requested
# "+1 cm per level, 10 levels, 10 -> 20 cm").
_STAIR_RISE_MIN = float(os.environ.get("INSTINCT_STAIR_RISE_MIN", "0.10"))
_STAIR_RISE_MAX = float(os.environ.get("INSTINCT_STAIR_RISE_MAX", "0.20"))

# Optional surface roughness on the stairs (m). 0.0 keeps the step faces exactly planar, so level 0
# is geometrically identical to the stair the reference motions were captured on.
_STAIR_NOISE = float(os.environ.get("INSTINCT_STAIR_NOISE", "0.0"))

# Width of the flat platform in the middle of each pyramid (spawn platform / turning area).
_PLATFORM_WIDTH = float(os.environ.get("INSTINCT_STAIR_PLATFORM_WIDTH", "2.5"))

# Targets for ``PoseVelocityCommand``: flat patches on the outer border, 3.7 m outward from the spawn
# platform. This is the same patch layout the parkour task used, so the robot always walks across
# the full flight (up-stairs: centre -> top landing, down-stairs: centre -> bottom landing).
_TARGET_X_RANGE = (3.7, 3.7)
_TARGET_Y_RANGE = (0.0, 0.0)
_TARGET_PATCH_RADII = [0.05, 0.10, 0.15, 0.20]

_WALL_PROB = [0.3, 0.3, 0.3, 0.3]
_WALL_HEIGHT = 5.0
_WALL_THICKNESS = 0.05


def _target_patches() -> dict:
    """Flat-patch layout shared by all three terrains (see ``_TARGET_*`` above)."""
    return {
        "target": FlatPatchSamplingCfg(
            num_patches=50,
            patch_radius=list(_TARGET_PATCH_RADII),
            max_height_diff=0.05,
            x_range=_TARGET_X_RANGE,
            y_range=_TARGET_Y_RANGE,
        ),
    }


def _stairs_noise_cfg() -> PerlinPlaneTerrainCfg | None:
    """Perlin roughness for the step surfaces; ``None`` when the stairs must stay exactly planar."""
    if _STAIR_NOISE <= 0.0:
        return None
    return PerlinPlaneTerrainCfg(
        noise_scale=_STAIR_NOISE,
        noise_frequency=20,
        fractal_octaves=2,
        fractal_lacunarity=2.0,
        fractal_gain=0.25,
        centering=True,
    )


def _stairs_kwargs(proportion: float) -> dict:
    """Everything the two stair columns share except the ``inverted`` flag / class."""
    return {
        "proportion": proportion,
        "step_height_range": (_STAIR_RISE_MIN, _STAIR_RISE_MAX),
        "step_width": _STAIR_TREAD,
        "platform_width": _PLATFORM_WIDTH,
        "border_width": 1.0,
        "wall_prob": _WALL_PROB,
        "wall_height": _WALL_HEIGHT,
        "wall_thickness": _WALL_THICKNESS,
        "perlin_cfg": _stairs_noise_cfg(),
        "flat_patch_sampling": _target_patches(),
    }


STAIRS_TERRAINS_CFG = FiledTerrainGeneratorCfg(
    seed=0,
    size=(8.0, 8.0),
    border_width=3.0,
    num_rows=10,
    # NOTE: ignored by the generator when ``curriculum=True`` (it uses one column per sub-terrain),
    # but ``terrain_out_of_bounds`` reads it to size the map -- keep it equal to len(sub_terrains).
    num_cols=3,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=1.0,
    curriculum=True,
    add_lights=True,
    sub_terrains={
        # ---- flat ----------------------------------------------------------
        # ``noise_scale=[0.0, 0.0]`` is interpolated to exactly 0 for every difficulty, so the ground
        # stays perfectly planar at all curriculum levels: the original parkour clips (30% of the
        # AMP mixture) are only ever trained on flat terrain.
        "flat": PerlinPlaneTerrainCfg(
            proportion=0.30,
            noise_scale=[0.0, 0.0],
            noise_frequency=20,
            fractal_octaves=2,
            fractal_lacunarity=2.0,
            fractal_gain=0.25,
            centering=True,
            border_width=1.0,
            wall_prob=_WALL_PROB,
            wall_height=_WALL_HEIGHT,
            wall_thickness=_WALL_THICKNESS,
            flat_patch_sampling=_target_patches(),
        ),
        # ---- up-stairs -----------------------------------------------------
        # inverted=True: centre platform lowest, rings rise outward -> walking outward climbs.
        "stairs_up": PerlinInvertedPyramidStairsTerrainCfg(**_stairs_kwargs(0.35)),
        # ---- down-stairs ---------------------------------------------------
        # inverted=False: centre platform highest, rings fall outward -> walking outward descends.
        "stairs_down": PerlinPyramidStairsTerrainCfg(**_stairs_kwargs(0.35)),
    },
)

STAIRS_TERRAINS_CFG_PLAY = copy.deepcopy(STAIRS_TERRAINS_CFG)
# Play keeps the SAME difficulty rows as training (levels 0..9) so that a level index means the same
# rise/tread in play and in training -- an earlier version used 4 rows, which silently re-scaled
# every level (a 4-row level 2 was steeper than a 10-row level 2) and made evaluation numbers
# incomparable. Building the extra 10 cells costs a fraction of a second.
# NOTE: walls are kept exactly as in training -- the policy's only visual observation is an 8-frame
# depth stack, and removing the training walls puts the depth input out of distribution.
STAIRS_TERRAINS_CFG_PLAY.num_rows = STAIRS_TERRAINS_CFG.num_rows
STAIRS_TERRAINS_CFG_PLAY.num_cols = len(STAIRS_TERRAINS_CFG.sub_terrains)

# Sub-terrain name -> AMP reference-motion group (``motion_groups`` in the selection yaml).
# Used by ``stairs_mdp.resample_motion_by_terrain`` to pair every robot's reference motion with the
# terrain column it stands on.
COLUMN_TO_MOTION_GROUP = {
    "flat": "flat",
    "stairs_up": "up",
    "stairs_down": "down",
}
