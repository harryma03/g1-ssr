"""MDP pieces that are specific to the stairs task.

Only three things live here, because everything else (rewards, terminations, observations, commands,
events) is inherited from the parkour task so that the two tasks stay one-to-one comparable:

* :mod:`.motion_group` -- the terrain-grouped AMP reference buffer;
* :mod:`.events` -- startup terrain quota + the reset event that pairs a robot's reference motion
  with its terrain column (and keeps the per-terrain command ranges in sync);
* :mod:`.curriculums` -- terrain-level promotion that requires actual travel, not just velocity
  tracking.
"""

from instinct_mj.tasks.stairs.mdp.curriculums import terrain_levels_by_travel  # noqa: F401
from instinct_mj.tasks.stairs.mdp.events import (  # noqa: F401
    assign_terrain_quota,
    column_motion_groups,
    column_sub_terrain_indices,
    proportional_counts,
    record_stair_start_z,
    refresh_command_ranges,
    resample_motion_by_terrain,
)
from instinct_mj.tasks.stairs.mdp.motion_group import (  # noqa: F401
    TerrainGroupedAmassMotion,
    TerrainGroupedAmassMotionCfg,
    UNCONSTRAINED,
)
from instinct_mj.tasks.stairs.mdp.rewards_ppo import (  # noqa: F401
    alternation_penalty,
    arm_amplitude_penalty,
    arm_swing_penalty,
    arm_symmetry_penalty,
    climb_progress,
    feet_clearance_bonus,
    feet_spacing,
    foot_alternation_bonus,
    feet_stride_bonus,
    flight_penalty,
    dont_wait_climb_aware,
    foot_heading_penalty,
    hover_penalty,
    lateral_velocity_penalty,
    stand_hop_penalty,
    stand_still_penalty,
    stagger_bonus,
    stride_symmetry_penalty,
    valid_step_bonus,
    leg_symmetry_penalty,
    foot_center_lateral,
    foot_edge_penalty,
    foothold_support,
    soft_landing_stairs,
    swing_clearance,
)
