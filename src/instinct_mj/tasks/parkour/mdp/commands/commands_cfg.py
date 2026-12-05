from dataclasses import MISSING, dataclass

from instinct_mj.managers import CommandTermCfg

from .pose_velocity_command import PoseVelocityCommand
from .teleop_velocity_command import TeleopVelocityCommand


@dataclass(kw_only=True)
class PoseVelocityCommandCfg(CommandTermCfg):
    """Configuration for the position command generator."""

    class_type: type = PoseVelocityCommand

    entity_name: str = MISSING
    """Name of the entity in the environment for which commands are generated."""

    velocity_control_stiffness: float = 1.0
    """Scale factor to convert the position error to linear velocity command. Defaults to 1.0."""

    heading_control_stiffness: float = 1.0
    """Scale factor to convert the heading error to angular velocity command. Defaults to 1.0."""

    only_positive_lin_vel_x: bool = False
    """Whether to only sample positive linear x velocity commands. Defaults to False."""

    # ---- paper-style terrain-traversal command (A.2 of 2605.30770) -------------------------------
    world_forward_groups: tuple[int, ...] = ()
    """Terrain sampling groups driven by the paper's law: traverse along a sampled target heading and
    project that world-frame forward velocity into the base frame (so a yaw error immediately produces
    a lateral command component), with the yaw-rate command taken from the heading error. Groups not
    listed keep the pose-target law (needed for the flat column's backward command)."""

    heading_range_deg: tuple[float, float] = (30.0, 30.0)
    """Target-heading sample range in degrees (paper: stairs -30..30)."""

    heading_control_stiffness: float = 2.0
    """Gain from heading error to the yaw-rate command."""

    command_ramp_steps: int = 0
    """Environment steps over which the sampled speed band is scaled up from ``command_ramp_start_scale``
    to 1.0. 0 disables the curriculum (the band is used as configured)."""

    command_ramp_start_scale: float = 1.0
    """Initial multiplier on the sampled linear-x speed band (e.g. 0.5 = half speed at step 0)."""

    @dataclass(kw_only=True)
    class Ranges:
        """Uniform distribution ranges for the velocity commands."""

        lin_vel_x: tuple[float, float] = MISSING
        """Range for the linear-x velocity command (in m/s)."""

        lin_vel_y: tuple[float, float] = MISSING
        """Range for the linear-y velocity command (in m/s)."""

        ang_vel_z: tuple[float, float] = MISSING
        """Range for the angular-z velocity command (in rad/s)."""

    ranges: Ranges = MISSING
    """Distribution ranges for the velocity commands. Only used in random_velocity_terrains."""

    random_velocity_terrain: list[str] = None
    """List of terrain types for which the velocity commands should be randomized."""

    velocity_ranges: dict = None
    """Dictionary containing velocity ranges for different terrains. If not None, the velocity ranges will be set based on the terrain type."""

    lin_vel_threshold: float = 0.15
    """Minimal threshold for the linear velocity command (in m/s)."""

    ang_vel_threshold: float = 0.15
    """Minimal threshold for the angular velocity command (in rad/s)."""

    lin_vel_metrics_std: float = 0.5
    """Standard deviation for the linear velocity metrics."""

    ang_vel_metrics_std: float = 0.5
    """Standard deviation for the angular velocity metrics."""

    rel_standing_envs: float = 0.0
    """The sampled probability of environments that should be standing still. Defaults to 0.0."""

    target_dis_threshold: float = 0.2
    """The distance threshold to the target position below which the command is set to zero. Defaults to 0.2."""

    patch_vis: bool = False
    """Whether to visualize all flat patches (can be expensive with many patches)."""

    def build(self, env):
        return self.class_type(self, env)


@dataclass(kw_only=True)
class TeleopVelocityCommandCfg(PoseVelocityCommandCfg):
    """Configuration for the gamepad teleop velocity command.

    Same 3-dim body-frame ``(vx, vy, yaw_rate)`` output as
    :class:`PoseVelocityCommandCfg`, but the command is published by a human
    operator (:class:`TeleopVelocityCommand`) instead of steering towards a sampled
    target point. ``ranges`` doubles as the clamp applied to the sticks, so the
    operator can never command something outside the range the policy was trained
    on; widen it deliberately (e.g. ``lin_vel_y=(-0.4, 0.4)``) if you want to test
    out-of-distribution strafing.
    """

    class_type: type = TeleopVelocityCommand
    allow_backward: bool = False

    stand_deadband: float = 0.05
    """Stick magnitudes below this (m/s for linear, rad/s for yaw) publish zero.

    Keeps a noisy resting stick from producing a slow "creep" command.
    """

    min_lin_x: float = 0.45
    """Forward-speed floor applied once the left stick leaves the deadband (m/s).

    Training only sampled ``lin_vel_x`` in ``0.45 .. 1.0`` m/s, so a partially pushed
    stick (e.g. 0.1 m/s) is out of distribution and makes the policy stumble. With the
    default, any non-zero forward stick walks at least 0.45 m/s and scales up to
    ``ranges.lin_vel_x[1]``. Set to 0.0 to map the stick linearly.
    """

    max_lin_accel: float | None = 3.0
    """Slew-rate limit of the planar command in m/s^2 (``None`` follows the sticks
    instantly, which is further from the smooth target-tracking training commands)."""

    max_ang_accel: float | None = 6.0
    """Slew-rate limit of the yaw-rate command in rad/s^2 (``None`` = instant)."""
