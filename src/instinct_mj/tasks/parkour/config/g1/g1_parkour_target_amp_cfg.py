"""G1 parkour AMP task config factories.

Config is built via factory functions that return a fully-built
``G1ParkourAmpEnvCfg``.
"""

from __future__ import annotations

import copy
import math
import os
from dataclasses import dataclass, field

import mujoco
import mujoco_warp as mjw
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    SceneEntityCfg,
    TerminationTermCfg,
)
from mjlab.scene import SceneCfg
from mjlab.sensor import (
    ContactMatch,
    ContactSensorCfg,
    GridPatternCfg,
    ObjRef,
    PinholeCameraPatternCfg,
    RayCastSensorCfg,
)
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg
from mjlab.utils.noise import UniformNoiseCfg
from mjlab.viewer.viewer_config import ViewerConfig
import mjlab.envs.mdp as mdp

import instinct_mj.envs.mdp as envs_mdp
import instinct_mj.tasks.parkour.mdp as parkour_mdp
from instinct_mj.assets.unitree_g1 import (
    G1_29DOF_JOINT_VELOCITY_LIMITS,
    G1_MJCF_PATH,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping,
    G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf,
    beyondmimic_action_scale,
    beyondmimic_g1_29dof_delayed_actuator_cfgs,
)
from instinct_mj.envs.manager_based_rl_env_cfg import InstinctRlEnvCfg
from instinct_mj.managers import MultiRewardCfg
from instinct_mj.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg as AmassMotionCfgBase
from instinct_mj.motion_reference.motion_reference_cfg import MotionReferenceManagerCfg
from instinct_mj.motion_reference.utils import motion_interpolate_bilinear
from instinct_mj.sensors.noisy_camera import NoisyGroupedRayCasterCameraCfg
from instinct_mj.sensors.volume_points import Grid3dPointsGeneratorCfg, VolumePointsCfg
from instinct_mj.tasks.parkour.config.parkour_env_cfg import (
    ROUGH_TERRAINS_CFG,
    ROUGH_TERRAINS_CFG_PLAY,
    _edit_parkour_scene_spec,
)
from instinct_mj.tasks.parkour.mdp.commands import PoseVelocityCommandCfg
from instinct_mj.terrains.terrain_importer_cfg import TerrainImporterCfg as InstinctTerrainImporterCfg
from instinct_mj.terrains.virtual_obstacle.edge_cylinder_cfg import GreedyconcatEdgeCylinderCfg
from instinct_mj.utils.noise import (
    CropAndResizeCfg,
    DepthArtifactNoiseCfg,
    DepthContourNoiseCfg,
    DepthNormalizationCfg,
    GaussianBlurNoiseCfg,
    LatencyNoiseCfg,
    RangeBasedGaussianNoiseCfg,
    SensorDeadNoiseCfg,
    StereoTooCloseNoiseCfg,
)

__file_dir__ = os.path.dirname(os.path.realpath(__file__))
# NOTE: parkour motion-reference dataset root (retargeted AMASS clips + the selection yaml).
# Resolution order, so that a fresh `git clone` works on another machine without editing code:
#   1) $INSTINCT_MOTION_DIR                    (recommended on a new machine)
#   2) <repo>/assets/motion_reference          (drop the two files here)
#   3) /home/aimech/Datasets                   (the author's local location)
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))))
_PARKOUR_DATASET_DIR = (
    os.environ.get("INSTINCT_MOTION_DIR")
    or os.path.join(_REPO_ROOT, "assets", "motion_reference")
)
if not os.path.isdir(_PARKOUR_DATASET_DIR) and os.path.isdir(os.path.expanduser("/home/aimech/Datasets")):
    _PARKOUR_DATASET_DIR = os.path.expanduser("/home/aimech/Datasets")

# ---------------------------------------------------------------------------
# Motion reference configs
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class AmassMotionCfg(AmassMotionCfgBase):
    """Parkour AMASS motion buffer config."""

    # NOTE: Motion files are resolved from `_PARKOUR_DATASET_DIR`.
    path: str = _PARKOUR_DATASET_DIR
    retargetting_func: object | None = None
    # NOTE: If your filtered motion list uses another filename or location, update it here.
    filtered_motion_selection_filepath: str | None = os.path.join(
        _PARKOUR_DATASET_DIR, "parkour_motion_without_run.yaml"
    )
    motion_start_from_middle_range: list[float] = field(default_factory=lambda: [0.0, 0.9])
    motion_start_height_offset: float = 0.0
    ensure_link_below_zero_ground: bool = False
    buffer_device: str = "output_device"
    motion_interpolate_func: object = field(default_factory=lambda: motion_interpolate_bilinear)
    velocity_estimation_method: str = "frontward"


motion_reference_cfg = MotionReferenceManagerCfg(
    name="motion_reference",
    entity_name="robot",
    robot_model_path=G1_MJCF_PATH,
    link_of_interests=[
        "pelvis",
        "torso_link",
        "left_shoulder_roll_link",
        "right_shoulder_roll_link",
        "left_elbow_link",
        "right_elbow_link",
        "left_wrist_yaw_link",
        "right_wrist_yaw_link",
        "left_hip_roll_link",
        "right_hip_roll_link",
        "left_knee_link",
        "right_knee_link",
        "left_ankle_roll_link",
        "right_ankle_roll_link",
    ],
    symmetric_augmentation_link_mapping=[0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12],
    symmetric_augmentation_joint_mapping=list(G1_29Dof_TorsoBase_symmetric_augmentation_joint_mapping),
    symmetric_augmentation_joint_reverse_buf=list(G1_29Dof_TorsoBase_symmetric_augmentation_joint_reverse_buf),
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=10,
    motion_buffers={"run_walk": AmassMotionCfg()},
    mp_split_method="Even",
)
# ---------------------------------------------------------------------------
# Shoe spec factory
# ---------------------------------------------------------------------------


def _parkour_g1_with_shoe_spec() -> mujoco.MjSpec:
    """Build MjSpec for the G1 robot with shoe mesh."""
    spec = mujoco.MjSpec.from_file(
        os.path.abspath(f"{__file_dir__}/../../mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml")
    )
    # Remove embedded per-robot lights to avoid localized over-bright spots.
    for body in spec.bodies:
        for light in tuple(body.lights):
            spec.delete(light)
    return spec


def _parkour_g1_barefoot_spec() -> mujoco.MjSpec:
    """Shoe MJCF with the foot collision geoms reverted to the bare sole.

    Why not the stock bare asset: its joints come out in a *different order* (hip first) than the shoe
    model (waist first), so a trained checkpoint cannot be transferred index-wise. Deriving the bare
    foot from the **same** MJCF keeps the joint order identical while moving the sole back up 2.3 cm
    (-0.048 -> -0.025), so switching geometry does NOT require retraining from scratch.
    """
    spec = mujoco.MjSpec.from_file(
        os.path.abspath(f"{__file_dir__}/../../mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml")
    )
    for body in spec.bodies:
        for light in tuple(body.lights):
            spec.delete(light)
    for geom in spec.geoms:
        name = geom.name or ""
        if name.endswith("_foot_collision") or "_foot" in name and name.endswith("_collision"):
            geom.pos[2] = -0.025            # bare sole (shoe used -0.048)
            geom.priority = 0
            geom.friction = [0.6, 0.005, 0.0001]
    return spec


# ---------------------------------------------------------------------------
# G1-specific actuator setup
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Base parkour env builder
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class G1ParkourSceneCfg(SceneCfg):
    """Scene configuration for the G1 Parkour task."""


@dataclass(kw_only=True)
class G1ParkourAmpEnvCfg(InstinctRlEnvCfg):
    """Dictionary-manager environment configuration for G1 Parkour AMP."""

    scene: G1ParkourSceneCfg = field(default_factory=G1ParkourSceneCfg)
    decimation: int = 4
    observations: dict = field(default_factory=dict)
    actions: dict = field(default_factory=dict)
    rewards: dict = field(default_factory=lambda: MultiRewardCfg({"rewards": {}}))
    terminations: dict = field(default_factory=dict)
    commands: dict = field(default_factory=dict)
    events: dict = field(default_factory=dict)
    curriculum: dict = field(default_factory=dict)
    monitors: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        # All managers are already dicts, no conversion needed!
        pass


def instinct_g1_parkour_amp_env_cfg(
    *,
    play: bool = False,
    shoe: bool = True,
) -> G1ParkourAmpEnvCfg:
    """Build the base G1 parkour AMP environment configuration.

    Args:
      play: If True, apply play-mode overrides (fewer envs, relaxed
        termination, etc.).
      shoe: If True, apply shoe-specific adjustments (default is True).

    Returns:
      A ``G1ParkourAmpEnvCfg`` instance with parkour settings applied.
    """
    tracking_cfg = unitree_g1_flat_tracking_env_cfg(play=play, has_state_estimation=True)
    tracking_scene = tracking_cfg.scene
    cfg = G1ParkourAmpEnvCfg(
        decimation=tracking_cfg.decimation,
        scene=G1ParkourSceneCfg(
            num_envs=tracking_scene.num_envs,
            env_spacing=tracking_scene.env_spacing,
            terrain=tracking_scene.terrain,
            entities=tracking_scene.entities,
            sensors=tracking_scene.sensors,
            extent=tracking_scene.extent,
            spec_fn=tracking_scene.spec_fn,
        ),
        observations=tracking_cfg.observations,
        actions=tracking_cfg.actions,
        events=tracking_cfg.events,
        seed=tracking_cfg.seed,
        sim=tracking_cfg.sim,
        viewer=tracking_cfg.viewer,
        episode_length_s=tracking_cfg.episode_length_s,
        rewards=MultiRewardCfg({"rewards": tracking_cfg.rewards}),
        terminations=tracking_cfg.terminations,
        commands=tracking_cfg.commands,
        curriculum=tracking_cfg.curriculum,
        metrics=tracking_cfg.metrics,
        recorders=tracking_cfg.recorders,
        is_finite_horizon=tracking_cfg.is_finite_horizon,
        auto_reset=tracking_cfg.auto_reset,
        scale_rewards_by_dt=tracking_cfg.scale_rewards_by_dt,
        monitors={},
    )
    cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
    cfg.viewer.entity_name = None
    cfg.viewer.body_name = None
    cfg.scene.entities["robot"].init_state.pos = (0.0, 0.0, 0.9)

    # Basic settings
    cfg.scene.num_envs = 2048
    cfg.scene.env_spacing = 2.5
    cfg.episode_length_s = 20.0
    cfg.sim.nconmax = 128
    cfg.sim.njmax = 700
    cfg.sim.contact_sensor_maxmatch = 128
    cfg.sim.mujoco.iterations = 10
    cfg.sim.mujoco.ls_iterations = 20
    cfg.sim.mujoco.ccd_iterations = 128
    # Silence the benign "solver iterations limit reached" warnings (spam every
    # step while envs drop onto the terrain / during hard landings), but keep
    # the real overflow warnings (NARROWPHASE, CCD, HFIELD, ...) enabled.
    cfg.sim.mujoco.warn_overflow = int(mjw.OverflowType.ALL) & ~int(
        mjw.OverflowType.ITERATIONS | mjw.OverflowType.LS_ITERATIONS
    )
    robot_cfg = cfg.scene.entities["robot"]
    robot_cfg.articulation.actuators = copy.deepcopy(beyondmimic_g1_29dof_delayed_actuator_cfgs)
    # sim2real: widen the per-episode actuation delay from 0-1 to 0-6 physics steps
    # (0-30 ms at a 200 Hz physics step). Combined with the camera-side latency noise
    # (1-3 control frames = 20-60 ms) this covers the real deployment link of ~50-80 ms.
    for _actuator_cfg in robot_cfg.articulation.actuators:
        if getattr(_actuator_cfg, "delay_max_lag", None) is not None:
            _actuator_cfg.delay_max_lag = max(int(_actuator_cfg.delay_max_lag), 6)
    joint_pos_action: JointPositionActionCfg = cfg.actions["joint_pos"]
    joint_pos_action.scale = copy.deepcopy(beyondmimic_action_scale)
    # Terrain
    terrain_gen = copy.deepcopy(ROUGH_TERRAINS_CFG_PLAY if play else ROUGH_TERRAINS_CFG)
    edge_obstacle_cfg = GreedyconcatEdgeCylinderCfg(
        cylinder_radius=0.05,
        min_points=2,
        component_workers=0,
        merge_collinear_gap=0.09,
        merge_collinear_angle_threshold=30.0,
        merge_collinear_line_distance=0.04,
    )
    cfg.scene.terrain = InstinctTerrainImporterCfg(
        terrain_type="hacked_generator",
        terrain_generator=copy.deepcopy(terrain_gen),
        max_init_terrain_level=5,
        virtual_obstacle_source="mesh",
        virtual_obstacle_hfield_height_threshold=0.04,
        collision_debug_vis=True,
        collision_debug_rgba=(0.62, 0.2, 0.9, 0.35),
        virtual_obstacles={
            "edges": edge_obstacle_cfg,
        },
    )
    # Scene visual style
    cfg.scene.spec_fn = _edit_parkour_scene_spec
    # Scene sensors
    cfg.scene.sensors = (
        ContactSensorCfg(
            name="contact_forces",
            primary=ContactMatch(
                mode="body",
                pattern=("left_ankle_roll_link", "right_ankle_roll_link"),
                entity="robot",
            ),
            fields=("found", "force"),
            reduce="netforce",
            track_air_time=True,
            history_length=3,
        ),
        ContactSensorCfg(
            name="torso_contact_forces",
            primary=ContactMatch(mode="body", pattern="torso_link", entity="robot"),
            secondary=None,
            fields=("force",),
            reduce="netforce",
            track_air_time=False,
            history_length=3,
        ),
        ContactSensorCfg(
            name="undesired_contact_forces",
            primary=ContactMatch(
                mode="body",
                pattern=".*",
                entity="robot",
                exclude=("left_ankle_roll_link", "right_ankle_roll_link"),
            ),
            fields=("force",),
            reduce="netforce",
            track_air_time=False,
            history_length=3,
        ),
        VolumePointsCfg(
            name="leg_volume_points",
            entity_name="robot",
            body_names=".*_ankle_roll_link",
            points_generator=Grid3dPointsGeneratorCfg(
                x_min=-0.025,
                x_max=0.12,
                x_num=10,
                y_min=-0.03,
                y_max=0.03,
                y_num=5,
                z_min=-0.04,
                z_max=0.0,
                z_num=2,
            ),
            debug_vis=False,
        ),
        RayCastSensorCfg(
            name="left_height_scanner",
            frame=ObjRef(type="body", name="left_ankle_roll_link", entity="robot"),
            pattern=GridPatternCfg(resolution=0.12, size=(0.12, 0.0)),
            ray_alignment="yaw",
            max_distance=10.0,
            debug_vis=False,
        ),
        RayCastSensorCfg(
            name="right_height_scanner",
            frame=ObjRef(type="body", name="right_ankle_roll_link", entity="robot"),
            pattern=GridPatternCfg(resolution=0.12, size=(0.12, 0.0)),
            ray_alignment="yaw",
            max_distance=10.0,
            debug_vis=False,
        ),
        NoisyGroupedRayCasterCameraCfg(
            name="camera",
            frame=ObjRef(type="body", name="torso_link", entity="robot"),
            pattern=PinholeCameraPatternCfg(
                width=64,
                height=36,
                fovy=58.29,
            ),
            focal_length=1.0,
            horizontal_aperture=2 * math.tan(math.radians(89.51) / 2.0),
            vertical_aperture=2 * math.tan(math.radians(58.29) / 2.0),
            ray_alignment="yaw",
            offset=NoisyGroupedRayCasterCameraCfg.OffsetCfg(
                # G1 Robot head camera nominal pose
                pos=(
                    0.0487988662332928,
                    0.01,
                    0.4378029937970051,
                ),
                rot=(
                    0.9135367613482678,
                    0.004363309284746571,
                    0.4067366430758002,
                    0.0,
                ),
                convention="world",
            ),
            data_types=["distance_to_image_plane"],
            depth_clipping_behavior="max",
            noise_pipeline={
                # --- geometry / layout ---
                "crop_and_resize": CropAndResizeCfg(crop_region=(18, 0, 16, 16)),
                # --- depth-sensor noise (meters, BEFORE normalization) ---
                # stereo-matching noise grows with range: ~2 cm near, ~8 cm far.
                "stereo_noise": RangeBasedGaussianNoiseCfg(min_value=0.12, max_value=2.0, noise_std=0.02),
                # flying pixels around depth discontinuities (steps / box edges).
                "depth_contour_noise": DepthContourNoiseCfg(contour_threshold=1.8, maxpool_kernel_size=1),
                # sparse invalid blocks (reflective or dark surfaces).
                "depth_artifact_noise": DepthArtifactNoiseCfg(artifacts_prob=1e-4),
                # stereo cannot resolve distances below ~12 cm: whole/half blocks of junk.
                "stereo_too_close_noise": StereoTooCloseNoiseCfg(close_threshold=0.12),
                # sensor stalls / USB restarts: a few consecutive frames do not refresh.
                "sensor_dead_noise": SensorDeadNoiseCfg(dead_probability=0.01, dead_frames=[5, 30]),
                # --- smoothing (matches the deployment depth post-processing) ---
                "gaussian_blur": GaussianBlurNoiseCfg(kernel_size=3, sigma=1),
                "depth_normalization": DepthNormalizationCfg(
                    depth_range=(0.0, 2.5),
                    normalize=True,
                    output_range=(0.0, 1.0),
                ),
                # --- end-to-end latency (capture + transport + inference): 1-3 frames ---
                "latency": LatencyNoiseCfg(
                    history_length=8,
                    latency_distribution="uniform",
                    latency_range=(1, 3),
                    sample_probability=0.1,
                    latency_steps=2,
                ),
            },
            data_histories={"distance_to_image_plane_noised": 37},
            min_distance=0.1,
            max_distance=2.5,
            debug_vis=False,
        ),
    )
    motion_reference_sensor_cfg = copy.deepcopy(motion_reference_cfg)
    existing_sensors = tuple(
        sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name != motion_reference_sensor_cfg.name
    )
    cfg.scene.sensors = existing_sensors + (motion_reference_sensor_cfg,)

    # MDP settings
    cfg.commands = {
        "base_velocity": PoseVelocityCommandCfg(
            entity_name="robot",
            resampling_time_range=(8.0, 12.0),
            debug_vis=False,
            velocity_control_stiffness=2.0,
            heading_control_stiffness=2.0,
            # Bernoulli probability per command resample (8-12 s), including
            # random-velocity terrains; not an exact fraction of elapsed time.
            rel_standing_envs=0.10,
            ranges=PoseVelocityCommandCfg.Ranges(
                lin_vel_x=(0.0, 0.0),
                lin_vel_y=(0.0, 0.0),
                ang_vel_z=(-1.0, 1.0),
            ),
            random_velocity_terrain=["perlin_rough_stand"],
            velocity_ranges={
                # Lower bounds reduced to 0.15 m/s so the policy also covers slow walking
                # (real joystick pushes are not quantized to 0.3 m/s).
                "perlin_rough": {"lin_vel_x": (0.15, 1.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "perlin_rough_stand": {"lin_vel_x": (0.0, 0.0), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (0.0, 0.0)},
                "square_gaps": {"lin_vel_x": (0.15, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs": {"lin_vel_x": (0.15, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs_high": {"lin_vel_x": (0.15, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs_inv": {"lin_vel_x": (0.15, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "pyramid_stairs_inv_high": {
                    "lin_vel_x": (0.15, 0.8),
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-1.0, 1.0),
                },
                "boxes": {"lin_vel_x": (0.15, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "mesh_boxes": {"lin_vel_x": (0.15, 0.8), "lin_vel_y": (0.0, 0.0), "ang_vel_z": (-1.0, 1.0)},
                "hf_pyramid_slope_inv": {
                    "lin_vel_x": (0.15, 0.8),
                    "lin_vel_y": (0.0, 0.0),
                    "ang_vel_z": (-1.0, 1.0),
                },
            },
            only_positive_lin_vel_x=True,
            lin_vel_threshold=0.0,
            ang_vel_threshold=0.0,
            target_dis_threshold=0.4,
        ),
    }
    policy_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel,
            noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
            history_length=8,
            flatten_history_dim=True,
            scale=0.25,
        ),
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity,
            noise=UniformNoiseCfg(n_min=-0.05, n_max=0.05),
            history_length=8,
            flatten_history_dim=True,
        ),
        "velocity_commands": ObservationTermCfg(
            func=envs_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            history_length=8,
            flatten_history_dim=True,
            noise=None,
        ),
        "joint_pos": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            noise=UniformNoiseCfg(n_min=-0.01, n_max=0.01),
            history_length=8,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            noise=UniformNoiseCfg(n_min=-0.5, n_max=0.5),
            scale=0.05,
            history_length=8,
            flatten_history_dim=True,
        ),
        "actions": ObservationTermCfg(
            func=envs_mdp.last_action,
            history_length=8,
            flatten_history_dim=True,
        ),
        "depth_image": ObservationTermCfg(
            func=envs_mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        ),
    }
    critic_terms = {
        "base_lin_vel": ObservationTermCfg(
            func=envs_mdp.base_lin_vel,
            history_length=8,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel,
            history_length=8,
            flatten_history_dim=True,
            scale=0.25,
        ),
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity,
            history_length=8,
            flatten_history_dim=True,
        ),
        "velocity_commands": ObservationTermCfg(
            func=envs_mdp.generated_commands,
            params={"command_name": "base_velocity"},
            history_length=8,
            flatten_history_dim=True,
            noise=None,
        ),
        "joint_pos": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            history_length=8,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    joint_names=".*",
                ),
            },
            scale=0.05,
            history_length=8,
            flatten_history_dim=True,
        ),
        "actions": ObservationTermCfg(
            func=envs_mdp.last_action,
            history_length=8,
            flatten_history_dim=True,
        ),
        "depth_image": ObservationTermCfg(
            func=envs_mdp.delayed_visualizable_image,
            params={
                "data_type": "distance_to_image_plane_noised_history",
                "sensor_cfg": SceneEntityCfg("camera"),
                "history_skip_frames": 5,
                "num_output_frames": 8,
                "delayed_frame_ranges": (0, 1),
                "debug_vis": False,
            },
            noise=None,
        ),
    }
    cfg.observations["policy"] = ObservationGroupCfg(
        terms=policy_terms,
        concatenate_terms=False,
        enable_corruption=True,
    )
    cfg.observations["critic"] = ObservationGroupCfg(
        terms=critic_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )
    cfg.observations.pop("actor", None)

    amp_policy_terms = {
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity,
            params={"asset_cfg": SceneEntityCfg("robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_pos_rel": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    preserve_order=True,
                )
            },
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel,
            params={
                "asset_cfg": SceneEntityCfg(
                    name="robot",
                    preserve_order=True,
                )
            },
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_lin_vel": ObservationTermCfg(
            func=envs_mdp.base_lin_vel,
            params={"asset_cfg": SceneEntityCfg(name="robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel,
            params={"asset_cfg": SceneEntityCfg(name="robot")},
            history_length=10,
            flatten_history_dim=True,
        ),
    }
    amp_reference_terms = {
        "projected_gravity": ObservationTermCfg(
            func=envs_mdp.projected_gravity_reference_as_state,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_pos_rel": ObservationTermCfg(
            func=envs_mdp.joint_pos_rel_reference_as_state,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
            history_length=10,
            flatten_history_dim=True,
        ),
        "joint_vel": ObservationTermCfg(
            func=envs_mdp.joint_vel_rel_reference_as_state,
            params={
                "asset_cfg": SceneEntityCfg(name="motion_reference"),
                "robot_cfg": SceneEntityCfg(name="robot"),
            },
            scale=0.05,
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_lin_vel": ObservationTermCfg(
            func=envs_mdp.base_lin_vel_reference_as_state,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
        "base_ang_vel": ObservationTermCfg(
            func=envs_mdp.base_ang_vel_reference_as_state,
            params={"asset_cfg": SceneEntityCfg(name="motion_reference")},
            history_length=10,
            flatten_history_dim=True,
        ),
    }
    cfg.observations["amp_policy"] = ObservationGroupCfg(
        terms=amp_policy_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )
    cfg.observations["amp_reference"] = ObservationGroupCfg(
        terms=amp_reference_terms,
        concatenate_terms=False,
        enable_corruption=False,
    )

    cfg.rewards = MultiRewardCfg({
        "rewards": {
            # ---------- Task rewards ----------
            "track_lin_vel_xy_exp": RewardTermCfg(
                func=parkour_mdp.track_lin_vel_xy_exp,
                weight=3.0,
                params={"command_name": "base_velocity", "std": 0.5},
            ),
            "track_ang_vel_z_exp": RewardTermCfg(
                func=parkour_mdp.track_ang_vel_z_exp,
                weight=2.0,
                params={"command_name": "base_velocity", "std": 0.5},
            ),
            "heading_error": RewardTermCfg(
                func=parkour_mdp.heading_error,
                weight=-1.0,
                params={"command_name": "base_velocity"},
            ),
            "heading_align": RewardTermCfg(
                func=parkour_mdp.heading_align,
                weight=-0.3,          # 建议 -0.3 起（它和 heading_error 叠加）
                params={"command_name": "base_velocity", "near_threshold": 0.4},
            ),
            "dont_wait": RewardTermCfg(
                func=parkour_mdp.dont_wait,
                weight=-1.5,
                params={"command_name": "base_velocity", "v_cmd_min": 0.3, "v_stall": 0.15, "v_retreat": -0.15, "v_eps": 0.05},
            ),
            "is_alive": RewardTermCfg(func=envs_mdp.is_alive, weight=3.0),
            # REMOVED: `stand_still` rewarded staying near the (straight-legged) default pose; it paid
            # +0.0049/step (1.9% of the budget) and fought the bent-knee stance stairs need.
            # `stand_vel_penalty` below is the pose-independent anti-drift term that replaces it.
            # Zero-command anti-drift: penalize the actual root velocity (works on stairs too).
            "stand_vel_penalty": RewardTermCfg(
                func=parkour_mdp.stand_vel_penalty,
                weight=-1.0,
                params={
                    "command_name": "base_velocity",
                    "lin_threshold": 0.15,
                    "ang_threshold": 0.15,
                    "lin_vel_scale": 1.0,
                    "ang_vel_scale": 0.5,
                },
            ),
            # ---------- Regularization rewards ----------
            "volume_points_penetration": RewardTermCfg(
                func=parkour_mdp.volume_points_penetration,
                weight=-4.0,
                params={
                    "sensor_name": "leg_volume_points",
                    # Foot-local weighting along x: toe-heavy suits up-stairs (the toe leads into the
                    # riser edge), heel-heavy down-stairs, mid-foot otherwise.
                    "weight_mode": "mid",
                    "weight_min": 0.2,
                },
            ),
            "feet_air_time": RewardTermCfg(
                func=parkour_mdp.feet_air_time,
                # Raised 0.6 -> 1.5: this is the only term that pays for longer swings / bigger steps
                # (it contributed just +0.001/step, 0.4%, at 0.6).
                # 2.5 (1.0 was tried in v11_G0 of 2026-11-09 and REMOVED: with 1.0 the policy stopped
                # taking high steps -- `gait/swing_duration_mean` collapsed and `swing_clearance` fell to
                # 3e-4). This is the only term that pays for a long swing, which a 9 cm step needs.
                weight=2.5,
                params={
                    "command_name": "base_velocity",
                    "sensor_name": "contact_forces",
                    "vel_threshold": 0.15,
                },
            ),
            "feet_slide": RewardTermCfg(
                func=parkour_mdp.feet_slide,
                weight=-0.4,
                params={
                    "sensor_name": "contact_forces",
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                    ),
                    "threshold": 1.0,
                },
            ),
            "joint_deviation_hip": RewardTermCfg(
                func=parkour_mdp.joint_deviation_square,
                # Eased -2.0 -> -1.0: hip roll is how the robot shifts weight to lift a leg, so the
                # squared penalty at -2.0 made stepping expensive on stairs.  Eased -1.0 -> -0.5 so
                # hip roll is nearly free while lifting a leg.
                weight=-0.5,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        # Hip yaw is governed by `toe_in_penalty` (one-sided); keep this term on hip ROLL
                        # only so normal weight shifting and leg lifting stay cheap.
                        joint_names=(".*_hip_roll_joint",),
                    )
                },
            ),
            "toe_in_penalty": RewardTermCfg(
                func=parkour_mdp.toe_in_penalty,
                # One-sided L1 on hip yaw (G1: left<0 / right>0 = toe-in). A sideways foot placement forces
                # one leg to cross, so 1 rad of crossing costs 5.0 * 0.02 = 0.1 per step, well above any
                # foothold gain. Ramp it in with `--agent.weight-curriculum` instead of starting at 5.
                weight=-5.0,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot", joint_names=("left_hip_yaw_joint", "right_hip_yaw_joint")
                    )
                },
            ),
            # REMOVED: `feet_stumble`. The env-side test (f_xy > 2 f_z) is sound, but the imagination
            # has no forces: the velocity proxy (|v_xy| > 2|v_z|) is true for ANY planted foot (a
            # planted foot has v_z ~ 0), so it degenerated into "penalize being in contact" and paid
            # -0.0325/step (-14.7% of the budget), which taught the robot to march in place.
            # The riser-kick signal is already covered by `volume_points_penetration` (velocity x depth).
            "ang_vel_xy_l2": RewardTermCfg(func=parkour_mdp.ang_vel_xy_l2, weight=-0.05),
            "dof_torques_l2": RewardTermCfg(
                func=parkour_mdp.joint_torques_l2,
                weight=-1.5e-7,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=(".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
                    )
                },
            ),
            "dof_acc_l2": RewardTermCfg(
                func=envs_mdp.joint_acc_l2,
                weight=-1.25e-7,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            ),
            "dof_vel_l2": RewardTermCfg(
                func=envs_mdp.joint_vel_l2,
                weight=-1e-4,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            ),
            "action_rate_l2": RewardTermCfg(func=envs_mdp.action_rate_l2, weight=-0.008),
            "flat_orientation_l2": RewardTermCfg(func=envs_mdp.flat_orientation_l2, weight=-3.0),
            "pelvis_orientation_l2": RewardTermCfg(
                func=parkour_mdp.link_orientation,
                weight=-3.0,
                params={"asset_cfg": SceneEntityCfg("robot", body_names="pelvis")},
            ),
            "feet_flat_ori": RewardTermCfg(
                func=parkour_mdp.feet_orientation_contact,
                # Strengthened -0.4 -> -0.5: keep the sole parallel to the step surface.
                weight=-0.5,
                params={
                    "sensor_name": "contact_forces",
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                    ),
                },
            ),
            # REMOVED: `feet_yaw_align` (foot yaw vs body yaw). It measured ~12 deg in every probe
            # (-0.0002/step, 0.08%): the feet were never the problem, the hip yaw / body yaw were.
            # `toe_in_penalty` now governs the hip yaw direction.
            "impact_velocity": RewardTermCfg(
                func=parkour_mdp.impact_velocity,
                weight=-5.0,
                params={"sensor_name": "contact_forces", "force_threshold": 1.0,
                        # Only the impact speed above 0.35 m/s is charged: a step-up needs a high foot
                        # lift and therefore a fast landing, which the plain v_z^2 term punished.
                        "vz_deadband": 0.5,
                        "asset_cfg": SceneEntityCfg(
                            "robot", body_names=("left_ankle_roll_link", "right_ankle_roll_link"))},
            ),
                        
            "feet_at_plane": RewardTermCfg(
                func=parkour_mdp.feet_at_plane,
                # Strengthened -0.1 -> -0.15: foot placement on step/box tops.
                weight=-0.15,
                params={
                    "contact_sensor_name": "contact_forces",
                    "left_height_scanner_name": "left_height_scanner",
                    "right_height_scanner_name": "right_height_scanner",
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                    ),
                    "height_offset": 0.035,
                },
            ),
            "feet_close_xy": RewardTermCfg(
                func=parkour_mdp.feet_close_xy_gauss,
                weight=0.4,
                params={
                    "threshold": 0.12,
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        body_names=("left_ankle_roll_link", "right_ankle_roll_link"),
                    ),
                    "std": math.sqrt(0.05),
                },
            ),
            "energy": RewardTermCfg(
                func=parkour_mdp.motors_power_square,
                weight=-5e-5,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=(".*_hip_.*", ".*_knee_joint", ".*_ankle_.*"),
                    ),
                    "normalize_by_stiffness": True,
                },
            ),
            "freeze_upper_body": RewardTermCfg(
                func=parkour_mdp.joint_deviation_l1,
                weight=-0.004,
                params={
                    "asset_cfg": SceneEntityCfg(
                        "robot",
                        joint_names=(".*_shoulder_.*", ".*_elbow_.*", ".*_wrist.*", "waist_.*"),
                    )
                },
            ),
            # ---------- Safety rewards ----------
            "dof_pos_limits": RewardTermCfg(
                func=envs_mdp.joint_pos_limits,
                weight=-1.0,
                params={"asset_cfg": SceneEntityCfg("robot", joint_names=(".*",))},
            ),
            "dof_vel_limits": RewardTermCfg(
                func=parkour_mdp.joint_vel_limits,
                weight=-1.0,
                params={
                    "soft_ratio": 0.9,
                    "velocity_limits": G1_29DOF_JOINT_VELOCITY_LIMITS,
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                },
            ),
            "torque_limits": RewardTermCfg(
                func=parkour_mdp.applied_torque_limits_by_ratio,
                weight=-0.01,
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(".*",)),
                    "limit_ratio": 0.8,
                },
            ),
            "undesired_contacts": RewardTermCfg(
                func=parkour_mdp.undesired_contacts,
                weight=-1.0,
                params={"sensor_name": "undesired_contact_forces", "threshold": 1.0},
            ),
        }
    })
    cfg.curriculum = {
        "terrain_levels": CurriculumTermCfg(
            func=parkour_mdp.tracking_exp_vel,
            params={
                # Relaxed (0.3, 0.6) -> (0.25, 0.5): the curriculum stalled at level 6/9,
                # dominated by the harder stairs; a slightly lower up-threshold lets it
                # reach the harder step levels instead of saturating at 6.
                "lin_vel_threshold": (0.25, 0.5),
                "ang_vel_threshold": (0.0, 0.0),
            },
        ),
    }
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True),
        "terrain_out_bound": TerminationTermCfg(
            func=envs_mdp.terrain_out_of_bounds,
            time_out=True,
            params={"distance_buffer": 2.0},
        ),
        "base_contact": TerminationTermCfg(
            func=parkour_mdp.illegal_contact,
            params={"sensor_name": "torso_contact_forces", "threshold": 1.0},
        ),
        "bad_orientation": TerminationTermCfg(
            func=envs_mdp.bad_orientation,
            params={"limit_angle": 1.0},
        ),
        "root_height": TerminationTermCfg(
            func=parkour_mdp.root_height_below_env_origin_minimum,
            params={"minimum_height": 0.5},
        ),
        "dataset_exhausted": TerminationTermCfg(
            func=envs_mdp.dataset_exhausted,
            time_out=True,
            params={
                "reference_cfg": SceneEntityCfg(name="motion_reference"),
                "print_reason": False,
                "reset_without_notice": True,
            },
        ),
    }
    cfg.events = {
        # --- sim2real generalization: actuator / payload / installation uncertainty ---
        "randomize_actuator_gains": EventTermCfg(
            func=mdp.dr.pd_gains,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "kp_range": (0.8, 1.2),
                "kd_range": (0.9, 1.1),
                "operation": "scale",
                "distribution": "uniform",
            },
        ),
        "randomize_rigid_body_mass": EventTermCfg(
            func=mdp.dr.pseudo_inertia,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=["torso_link", "left_ankle.*", "right_ankle.*", "left_wrist.*", "right_wrist.*"],
                ),
                "alpha_range": (0.5 * math.log(0.8), 0.5 * math.log(1.2)),
                "distribution": envs_mdp.uniform_mass_scale_to_alpha,
            },
        ),
        # P0-2: camera installation error (mount tolerance / imperfect calibration).
        "randomize_camera_offsets": EventTermCfg(
            func=envs_mdp.randomize_ray_offsets,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("camera"),
                "offset_pose_ranges": {
                    "x": (-0.01, 0.01),
                    "y": (-0.01, 0.01),
                    "z": (-0.01, 0.01),
                    "roll": (-math.radians(2), math.radians(2)),
                    "pitch": (-math.radians(5), math.radians(5)),
                    "yaw": (-math.radians(2), math.radians(2)),
                },
                "distribution": "uniform",
            },
        ),
        "push_robot": EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(2.0, 4.0),
            params={
                "velocity_range": {
                    "x": (-0.3, 0.3),
                    "y": (-0.3, 0.3),
                    "z": (-0.1, 0.1),
                    "roll": (-0.2, 0.2),
                    "pitch": (-0.2, 0.2),
                    "yaw": (-0.3, 0.3),
                },
            },
        ),
        "physics_material": EventTermCfg(
            func=parkour_mdp.randomize_rigid_body_material,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=".*"),
                "static_friction_range": (0.3, 1.6),
                "dynamic_friction_range": (0.3, 1.6),
                "make_consistent": True,
            },
        ),
        # reset
        # Return-based terrain sampling (SuperMimic paper D.1, terrain analogue). MUST run before
        # ``reset_base``: it re-picks the env's terrain column and rewrites ``env_origins``, which
        # ``reset_root_state_uniform`` then uses to place the robot. The command manager resets after
        # the events, so it picks the new column's target patch.
        "reset_terrain_type": EventTermCfg(
            func=parkour_mdp.resample_terrain_type_by_return,
            mode="reset",
            params={"enabled": True, "hist_mix": 0.1},
        ),
        "reset_base": EventTermCfg(
            func=envs_mdp.reset_root_state_uniform,
            mode="reset",
            params={
                "pose_range": {"x": (-0.1, 0.1), "y": (-0.1, 0.1), "yaw": (-0.1, 0.1)},
                "velocity_range": {
                    "x": (-0.2, 0.2),
                    "y": (-0.2, 0.2),
                    "z": (-0.2, 0.2),
                    "roll": (-0.2, 0.2),
                    "pitch": (-0.2, 0.2),
                    "yaw": (-0.2, 0.2),
                },
            },
        ),
        "register_virtual_obstacles": EventTermCfg(
            func=envs_mdp.register_virtual_obstacle_to_sensor,
            mode="startup",
            params={
                "sensor_cfgs": SceneEntityCfg("leg_volume_points"),
            },
        ),
        "reset_robot_joints": EventTermCfg(
            func=envs_mdp.reset_joints_by_offset,
            mode="reset",
            params={
                "position_range": (-0.15, 0.15),
                "velocity_range": (0.0, 0.0),
            },
        ),
    }

    if shoe:
        # Replace robot spec with shoe variant
        robot_cfg_with_shoe = copy.deepcopy(cfg.scene.entities["robot"])
        robot_cfg_with_shoe.spec_fn = _parkour_g1_with_shoe_spec
        # Keep the URDF-authored collision setup as-is.
        # Even though shoe foot collision geoms now carry explicit names, we still
        # avoid reapplying asset-zoo collision overrides for parity.
        robot_cfg_with_shoe.collisions = tuple()
        cfg.scene.entities["robot"] = robot_cfg_with_shoe

        # Adjust leg volume points z-range for shoes
        leg_volume_points = next(
            sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name == "leg_volume_points"
        )
        leg_volume_points.points_generator.z_min = -0.063
        leg_volume_points.points_generator.z_max = -0.023

        # Adjust feet_at_plane height offset for shoes
        cfg.rewards["rewards"]["feet_at_plane"].params["height_offset"] = 0.058

    if play:
        cfg.scene.num_envs = 10
        cfg.scene.env_spacing = 2.5
        cfg.episode_length_s = 10.0

        # spawn the robot randomly in the grid (instead of their terrain levels)
        # reduce the number of terrains to save memory
        cfg.scene.terrain.terrain_generator.num_rows = 4
        cfg.scene.terrain.terrain_generator.num_cols = 10

        leg_volume_points_sensor = next(
            sensor_cfg for sensor_cfg in cfg.scene.sensors if sensor_cfg.name == "leg_volume_points"
        )
        leg_volume_points_sensor.debug_vis = True

        cfg.scene.terrain.collision_debug_vis = False
        cfg.commands["base_velocity"].debug_vis = True
        cfg.commands["base_velocity"].patch_vis = False
        cfg.terminations["root_height"] = None
        cfg.events["physics_material"] = None
        cfg.events["reset_robot_joints"].params = {
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        }
    return cfg


# ---------------------------------------------------------------------------
# Public factory functions
# ---------------------------------------------------------------------------


def instinct_g1_parkour_amp_final_cfg(
    *,
    play: bool = False,
    shoe: bool = True,
) -> G1ParkourAmpEnvCfg:
    """Create the final G1 parkour AMP env configuration.

    Args:
      play: If True, apply play-mode overrides (fewer envs, relaxed
        termination, etc.).
      shoe: If True, apply shoe-specific adjustments (default is True,
        matching the original ``G1ParkourEnvCfg``).

    Returns:
      A fully-built ``G1ParkourAmpEnvCfg`` instance.
    """
    # Build base parkour config (already includes play overrides if requested)
    cfg = instinct_g1_parkour_amp_env_cfg(play=play, shoe=shoe)

    # Apply play-mode viewer overrides
    if play:
        cfg.viewer = ViewerConfig(
            lookat=(0.0, 0.75, 0.0),
            distance=4.123105625617661,
            elevation=-14.036243467926479,
            azimuth=180.0,
            origin_type=ViewerConfig.OriginType.WORLD,
            entity_name=None,
        )
        cfg.viewer.origin_type = ViewerConfig.OriginType.WORLD
        cfg.viewer.entity_name = None
        cfg.viewer.body_name = None

    return cfg
