"""Task-local configuration for bidirectional G1 SSR."""

from dataclasses import dataclass, fields, replace
from pathlib import Path

import numpy as np
from mjlab.managers import EventTermCfg, TerminationTermCfg

from instinct_mj.rl.stairs_ssr.command import (
    BidirectionalPoseVelocityCommand,
    bidirectional_terrain_curriculum,
    route_completed,
)
from instinct_mj.rl.stairs_ssr.config import G1BidirectionalSSRRunnerCfg
from instinct_mj.terrains.height_field.hf_terrains_cfg import PerlinPyramidStairsTerrainCfg

from .ssr_cfg import env_cfg as baseline_env_cfg


@dataclass(kw_only=True)
class UnevenStairsTerrainCfg(PerlinPyramidStairsTerrainCfg):
    def _generate_height_field(self, difficulty, cfg):
        nx, ny = (round(size / cfg.horizontal_scale) for size in cfg.size)
        x = np.abs(np.arange(nx) - (nx - 1) / 2) * cfg.horizontal_scale
        y = np.abs(np.arange(ny) - (ny - 1) / 2) * cfg.horizontal_scale
        radius = np.maximum(x[:, None], y[None, :])
        rng = np.random.default_rng(1729 + round(difficulty * 10000))
        widths = rng.uniform(0.20, 0.31, size=12)
        edges = cfg.platform_width / 2 + np.r_[0.0, widths.cumsum()]
        treads = np.searchsorted(edges, radius, side="right")
        low, high = cfg.step_height_range
        rise = low + (high - low) * difficulty
        increments = rng.uniform(0.82, 1.18, size=len(edges)) * rise
        profile = np.r_[0.0, increments.cumsum()]
        sign = 1 if cfg.inverted else -1
        return np.rint(sign * profile[treads] / cfg.vertical_scale).astype(np.int16)


def reset_limb_clearance(env, env_ids):
    """Avoid wrist–hip and knee–knee penetration caused by reset offsets."""
    robot = env.scene["robot"]
    joint_ids = [robot.joint_names.index(name) for name in (
        "left_shoulder_roll_joint", "right_shoulder_roll_joint",
        "left_hip_roll_joint", "right_hip_roll_joint",
    )]
    roll = robot.data.joint_pos[env_ids][:, joint_ids]
    roll[:, 0].clamp_min_(0.25)
    roll[:, 1].clamp_max_(-0.25)
    roll[:, 2].clamp_min_(0.08)
    roll[:, 3].clamp_max_(-0.08)
    robot.write_joint_position_to_sim(roll, joint_ids=joint_ids, env_ids=env_ids)


def agent_cfg():
    return G1BidirectionalSSRRunnerCfg()


def env_cfg(play=False):
    cfg = baseline_env_cfg(play=play)
    cfg.scene.num_envs = 1 if play else 4096
    cfg.episode_length_s = 30.0
    command = cfg.commands["base_velocity"]
    if play:
        command.allow_backward = True
        command.min_lin_x = 0.0
        command.ranges.lin_vel_x = (-0.35, 0.7)
    else:
        cfg.sim.mujoco.iterations = 20
        cfg.sim.mujoco.ls_iterations = 40
        cfg.sim.nconmax = 64
        cfg.sim.njmax = 384
        cfg.events["reset_limb_clearance"] = EventTermCfg(func=reset_limb_clearance, mode="reset")
        command.class_type = BidirectionalPoseVelocityCommand
        cfg.curriculum["terrain_levels"].func = bidirectional_terrain_curriculum
        generator = cfg.scene.terrain.terrain_generator
        for width_name, width in (("wide", 0.30), ("narrow", 0.20)):
            for direction in ("up", "down"):
                key = "stairs_" + direction
                generator.sub_terrains[f"{key}_{width_name}"] = replace(
                    generator.sub_terrains[key], proportion=0.0, step_width=width,
                    step_height_range=(0.055, 0.13),
                )
        for direction in ("up", "down"):
            source = generator.sub_terrains[f"stairs_{direction}_narrow"]
            values = {f.name: getattr(source, f.name) for f in fields(UnevenStairsTerrainCfg)
                      if f.init and hasattr(source, f.name)}
            generator.sub_terrains[f"stairs_{direction}_uneven"] = UnevenStairsTerrainCfg(**values)
        generator.num_cols = len(generator.sub_terrains)
    return cfg


def play_env_cfg():
    return env_cfg(play=True)


def configure_unified_training(cfg):
    """Opt in from the dedicated trainer; legacy training and play keep their contracts."""
    cfg.observations["critic"].terms["state"].params["unified_terrain"] = True
    cfg.terminations["route_completed"] = TerminationTermCfg(func=route_completed, time_out=True)
    sensor = next(sensor for sensor in cfg.scene.sensors if sensor.name == "motion_reference")
    buffer = sensor.motion_buffers["run_walk"]
    selection = Path(buffer.filtered_motion_selection_filepath)
    buffer.filtered_motion_selection_filepath = str(selection.with_name("stairs_bidirectional_amp_selection.yaml"))
