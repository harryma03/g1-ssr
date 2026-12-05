"""Build ``deploy_ssr.yaml`` for an exported SSR checkpoint (MuJoCo sim2sim / real robot).

The SSR runner's ``export_as_onnx`` writes ``ssr_policy.onnx`` + ``ssr_contract.json`` but not the
*deployment* parameters; those live in the run's ``params/env.yaml`` (robot joint order, default
pose, action scale, PD gains, depth camera). This script joins the two:

    <run>/params/env.yaml      joint names/defaults/gains/camera  (training cfg of that run)
    <run>/exported/ssr_contract.json   policy joint order + depth contract
    -> <run>/exported/deploy_ssr.yaml  everything a controller needs

Usage::

    python scripts/sim2sim/make_deploy_cfg.py --run logs/instinct_rl/g1_stairs_ssr/<run>
    python scripts/sim2sim/make_deploy_cfg.py --run <run> --mjcf /path/to/g1_..._with_shoe.xml

The generated file is what ``sim2sim_ssr.py`` (and ``run_ssr.sh``) consume. Regenerate it whenever
the checkpoint's agent/env cfg changes (the joint order and PD gains must match the policy).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DEFAULT_MJCF = os.path.join(
    REPO_ROOT, "src/instinct_mj/tasks/parkour/mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml"
)


def _match(pattern: str, name: str) -> bool:
    """``.*_hip_pitch_joint``-style MuJoCo regex -> full match on a joint name."""
    try:
        return re.fullmatch(pattern, name) is not None
    except re.error:
        return pattern == name


def _resolve(mapping: dict | None, name: str, default: float) -> float:
    """Last matching pattern wins (the cfg lists wildcards before the exact overrides)."""
    value = default
    for pattern, val in (mapping or {}).items():
        if _match(str(pattern), name):
            value = float(val)
    return value


def _actuator_param(actuators: list, name: str, key: str, default: float) -> float:
    for group in actuators or []:
        exprs = group.get("target_names_expr") or []
        if any(_match(str(p), name) for p in exprs):
            val = group.get(key)
            return default if val is None else float(val)
    return default


def _camera_cfg(env_cfg: dict, contract: dict) -> dict:
    sensors = env_cfg.get("scene", {}).get("sensors") or []
    cam = next((s for s in sensors if s.get("name") == "camera"), None)
    if cam is None:
        raise SystemExit("[deploy] env.yaml has no 'camera' sensor")
    pattern = cam.get("pattern") or {}
    offset = cam.get("offset") or {}
    # The sparse SSR camera averages a 2x2 raw block per output pixel: the output pixel (r, c)
    # samples raw columns (c + 14) * 10 + {4, 5} and rows r * 10 + {4, 5} of the 640x360 image,
    # i.e. a centred 360x360 crop downsampled by 10 (see rl/stairs_ssr/camera.py).
    crop = contract.get("crop_columns") or [14, 50]
    return {
        "body": (cam.get("frame") or {}).get("name", "torso_link"),
        "pos": [float(v) for v in (offset.get("pos") or [0.0, 0.0, 0.0])],
        "quat": [float(v) for v in (offset.get("rot") or [1.0, 0.0, 0.0, 0.0])],
        "width": int(pattern.get("width", 640)),
        "height": int(pattern.get("height", 360)),
        "fovy": float(pattern.get("fovy", 58.29)),
        "min_distance": float(cam.get("min_distance", 0.1)),
        "max_distance": float(cam.get("max_distance", 2.5)),
        # output pixel (r, c) samples raw columns 10*(c + crop[0]) + {4, 5} and rows 10*r + {4, 5};
        # its centre is therefore at (140 + 10*c + 4.5, 10*r + 4.5) in the 640x360 image.
        "raw_center_x0": int(crop[0]) * 10 + 4.5,
        "raw_center_y0": 4.5,
        "raw_step": 10,
        "out": [int(pattern.get("height", 360)) // 10, int(crop[1]) - int(crop[0])],
        "units": "m (distance to the image plane, clipped at max_distance)",
    }


def build(run_dir: str, mjcf: str) -> dict:
    import yaml

    env_path = os.path.join(run_dir, "params", "env.yaml")
    contract_path = os.path.join(run_dir, "exported", "ssr_contract.json")
    for path in (env_path, contract_path):
        if not os.path.isfile(path):
            raise SystemExit(f"[deploy] missing {path} (export the ONNX first)")

    with open(env_path, encoding="utf-8") as fh:
        env_cfg = yaml.safe_load(fh)
    with open(contract_path, encoding="utf-8") as fh:
        contract = json.load(fh)

    joint_names = list(contract["joint_names"])
    robot = env_cfg["scene"]["entities"]["robot"]
    init = robot.get("init_state") or {}
    action_cfg = (env_cfg.get("actions") or {}).get("joint_pos") or {}
    if not action_cfg:
        raise SystemExit("[deploy] env.yaml has no actions.joint_pos")
    actuators = (robot.get("articulation") or {}).get("actuators") or []

    default_pos = [_resolve(init.get("joint_pos"), n, 0.0) for n in joint_names]
    scale = [_resolve(action_cfg.get("scale"), n, 1.0) for n in joint_names]
    kp = [_actuator_param(actuators, n, "stiffness", 0.0) for n in joint_names]
    kd = [_actuator_param(actuators, n, "damping", 0.0) for n in joint_names]
    effort = [_actuator_param(actuators, n, "effort_limit", 0.0) for n in joint_names]
    armature = [_actuator_param(actuators, n, "armature", 0.0) for n in joint_names]

    physics_dt = float((env_cfg.get("sim") or {}).get("mujoco", {}).get("timestep", 0.002))
    control_dt = physics_dt * int(env_cfg.get("decimation", 10))
    command_cfg = (env_cfg.get("commands") or {}).get("base_velocity") or {}
    ranges = command_cfg.get("ranges") or {}
    per_terrain = command_cfg.get("velocity_ranges") or {}
    # The SSR task commands per terrain column (flat -0.4..1.2 m/s, stairs 0..1.2 m/s, yaw +-1.2);
    # ``ranges`` is only the fallback when no per-terrain table exists.
    limits: dict[str, float] = {}
    for table in [ranges, *per_terrain.values()]:
        for key, val in (table or {}).items():
            lo, hi = float(val[0]), float(val[1])
            limits[key] = max(limits.get(key, 0.0), abs(lo), abs(hi))

    return {
        "format": ("g1-stairs-ssr-bidirectional-deploy-v1"
                   if "rear_map_shape" in contract else "g1-stairs-ssr-deploy-v1"),
        "run_dir": os.path.abspath(run_dir),
        "policy": "ssr_policy.onnx",
        "mjcf": os.path.abspath(mjcf),
        "joint_names": joint_names,
        "default_joint_pos": default_pos,
        "default_joint_vel": [0.0] * len(joint_names),
        "action_scale": scale,
        "kp": kp,
        "kd": kd,
        "effort_limit": effort,
        "armature": armature,
        "base_height": float((init.get("pos") or [0.0, 0.0, 0.9])[2]),
        "physics_dt": physics_dt,
        "control_dt": control_dt,
        "command_ranges": {
            "default": {k: [float(x) for x in v] for k, v in ranges.items()},
            "per_terrain": {t: {k: [float(x) for x in v] for k, v in table.items()} for t, table in per_terrain.items()},
            "limits": limits,
        },
        "depth": _camera_cfg(env_cfg, contract),
        "obs": {"dim": 2064, "proprio": 768, "depth": 1296, "history": 8, "order": "oldest_to_newest"},
        "hidden_size": int(contract.get("hidden_dim", 256)),
        "notes": [
            "joint order = MJCF tree order of the training model (no sign flips); a real G1 needs the "
            "DDS joint_ids_map/joint_signs from the parkour deploy.yaml",
            "PD law: tau = kp * (q_target - q) - kd * qd, clamped to effort_limit",
            "depth = 36x36 average of a centred 360x360 crop; units are metres",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run directory (contains params/ and exported/)")
    ap.add_argument("--mjcf", default=DEFAULT_MJCF, help="robot MJCF used in training")
    ap.add_argument("--out", default=None, help="output yaml (default: <run>/exported/deploy_ssr.yaml)")
    args = ap.parse_args(argv)

    run_dir = os.path.abspath(os.path.expanduser(args.run))
    cfg = build(run_dir, args.mjcf)
    out = args.out or os.path.join(run_dir, "exported", "deploy_ssr.yaml")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    import yaml

    with open(out, "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)

    print(f"[deploy] wrote {out}")
    print(f"[deploy]   joints {len(cfg['joint_names'])}, action scale {cfg['action_scale'][:3]}…, "
          f"kp[0] {cfg['kp'][0]:.2f}, kd[0] {cfg['kd'][0]:.2f}")
    print(f"[deploy]   control {1.0 / cfg['control_dt']:.0f} Hz, policy {cfg['obs']['dim']} obs, "
          f"depth {cfg['depth']['out']} ({cfg['depth']['units']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
