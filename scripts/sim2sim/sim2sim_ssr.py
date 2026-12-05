"""SSR sim2sim: MuJoCo physics + the exported ``ssr_policy.onnx`` in one process.

Counterpart of ``hiking-in-the-wild-sim2sim/sim2sim/scripts/run.sh`` for the SSR stairs policy.
The reference pipeline is *sim (python, DDS) <-> controller (C++, ONNX)*; porting the SSR
observation (2064 dims = 8x96 proprio history + a 36x36 depth frame + a 256-d recurrent hidden
state) into that C++ controller is a separate job, so this script runs both halves in one python
process. What it *does* keep from the reference:

* the same training robot (``g1_29dof_torsoBase_popsicle_with_shoe.xml``), joint order and default
  pose,
* the same PD law (``tau = kp (q* - q) - kd qd``) with the trained kp/kd/effort limits,
* the same observation assembly as the onboard controller would do (see ``ssr_contract.json``):
  metres, ``history_order: oldest_to_newest``, previous *raw* action, zero hidden at t=0,
* the same depth geometry: 2x2 raw block per output pixel of a centred 360x360 crop of a 640x360,
  fovy 58.29 deg camera, ``distance_to_image_plane`` clipped at 2.5 m.

Use it as a first integrity check of an exported checkpoint (does the policy stand / walk with the
deployed PD gains and a raycast depth image?) before wiring the real controller. It is *not* a
replacement for the DDS loop: no actuator delay buffer, no domain randomisation, no terrain
curriculum, simplified contact/friction.

Usage::

    # flat ground, 20 s, 0.6 m/s forward, with the MuJoCo viewer
    python scripts/sim2sim/sim2sim_ssr.py --cfg <run>/exported/deploy_ssr.yaml --vx 0.6

    # headless smoke test (no window), 2 s, depth from rays
    python scripts/sim2sim/sim2sim_ssr.py --cfg <cfg> --viewer none --seconds 2

    # stand still / no depth (proprio-only ablation, the policy is blind)
    python scripts/sim2sim/sim2sim_ssr.py --cfg <cfg> --vx 0 --depth zero
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time

import numpy as np

DEFAULT_CFG = None


def _quat_to_mat(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) -> 3x3 rotation matrix."""
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _pixel_rays(cfg: dict) -> np.ndarray:
    """(36, 36, 3) unit ray directions in the camera frame (+X forward, as in the training caster)."""
    d = cfg["depth"]
    fovy = np.deg2rad(float(d["fovy"]))
    fy = (0.5 * float(d["height"])) / np.tan(0.5 * fovy)
    cx, cy = 0.5 * float(d["width"]), 0.5 * float(d["height"])
    rows, cols = int(d["out"][0]), int(d["out"][1])
    rays = np.zeros((rows, cols, 3), dtype=np.float64)
    for r in range(rows):
        py = float(d["raw_center_y0"]) + float(d["raw_step"]) * r
        for c in range(cols):
            px = float(d["raw_center_x0"]) + float(d["raw_step"]) * c
            v = np.array([1.0, -(px - cx) / fy, -(py - cy) / fy])
            rays[r, c] = v / np.linalg.norm(v)
    return rays


def _bilinear_rays(cfg):
    frames = []
    for dy in (-0.5, 0.5):
        for dx in (-0.5, 0.5):
            depth_cfg = dict(cfg["depth"])
            depth_cfg["raw_center_x0"] += dx
            depth_cfg["raw_center_y0"] += dy
            sample_cfg = {**cfg, "depth": depth_cfg}
            frames.append(_pixel_rays(sample_cfg))
    # The four contributing pixels are precomputed outside the physics loop.
    return frames


def _add_floor(spec, height: float = 0.0) -> None:
    import mujoco

    floor = spec.worldbody.add_body(name="floor", pos=[0.0, 0.0, height])
    floor.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[20.0, 20.0, 0.05],
        rgba=[0.55, 0.55, 0.58, 1.0],
    )


def _add_stairs(spec, rise: float = 0.10, tread: float = 0.30, steps: int = 8) -> None:
    """A straight flight in front of the robot (+x), matching the SSR level-0 stair geometry."""
    import mujoco

    body = spec.worldbody.add_body(name="stairs", pos=[0.0, 0.0, 0.0])
    for i in range(steps):
        body.add_geom(
            name=f"step_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[1.0 + tread * (i + 0.5), 0.0, rise * (i + 0.5)],
            size=[tread / 2, 0.9, rise * (i + 0.5)],
            rgba=[0.62, 0.62, 0.66, 1.0],
        )


def build_model(cfg: dict, terrain: str):
    """MJCF + floor/stairs, armature and timestep from the deploy cfg."""
    import mujoco

    spec = mujoco.MjSpec.from_file(cfg["mjcf"])
    if cfg.get("format") == "g1-stairs-ssr-bidirectional-deploy-v1":
        for geom in spec.geoms:
            name = geom.name or ""
            if "_foot" in name and name.endswith("_collision"):
                geom.pos[2] = -0.025
                geom.priority = 0
                geom.friction = [0.6, 0.005, 0.0001]
    _add_floor(spec)
    if terrain == "stairs":
        _add_stairs(spec)
    model = spec.compile()
    model.opt.timestep = float(cfg["physics_dt"])
    model.opt.iterations = 8
    armature = np.asarray(cfg["armature"], dtype=np.float64)
    for joint_name, arm in zip(cfg["joint_names"], armature, strict=True):
        jid = model.joint(joint_name).id
        adr = model.jnt_dofadr[jid]
        model.dof_armature[adr] = arm
    return model


class Robot:
    """Joint bookkeeping for one G1: policy order -> qpos/qvel addresses."""

    def __init__(self, model, cfg: dict):
        self.model = model
        self.names = list(cfg["joint_names"])
        self.qpos_adr = np.array([model.joint(n).qposadr[0] for n in self.names])
        self.dof_adr = np.array([model.joint(n).dofadr[0] for n in self.names])
        base = model.joint("floating_base_joint")
        self.base_qpos = int(base.qposadr[0])
        self.base_dof = int(base.dofadr[0])
        self.default = np.asarray(cfg["default_joint_pos"], dtype=np.float64)
        self.scale = np.asarray(cfg["action_scale"], dtype=np.float64)
        self.kp = np.asarray(cfg["kp"], dtype=np.float64)
        self.kd = np.asarray(cfg["kd"], dtype=np.float64)
        self.effort = np.asarray(cfg["effort_limit"], dtype=np.float64)
        self.torso = model.body("torso_link").id

    # -- state readout -------------------------------------------------------------
    def q(self, data) -> np.ndarray:
        return data.qpos[self.qpos_adr].copy()

    def qd(self, data) -> np.ndarray:
        return data.qvel[self.dof_adr].copy()

    def base_pose(self, data):
        qpos = data.qpos[self.base_qpos : self.base_qpos + 7]
        return qpos[:3].copy(), qpos[3:7].copy()

    def proprio(self, data, command: np.ndarray, prev_action: np.ndarray) -> np.ndarray:
        """96-dim frame exactly as ``instinct_mj.rl.stairs_ssr.mdp.proprio``."""
        _, quat = self.base_pose(data)
        rot = _quat_to_mat(quat)
        ang_vel_b = data.qvel[self.base_dof + 3 : self.base_dof + 6].copy()  # body frame (mjlab)
        gravity_b = rot.T @ np.array([0.0, 0.0, -1.0])
        joint_pos = self.q(data) - self.default
        joint_vel = (self.qd(data) - 0.0) * 0.05
        return np.concatenate(
            (ang_vel_b * 0.25, gravity_b, command, joint_pos, joint_vel, prev_action)
        ).astype(np.float32)

    def pd(self, data, q_target: np.ndarray) -> np.ndarray:
        tau = self.kp * (q_target - self.q(data)) - self.kd * self.qd(data)
        return np.clip(tau, -self.effort, self.effort)


def depth_image(model, data, robot: Robot, rays_cam: np.ndarray, cfg: dict) -> np.ndarray:
    """36x36 ``distance_to_image_plane`` (m) by ray casting, as the sparse training camera."""
    import mujoco

    d = cfg["depth"]
    body_pos = data.xpos[robot.torso].copy()
    body_mat = data.xmat[robot.torso].reshape(3, 3).copy()
    cam_pos = body_pos + body_mat @ np.asarray(d["pos"], dtype=np.float64)
    cam_mat = body_mat @ _quat_to_mat(np.asarray(d["quat"], dtype=np.float64))
    rows, cols, _ = rays_cam.shape
    out = np.full((rows, cols), float(d["max_distance"]), dtype=np.float32)
    geom = np.zeros(1, dtype=np.int32)
    min_dist = float(d["min_distance"])
    max_dist = float(d["max_distance"])
    # ``rejected_hit_behavior: continue`` (training cfg): a hit closer than ``min_distance`` -- e.g.
    # the robot's own head, which is *not* covered by ``bodyexclude`` (that is only the camera frame
    # body) -- is rejected and the ray restarts from the hit point, up to ``mesh_filter_max_hops``.
    hops = 6
    eps = 1e-3
    for r in range(rows):
        for c in range(cols):
            v_cam = rays_cam[r, c]
            v_world = cam_mat @ v_cam
            pnt = cam_pos
            travelled = 0.0
            for _ in range(hops):
                dist = mujoco.mj_ray(model, data, pnt, v_world, None, 1, robot.torso, geom)
                if dist < 0.0:
                    travelled = -1.0
                    break
                travelled += dist
                if dist > min_dist:
                    break
                pnt = pnt + v_world * (dist + eps)  # skip the rejected surface
            if travelled < 0.0:
                continue
            z = travelled * v_cam[0]  # projection on the camera +X axis
            out[r, c] = float(np.clip(z, 0.0, max_dist))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cfg", default=DEFAULT_CFG, required=DEFAULT_CFG is None,
                    help="deploy_ssr.yaml written next to the ONNX (see make_deploy_cfg.py)")
    ap.add_argument("--onnx", default=None, help="override the policy path (default: <cfg dir>/ssr_policy.onnx)")
    ap.add_argument("--terrain", default="flat", choices=["flat", "stairs"])
    ap.add_argument("--viewer", default="native", choices=["native", "none"])
    ap.add_argument("--depth", default="ray", choices=["ray", "zero"], help="zero = blind ablation (2.5 m)")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--vx", type=float, default=0.6)
    ap.add_argument("--reverse-at", type=float, help="seconds of forward motion before the hold")
    ap.add_argument("--hold", type=float, default=0.5, help="seconds at zero command before reversing")
    ap.add_argument("--backward-vx", type=float, default=-0.25)
    ap.add_argument("--vy", type=float, default=0.0)
    ap.add_argument("--yaw", type=float, default=0.0, help="yaw-rate command (rad/s)")
    ap.add_argument("--ramp", type=float, default=0.0, help="seconds to ramp the command in (0 = step)")
    ap.add_argument("--print-every", type=int, default=25, help="control steps between status lines")
    ap.add_argument("--reset-below", type=float, default=0.25, help="re-init the robot when the base drops below this z")
    ap.add_argument("--dry-run", action="store_true", help="zero actions instead of running the ONNX (smoke test)")
    args = ap.parse_args(argv)
    if args.reverse_at is not None and (
        args.reverse_at < 0 or args.hold < 0 or args.vx <= 0 or args.backward_vx >= 0
    ):
        ap.error("round trips require forward vx > 0, backward vx < 0 and nonnegative times")

    import mujoco
    import onnxruntime as ort
    import yaml

    with open(args.cfg, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    onnx_path = args.onnx or os.path.join(os.path.dirname(os.path.abspath(args.cfg)), cfg["policy"])
    if not os.path.isfile(onnx_path):
        raise SystemExit(f"[sim2sim] policy not found: {onnx_path}")
    session = None if args.dry_run else ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    model = build_model(cfg, args.terrain)
    data = mujoco.MjData(model)
    robot = Robot(model, cfg)
    rays_cam = _pixel_rays(cfg)
    bidirectional = cfg.get("format") == "g1-stairs-ssr-bidirectional-deploy-v1"
    bilinear_rays = _bilinear_rays(cfg) if bidirectional else None
    limits = cfg["command_ranges"]["limits"]
    command = np.array(
        [
            float(np.clip(args.vx, -limits.get("lin_vel_x", 1.2), limits.get("lin_vel_x", 1.2))),
            float(np.clip(args.vy, -limits.get("lin_vel_y", 0.4), limits.get("lin_vel_y", 0.4))),
            float(np.clip(args.yaw, -limits.get("ang_vel_z", 1.2), limits.get("ang_vel_z", 1.2))),
        ],
        dtype=np.float32,
    )

    def reset() -> None:
        mujoco.mj_resetData(model, data)
        data.qpos[robot.base_qpos : robot.base_qpos + 3] = [0.0, 0.0, float(cfg["base_height"])]
        data.qpos[robot.base_qpos + 3 : robot.base_qpos + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[robot.qpos_adr] = robot.default
        data.qvel[:] = 0.0
        data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(model, data)

    reset()
    history = collections.deque([np.zeros(96, dtype=np.float32)] * int(cfg["obs"]["history"]),
                                maxlen=int(cfg["obs"]["history"]))
    prev_action = np.zeros(len(robot.names), dtype=np.float32)
    hidden = np.zeros(int(cfg["hidden_size"]), dtype=np.float32)
    q_target = robot.default.copy()

    viewer = None
    if args.viewer == "native":
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.distance = 2.5
        viewer.cam.elevation = -15.0
        viewer.cam.azimuth = 135.0

    physics_dt = float(cfg["physics_dt"])
    control_dt = float(cfg["control_dt"])
    decimation = max(1, int(round(control_dt / physics_dt)))
    n_control = int(round(args.seconds / control_dt))
    print(
        f"[sim2sim] {os.path.basename(onnx_path)} | {args.terrain} | depth={args.depth} | "
        f"control {1.0 / control_dt:.0f} Hz (decimation {decimation}) | command {command.tolist()}"
    )
    start = time.perf_counter()
    fallen_at = None
    for step in range(n_control):
        ramp = 1.0 if args.ramp <= 0.0 else min(1.0, (step * control_dt) / args.ramp)
        elapsed = step * control_dt
        cmd_now = command * ramp
        if args.reverse_at is not None and elapsed >= args.reverse_at:
            cmd_now[:] = 0
            if elapsed >= args.reverse_at + args.hold:
                cmd_now[0] = np.clip(args.backward_vx, -limits.get("lin_vel_x", 1.2), 0)
        obs96 = robot.proprio(data, cmd_now, prev_action)
        history.append(obs96)
        if args.depth == "ray":
            if bilinear_rays is None:
                depth = depth_image(model, data, robot, rays_cam, cfg)
            else:
                depth = np.mean(
                    [depth_image(model, data, robot, rays, cfg) for rays in bilinear_rays], axis=0
                )
        else:
            depth = np.full(tuple(cfg["depth"]["out"]), float(cfg["depth"]["max_distance"]), dtype=np.float32)
        if bidirectional:
            depth = depth / float(cfg["depth"]["max_distance"])
        if session is not None:
            feed = {
                "proprio_history": np.stack(history)[None].astype(np.float32),
                "depth": depth[None, None].astype(np.float32),
                "hidden_in": hidden[None].astype(np.float32),
            }
            action, hidden_out = session.run(["action", "hidden_out"], feed)
            action = action[0].astype(np.float32)
            hidden = hidden_out[0].astype(np.float32)
        else:
            action = np.zeros(len(robot.names), dtype=np.float32)
        prev_action = action
        q_target = robot.default + robot.scale * action

        for _ in range(decimation):
            data.qfrc_applied[robot.dof_adr] = robot.pd(data, q_target)
            mujoco.mj_step(model, data)

        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()

        base_z = float(data.qpos[robot.base_qpos + 2])
        if base_z < args.reset_below:
            fallen_at = fallen_at or step
            reset()
            history = collections.deque([np.zeros(96, dtype=np.float32)] * int(cfg["obs"]["history"]),
                                        maxlen=int(cfg["obs"]["history"]))
            prev_action = np.zeros(len(robot.names), dtype=np.float32)
            hidden = np.zeros(int(cfg["hidden_size"]), dtype=np.float32)
            q_target = robot.default.copy()
            print(f"[sim2sim] step {step}: base z {base_z:.2f} < {args.reset_below}: re-initialised")
        elif args.print_every > 0 and step % args.print_every == 0:
            base = data.qpos[robot.base_qpos : robot.base_qpos + 3]
            print(
                f"[sim2sim] {step * control_dt:5.2f}s  base ({base[0]:+.2f}, {base[1]:+.2f}, {base[2]:.2f})  "
                f"cmd ({cmd_now[0]:+.2f}, {cmd_now[1]:+.2f}, {cmd_now[2]:+.2f})  "
                f"|a|max {np.abs(action).max():.2f}"
            )

    if viewer is not None:
        viewer.close()
    wall = time.perf_counter() - start
    print(
        f"[sim2sim] done: {n_control} control steps ({n_control * control_dt:.1f} s sim) in {wall:.1f} s "
        f"({n_control * control_dt / max(wall, 1e-6):.2f}x realtime)"
        + (f"; first fall at step {fallen_at}" if fallen_at is not None else "; no fall")
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
