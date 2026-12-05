"""Architecture-level validation for the converted ``Datas`` AMP motions.

Loads the converted retargetted npz files through the exact same code path used by
``train_parkour`` (``AmassMotion`` + ``MotionReferenceManager`` kinematics), checks the
resulting ``MotionSequence`` data, and smoke-tests env assignment / reset / reference fill.

Usage:
    .venv/bin/python -m instinct_mj.scripts.supermimic.validate_datas_amp \
        --yaml /home/aimech/Datasets/parkour_motion_without_run.yaml
"""

from __future__ import annotations

import argparse
import os
import xml.etree.ElementTree as ET

import pytorch_kinematics as pk
import torch
from mjlab.utils.lab_api import math as math_utils

from instinct_mj.assets.unitree_g1 import G1_MJCF_PATH
from instinct_mj.motion_reference.motion_files.amass_motion import AmassMotion
from instinct_mj.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg
from instinct_mj.motion_reference.utils import motion_interpolate_bilinear
from instinct_mj.utils.pytorch_kinematics_compat import patch_mjcf_joint_type_map

# Same link set as the parkour motion_reference_cfg (used for FK output).
LINK_OF_INTERESTS = [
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
]

G1_29DOF_JOINT_NAMES = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

class FakeArticulationView:
    """Minimal articulation view exposing what AmassMotion reads at init."""

    def __init__(self) -> None:
        self.joint_names = G1_29DOF_JOINT_NAMES
        self.num_joints = len(G1_29DOF_JOINT_NAMES)
        limits = torch.tensor([[-3.14] * 29, [3.14] * 29]).unsqueeze(0)  # (1, 29, 2)
        self.data = type("Data", (), {"joint_pos_limits": limits})()


def build_fk_func(device: torch.device):
    """Build the same forward-kinematics callable the manager constructs."""
    with open(G1_MJCF_PATH) as f:
        model_content = f.read()
    mjcf_root = ET.fromstring(model_content)
    for parent in mjcf_root.iter():
        for child in list(parent):
            child_tag = child.tag.split("}")[-1] if isinstance(child.tag, str) else child.tag
            if child_tag == "freejoint":
                parent.remove(child)
                continue
            if child_tag == "joint":
                joint_type = child.attrib.get("type", "hinge").lower()
                if joint_type in ("free", "ball"):
                    parent.remove(child)
    worldbody = mjcf_root.find("worldbody")
    if worldbody is not None:
        root_body = worldbody.find("body")
        if root_body is not None:
            root_body.set("pos", "0 0 0")
            if "quat" in root_body.attrib:
                root_body.set("quat", "1 0 0 0")
            if "euler" in root_body.attrib:
                root_body.set("euler", "0 0 0")
            if "axisangle" in root_body.attrib:
                root_body.set("axisangle", "0 0 1 0")
    model_content = ET.tostring(mjcf_root, encoding="unicode")
    prev_cwd = os.getcwd()
    os.chdir(os.path.dirname(os.path.abspath(G1_MJCF_PATH)))
    patch_mjcf_joint_type_map()
    chain = pk.build_chain_from_mjcf(model_content).to(dtype=torch.float, device=device)
    os.chdir(prev_cwd)

    joint_order_sim_to_pk = []
    for joint_name in chain.get_joint_parameter_names():
        if joint_name not in G1_29DOF_JOINT_NAMES:
            raise RuntimeError(f"Chain joint {joint_name} not found in sim joint names.")
        joint_order_sim_to_pk.append(G1_29DOF_JOINT_NAMES.index(joint_name))
    joint_order_sim_to_pk = torch.tensor(joint_order_sim_to_pk, device=device, dtype=torch.long)

    def fk_func(joint_pos: torch.Tensor) -> torch.Tensor:
        input_device = joint_pos.device
        joint_pos = joint_pos.to(device)
        all_link_poses = chain.forward_kinematics(joint_pos[:, joint_order_sim_to_pk])
        out = torch.zeros(joint_pos.shape[0], len(LINK_OF_INTERESTS), 7, device=device)
        for link_idx, link_name in enumerate(LINK_OF_INTERESTS):
            pose_mat = all_link_poses[link_name].get_matrix().reshape(-1, 4, 4)
            out[:, link_idx, :3] = pose_mat[:, :3, 3]
            out[:, link_idx, 3:] = math_utils.quat_from_matrix(pose_mat[:, :3, :3])
        return out.to(input_device)

    return fk_func


def run_env_smoke(device: str) -> None:
    """Build the real parkour env (motion_reference manager included) and step it briefly.

    ``device`` must be a string (e.g. ``"cuda:0"``), exactly like ``instinct_rl``'s train
    script passes it; warp >= 1.18 rejects ``torch.device`` objects.
    """
    import instinct_mj.tasks  # noqa: F401  (register the tasks)
    from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_vecenv_cls

    task = "Instinct-Parkour-Target-Amp-SuperMimic-G1-v0"
    cfg = load_env_cfg(task, play=False)
    cfg.seed = 7
    cfg.scene.num_envs = 4
    cfg.curriculum = {}
    cfg.monitors = {}
    torch.manual_seed(7)
    env = load_env_cls(task)(cfg=cfg, device=device, render_mode=None)
    vec = load_vecenv_cls(task)(env, policy_group="policy", critic_group="critic")
    env_ = vec.unwrapped
    print(f"[env-smoke] env built, step_dt = {env_.step_dt}")

    obs, infos = vec.reset()
    print(f"[env-smoke] reset done, obs keys: {list(obs.keys()) if isinstance(obs, dict) else type(obs).__name__}")

    # Locate the motion-reference manager sensor.
    sensors = getattr(env_.scene, "sensors", None) or {}
    mr = sensors.get("motion_reference")
    if mr is None:
        # Fallback: look through the env attribute namespace.
        mr = getattr(env_, "motion_reference", None)
    assert mr is not None, "motion_reference sensor not found in the built env."

    # Step a few frames and inspect the AMP reference data.
    num_envs = int(cfg.scene.num_envs)
    action = torch.zeros((num_envs, 29), device=device)
    for i in range(30):
        obs, _, _, _ = vec.step(action)
    ref = mr.reference_frame
    joint_pos = getattr(ref.joint_pos, "concatenated_tensor", ref.joint_pos)
    base_pos = getattr(ref.base_pos_w, "concatenated_tensor", ref.base_pos_w)
    base_quat = getattr(ref.base_quat_w, "concatenated_tensor", ref.base_quat_w)
    assert torch.isfinite(joint_pos).all() and torch.isfinite(base_pos).all()
    assert (base_quat.norm(dim=-1) - 1.0).abs().max() < 1e-3
    print(f"[env-smoke] AMP reference joint_pos range: {joint_pos.min():.3f} .. {joint_pos.max():.3f} rad")
    print(f"[env-smoke] AMP reference base z range: {base_pos[..., 2].min():.3f} .. {base_pos[..., 2].max():.3f} m")
    print(f"[env-smoke] 30 steps executed, reference data finite and valid.")
    print("\n[env-smoke] PASSED")



def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaml",
        type=str,
        default="/home/aimech/Datasets/parkour_motion_without_run.yaml",
        help="YAML motion-selection file to validate (extended parkour yaml or datas-only yaml).",
    )
    parser.add_argument("--dataset-dir", type=str, default="/home/aimech/Datasets")
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--env-smoke", action="store_true", default=False,
        help="Build the real parkour env (with the extended AMP yaml) and step it briefly.",
    )
    args = parser.parse_args()

    if args.env_smoke:
        run_env_smoke(args.device)
        return
    device = torch.device(args.device)
    cfg = AmassMotionCfg(
        path=args.dataset_dir,
        filtered_motion_selection_filepath=args.yaml,
        retargetting_func=None,
        motion_start_from_middle_range=[0.0, 0.9],
        motion_start_height_offset=0.0,
        ensure_link_below_zero_ground=False,
        buffer_device="cpu",
        motion_interpolate_func=motion_interpolate_bilinear,
        velocity_estimation_method="frontward",
        motion_target_framerate=50.0,
    )

    fk_func = build_fk_func(device)
    buffer = AmassMotion(
        cfg,
        articulation_view=FakeArticulationView(),
        link_of_interests=LINK_OF_INTERESTS,
        forward_kinematics_func=fk_func,
        device=device,
    )
    print(f"[validate] trajectories in selection yaml: {buffer.num_trajectories}")

    buffer.enable_trajectories()
    seqs = buffer._all_motion_sequences
    n = seqs.buffer_length.shape[0]
    print(f"[validate] loaded motion sequences: {n}")
    lengths = seqs.buffer_length
    framerates = seqs.framerate
    joint_pos = seqs.joint_pos
    base_pos = seqs.base_pos_w
    base_quat = seqs.base_quat_w
    joint_vel = seqs.joint_vel
    base_lin_vel = seqs.base_lin_vel_w
    base_ang_vel = seqs.base_ang_vel_w

    assert n > 0, "No motion sequences loaded."
    assert joint_pos.shape[1] == 29, f"joint_pos num_joints = {joint_pos.shape[1]}"
    assert lengths.min() > 0, "Empty motion found."
    print(f"[validate] per-motion frames: min {lengths.min()}, max {lengths.max()}, total {lengths.sum()}")
    print(f"[validate] framerates: {framerates.unique().tolist()}")

    for label, tensor in (
        ("joint_pos", joint_pos), ("base_pos_w", base_pos), ("base_quat_w", base_quat),
        ("joint_vel", joint_vel), ("base_lin_vel_w", base_lin_vel), ("base_ang_vel_w", base_ang_vel),
    ):
        # MotionSequence data tensors are ConcatBatchTensor; unwrap to the concatenated view.
        flat = getattr(tensor, "concatenated_tensor", tensor)
        assert torch.isfinite(flat).all(), f"NaN/Inf in {label}."
    flat_quat = getattr(base_quat, "concatenated_tensor", base_quat)
    quat_norm = flat_quat.norm(dim=-1)
    assert (quat_norm - 1.0).abs().max() < 1e-3, f"base_quat_w not unit norm, max dev {(quat_norm - 1).abs().max()}"
    flat_pos = getattr(base_pos, "concatenated_tensor", base_pos)
    flat_jp = getattr(joint_pos, "concatenated_tensor", joint_pos)
    flat_blv = getattr(base_lin_vel, "concatenated_tensor", base_lin_vel)
    print(f"[validate] base z range: {flat_pos[..., 2].min():.3f} .. {flat_pos[..., 2].max():.3f} m")
    print(f"[validate] joint_pos range: {flat_jp.min():.3f} .. {flat_jp.max():.3f} rad")
    print(
        f"[validate] base lin vel magnitude p95: "
        f"{flat_blv.norm(dim=-1).float().quantile(0.95):.3f} m/s"
    )

    # Smoke test env assignment / reset / reference fill.
    num_envs = 16
    buffer.set_env_ids_assignments(slice(0, num_envs))
    env_ids = torch.arange(num_envs)
    sym_mask = torch.zeros(num_envs, dtype=torch.bool)
    buffer.reset(env_ids, sym_mask)
    buffer._sample_assigned_env_starting_stub()
    from instinct_mj.motion_reference import MotionReferenceState

    state = MotionReferenceState.make_empty(
        num_envs, num_joints=29, num_links=len(LINK_OF_INTERESTS), device=device
    )
    buffer.fill_init_reference_state(env_ids, torch.zeros(num_envs, 3, device=device), state)
    assert torch.isfinite(state.joint_pos).all() and torch.isfinite(state.base_pos_w).all()
    print("[validate] fill_init_reference_state OK")
    print(
        f"[validate] sampled start times range: "
        f"{buffer.motion_buffer_start_time_s.min():.3f} .. {buffer.motion_buffer_start_time_s.max():.3f} s"
    )

    print("\n[validate] PASSED")


if __name__ == "__main__":
    main()
