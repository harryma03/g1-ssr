"""Convert the G1 29-dof parkour AMP CSV motions under ``Datas/`` into the retargetted
npz format consumed by the AMASS motion buffer.

The CSV files under ``Datas/{walk_csv,up_stairs_csv,down_stairs_csv}`` store per-frame
root translation (cm), root Euler XYZ rotation (deg), and 29 joint DOF positions (deg),
with column names ``<joint>_joint_dof``. This script converts each CSV into an npz with
exactly the same keys as ``parkour_motion_without_run_retargetted.npz``:

    framerate   : float          (assumed source framerate, default 120 Hz)
    joint_names : (29,) str      (G1 29-dof sim joint names, ``*_joint``)
    joint_pos   : (N, 29) float32 (radians)
    base_pos_w  : (N, 3)  float32 (meters)
    base_quat_w : (N, 4)  float32 (wxyz quaternion)

It also writes two YAML motion-selection files:

1. ``--datas-yaml``: only the converted ``Datas`` motions (for debugging).
2. ``--existing-yaml`` (default ``parkour_motion_without_run.yaml``): the original parkour
   npz plus the converted motions, with per-file weights balanced so the original parkour
   data and the added walk/up-stairs/down-stairs data each contribute roughly half of the
   expected AMP reference sampling (frame-count-weighted).

After conversion, load the npz files through ``AmassMotion`` (the same code path used by
``train_parkour``) via ``validate_datas_amp.py`` to confirm they satisfy the architecture.
"""

from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import torch
import yaml
from mjlab.utils.lab_api import math as math_utils

# Column layout of the Datas CSV files (same as the soma.csv reader in AmassMotion):
#   [0] Frame, [1:4] root_translate (cm), [4:7] root_rotate (Euler XYZ deg), [7:] 29 dof (deg)
_NUM_ROOT_COLS = 7
_CSV_DOF_SUFFIX = "_joint_dof"
_SIM_JOINT_SUFFIX = "_joint"

# Fallback G1 29-dof joint order (only used if the existing retargetted npz is missing).
_G1_29DOF_JOINT_NAMES = [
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


def _load_existing_joint_names(existing_npz: str) -> list[str]:
    """Read the sim joint-name order from the existing retargetted npz (authoritative)."""
    z = np.load(existing_npz, allow_pickle=True)
    names = [str(n) for n in z["joint_names"].tolist()]
    if len(names) != len(set(names)):
        raise ValueError(f"Duplicate joint names in {existing_npz}: {names}")
    return names


def convert_csv(csv_path: str, joint_names: list[str], framerate: float) -> dict[str, object]:
    """Convert a single Datas CSV into a retargetted-npz compatible motion dict."""
    with open(csv_path, encoding="utf-8-sig") as f:
        header = f.readline().strip().split(",")

    expected_cols = _NUM_ROOT_COLS + len(joint_names)
    if len(header) != expected_cols:
        raise ValueError(
            f"{os.path.basename(csv_path)}: expected {expected_cols} columns "
            f"({_NUM_ROOT_COLS} root + {len(joint_names)} dof), got {len(header)}."
        )

    # Map CSV dof columns to the sim joint order.
    csv_dof_names = [h.replace(_CSV_DOF_SUFFIX, _SIM_JOINT_SUFFIX) for h in header[_NUM_ROOT_COLS:]]
    missing = [j for j in joint_names if j not in csv_dof_names]
    if missing:
        raise ValueError(
            f"{os.path.basename(csv_path)}: missing joints required by the articulation: {missing}"
        )
    if len(set(csv_dof_names)) != len(csv_dof_names):
        raise ValueError(f"{os.path.basename(csv_path)}: duplicate dof columns in the header.")
    order_ids = [csv_dof_names.index(j) for j in joint_names]

    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] != expected_cols:
        raise ValueError(
            f"{os.path.basename(csv_path)}: data has {data.shape[1]} columns but header has {expected_cols}."
        )

    # Root translation: cm -> meters.
    root_trans = torch.as_tensor(data[:, 1:4] * 0.01, dtype=torch.float32)
    # Root rotation: Euler XYZ degrees -> quaternion (w, x, y, z) -- same convention as the
    # existing retargetted npz and the soma.csv reader in AmassMotion.
    euler_xyz = torch.as_tensor(np.deg2rad(data[:, 4:7]), dtype=torch.float32)
    root_quat = math_utils.quat_from_euler_xyz(
        euler_xyz[:, 0], euler_xyz[:, 1], euler_xyz[:, 2]
    )
    # Joints: degrees -> radians, reordered to the sim joint order.
    joint_pos = torch.as_tensor(np.deg2rad(data[:, 7:]), dtype=torch.float32)[:, order_ids]

    motion = {
        "framerate": float(framerate),
        "joint_names": joint_names,
        "joint_pos": joint_pos.numpy(),
        "base_pos_w": root_trans.numpy(),
        "base_quat_w": root_quat.numpy(),
    }
    _sanity_check(motion, os.path.basename(csv_path))
    return motion

    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",

def _sanity_check(motion: dict[str, object], name: str) -> None:
    joint_pos = np.asarray(motion["joint_pos"])
    base_pos_w = np.asarray(motion["base_pos_w"])
    base_quat_w = np.asarray(motion["base_quat_w"])
    for arr, label in ((joint_pos, "joint_pos"), (base_pos_w, "base_pos_w"), (base_quat_w, "base_quat_w")):
        if not np.isfinite(arr).all():
            raise ValueError(f"{name}: NaN/Inf found in {label}.")
    if not np.allclose(np.linalg.norm(base_quat_w, axis=-1), 1.0, atol=1e-4):
        raise ValueError(f"{name}: base_quat_w is not unit norm.")
    if joint_pos.shape[0] == 0:
        raise ValueError(f"{name}: empty motion (0 frames).")


def _write_yaml(path: str, selected_files: list[str], weights: list[float]) -> None:
    data = {"selected_files": selected_files}
    if weights is not None:
        data["weights"] = weights
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"Wrote {path}: {len(selected_files)} files")

    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datas-dir", type=str, default="Datas", help="Root directory of the Datas CSVs.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="/home/aimech/Datasets/datas_walk_stairs_retargetted",
        help="Directory where the converted retargetted npz files are written.",
    )
    parser.add_argument(
        "--datas-yaml",
        type=str,
        default="/home/aimech/Datasets/datas_walk_stairs.yaml",
        help="YAML listing only the converted Datas motions.",
    )
    parser.add_argument(
        "--existing-npz",
        type=str,
        default="/home/aimech/Datasets/parkour_motion_without_run_retargetted.npz",
        help="Existing retargetted npz used for the sim joint-name order and weight balancing.",
    )
    parser.add_argument(
        "--existing-yaml",
        type=str,
        default="/home/aimech/Datasets/parkour_motion_without_run.yaml",
        help="YAML to extend with the converted Datas motions (training selection file).",
    )
    parser.add_argument("--framerate", type=float, default=120.0, help="Assumed CSV source framerate (Hz).")
    parser.add_argument(
        "--subdirs", nargs="+", default=["walk_csv", "up_stairs_csv", "down_stairs_csv"],
        help="Subdirectories under --datas-dir to scan for CSVs.",
    )
    parser.add_argument(
        "--include-mirror", action="store_true", default=True,
        help="Also convert the mirrored (*_M.csv) variants.",
    )
    parser.add_argument("--no-include-mirror", action="store_false", dest="include_mirror")
    parser.add_argument(
        "--target-new-fraction", type=float, default=0.5,
        help="Target expected sampling fraction (frame-count-weighted) of the added Datas motions "
             "when balancing the extended yaml weights.",
    )
    args = parser.parse_args()

    existing_npz_exists = os.path.isfile(args.existing_npz)
    joint_names = (
        _load_existing_joint_names(args.existing_npz) if existing_npz_exists else list(_G1_29DOF_JOINT_NAMES)
    )
    print(f"Sim joint order ({len(joint_names)}): {joint_names}")

    csv_files: list[str] = []
    for subdir in args.subdirs:
        csv_files.extend(sorted(glob.glob(os.path.join(args.datas_dir, subdir, "*.csv"))))
    if not args.include_mirror:
        csv_files = [f for f in csv_files if not os.path.basename(f).endswith("_M.csv")]
    if not csv_files:
        raise SystemExit(f"No CSV files found under {args.datas_dir} subdirs {args.subdirs}.")
    print(f"Found {len(csv_files)} CSV files to convert.")

    os.makedirs(args.out_dir, exist_ok=True)
    new_rel_names: list[str] = []
    new_frames = 0
    for csv_path in csv_files:
        motion = convert_csv(csv_path, joint_names, args.framerate)
        # NOTE: AmassMotion._read_motion_file dispatches on the file suffix, so the
        # converted files MUST end with "retargetted.npz"/"retargeted.npz".
        out_name = os.path.splitext(os.path.basename(csv_path))[0] + "_retargetted.npz"
        out_path = os.path.join(args.out_dir, out_name)
        np.savez(out_path, **motion)
        rel = os.path.relpath(out_path, os.path.dirname(args.existing_yaml))
        new_rel_names.append(rel)
        new_frames += int(np.asarray(motion["joint_pos"]).shape[0])
        print(f"  {out_name}: {int(np.asarray(motion['joint_pos']).shape[0])} frames")

    # YAML with only the converted motions.
    _write_yaml(args.datas_yaml, new_rel_names, [1.0] * len(new_rel_names))

    # Extend the training selection yaml.
    if os.path.isfile(args.existing_yaml):
        with open(args.existing_yaml) as f:
            yaml_data = yaml.safe_load(f) or {}
        old_files = list(yaml_data.get("selected_files", []))
        old_weights = yaml_data.get("weights")
        # Idempotency: drop entries that are already among the newly converted motions,
        # keeping the weights aligned with the remaining files.
        if old_weights and len(old_weights) == len(old_files):
            pairs = [(f, w) for f, w in zip(old_files, old_weights) if f not in new_rel_names]
            old_files = [p[0] for p in pairs]
            old_weights = [p[1] for p in pairs]
        else:
            old_files = [f for f in old_files if f not in new_rel_names]
            old_weights = None
        if old_files:
            old_frames = 0
            if existing_npz_exists:
                old_frames = int(np.load(args.existing_npz, allow_pickle=True)["joint_pos"].shape[0])
            if old_weights and len(old_weights) == len(old_files):
                # Weights already configured for the existing files (e.g. from a previous
                # balanced run): keep them unchanged for idempotency and append the new motions.
                balance_w = float(old_weights[0])
                weights = list(old_weights) + [1.0] * len(new_rel_names)
            else:
                # Balance: expected frames from the original parkour data == target fraction of total.
                if old_frames > 0 and new_frames > 0:
                    balance_w = (1.0 - args.target_new_fraction) * new_frames / (
                        args.target_new_fraction * old_frames
                    )
                else:
                    balance_w = 1.0
                weights = [balance_w] + [1.0] * len(new_rel_names)
            selected_files = old_files + new_rel_names
        else:
            selected_files = new_rel_names
            weights = [1.0] * len(new_rel_names)
        _write_yaml(args.existing_yaml, selected_files, weights)
        print(
            f"Extended {args.existing_yaml}: {len(old_files)} original + {len(new_rel_names)} new motions. "
            f"balance weight for original = {balance_w:.2f}, new total frames = {new_frames}."
        )
    else:
        _write_yaml(args.existing_yaml, new_rel_names, [1.0] * len(new_rel_names))
        print(f"Created {args.existing_yaml} from scratch (no existing selection file found).")

    print(
        f"\nDone. Converted {len(csv_files)} motions, {new_frames} frames @ {args.framerate} Hz "
        f"into {args.out_dir}."
    )


if __name__ == "__main__":
    main()
