"""Convert the ``InstinctLab/Data/G1AMP`` style CSVs into the retargeted-motion NPZ format.

This source layout differs from the AMP_mjlab flat CSVs handled by ``convert_amp_flat_csv.py``:

* it carries a **header row** (``Frame,root_translateX,...``);
* the base pose is ``pos`` in **centimetres** plus **Euler angles in degrees** (roll, pitch, yaw),
  not a quaternion;
* the 29 joint columns are in **degrees**.

Output keys match ``amass_motion._read_retargetted_motion_file``:
``framerate``, ``joint_names``, ``joint_pos`` (rad), ``base_pos_w`` (m), ``base_quat_w`` (wxyz).

Usage::

    python scripts/stairs/convert_g1amp_euler_csv.py \
        --input-dir /path/UpStairs_jog --output-dir assets/motion_reference/stairs_jog/UP
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np

G1_XML = "/home/aimech/Project/unitree/AMP_mjlab/src/assets/robots/unitree_g1/xmls/g1.xml"


def g1_joint_order() -> list[str]:
    order = re.findall(r'<joint[^>]*name="([^"]+)"', open(G1_XML, errors="ignore").read())
    if len(order) != 29:
        raise RuntimeError(f"expected 29 G1 joints, got {len(order)}")
    return order


def euler_deg_to_quat_wxyz(roll_deg, pitch_deg, yaw_deg) -> np.ndarray:
    """RPY (extrinsic x-y-z, degrees) -> quaternion (w, x, y, z)."""
    r = np.deg2rad(roll_deg) * 0.5
    p = np.deg2rad(pitch_deg) * 0.5
    y = np.deg2rad(yaw_deg) * 0.5
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    yq = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return np.stack((w, x, yq, z), -1)


def convert(src: str, dst: str, framerate: float, joint_names: list[str], pos_scale: float) -> None:
    a = np.loadtxt(src, delimiter=",", skiprows=1, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[1] != 36:
        raise ValueError(f"{src}: expected 36 columns, got {a.shape[1]}")
    pos_m = a[:, 1:4] * pos_scale
    quat = euler_deg_to_quat_wxyz(a[:, 4], a[:, 5], a[:, 6])
    joint_rad = np.deg2rad(a[:, 7:36])
    np.savez(
        dst,
        framerate=np.float64(framerate),
        joint_names=np.array(joint_names),
        joint_pos=joint_rad.astype(np.float32),
        base_pos_w=pos_m.astype(np.float32),
        base_quat_w=quat.astype(np.float32),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--framerate", type=float, default=120.0)
    p.add_argument("--pos-scale", type=float, default=0.01, help="source position units -> metres")
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    names = g1_joint_order()
    made = 0
    for src in sorted(glob.glob(os.path.join(args.input_dir, "*.csv"))):
        stem = os.path.splitext(os.path.basename(src))[0]
        dst = os.path.join(args.output_dir, f"{stem}_g1amp.npz")
        convert(src, dst, args.framerate, names, args.pos_scale)
        made += 1
        print(f"[ok ] {os.path.basename(dst)}")
    print(f"converted {made} clips into {args.output_dir}")


if __name__ == "__main__":
    main()
