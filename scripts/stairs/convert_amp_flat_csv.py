"""Convert the AMP_mjlab-style flat CSVs into this repo's retargeted-motion NPZ format.

CSV layout (no header, 36 columns): base_pos_w(3) | base_quat_w **xyzw**(4) | joint_pos(29).
Output NPZ keys must match what ``amass_motion._read_retargetted_motion_file`` expects:
``framerate``, ``joint_names``, ``joint_pos``, ``base_pos_w``, ``base_quat_w`` (wxyz).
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


def convert(src: str, dst: str, framerate: float, joint_names: list[str]) -> None:
    a = np.loadtxt(src, delimiter=",", dtype=np.float32)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[1] != 36:
        raise ValueError(f"{src}: expected 36 columns, got {a.shape[1]}")
    pos = a[:, 0:3]
    qx, qy, qz, qw = a[:, 3], a[:, 4], a[:, 5], a[:, 6]
    quat = np.stack((qw, qx, qy, qz), -1)  # xyzw -> wxyz
    joint_pos = a[:, 7:36]
    np.savez(
        dst,
        framerate=np.float64(framerate),
        joint_names=np.array(joint_names),
        joint_pos=joint_pos.astype(np.float32),
        base_pos_w=pos.astype(np.float32),
        base_quat_w=quat.astype(np.float32),
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input-dir", default="assets/motion_reference/flat")
    p.add_argument("--output-dir", default="assets/motion_reference/flat_npz")
    p.add_argument("--framerate", type=float, default=120.0)
    args = p.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    names = g1_joint_order()
    files = sorted(glob.glob(os.path.join(args.input_dir, "*.csv")))
    for f in files:
        out = os.path.join(args.output_dir, os.path.basename(f).replace(".csv", ".npz"))
        convert(f, out, args.framerate, names)
        print(f"{os.path.basename(f)} -> {os.path.basename(out)}")
    print(f"converted {len(files)} files at {args.framerate:g} Hz")


if __name__ == "__main__":
    main()
