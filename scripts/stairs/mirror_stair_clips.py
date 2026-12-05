"""Mirror retargeted stair clips left<->right (sagittal-plane reflection).

The 24 clips under ``assets/motion_reference/stairs/{UP,DOWN}`` are all named ``_R_`` (right foot
starts), so the AMP style prior only ever shows one lead leg. This script produces the mirror image of
each clip so the discriminator sees both leads. Conventions (verified against the G1 joint axes):

* base position:      (x, y, z)      -> (x, -y, z)
* base quaternion:    (w, x, y, z)   -> (w, -x, y, -z)     (roll and yaw flip, pitch is preserved)
* joints:             swap left_<j> <-> right_<j>; then negate the x- and z-axis joints
                      (roll / yaw), keep the y-axis (pitch) joints.

Usage::

    python scripts/stairs/mirror_stair_clips.py --src assets/motion_reference/stairs/UP \
        --dst assets/motion_reference/stairs/UP --suffix _L_
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# G1 joints whose axes are x (roll) or z (yaw): these flip sign under a sagittal reflection.
NEGATE = (
    "hip_roll", "hip_yaw", "ankle_roll",
    "shoulder_roll", "shoulder_yaw", "wrist_roll", "wrist_yaw",
    "waist_roll", "waist_yaw",
)
KEEP = ("hip_pitch", "knee", "ankle_pitch", "shoulder_pitch", "elbow", "wrist_pitch", "waist_pitch")


def mirror_joint_name(name: str) -> str:
    if name.startswith("left_"):
        return "right_" + name[len("left_"):]
    if name.startswith("right_"):
        return "left_" + name[len("right_"):]
    return name


def joint_sign(name: str) -> float:
    base = name.split("left_")[-1].split("right_")[-1]
    for key in NEGATE:
        if base.startswith(key) or f"_{key}" in base:
            return -1.0
    for key in KEEP:
        if base.startswith(key) or f"_{key}" in base:
            return 1.0
    raise ValueError(f"unknown joint axis for {name}; add it to NEGATE/KEEP")


def mirror_clip(src: Path, dst: Path) -> None:
    d = np.load(src, allow_pickle=True)
    names = [str(x) for x in d["joint_names"]]
    out_names = [mirror_joint_name(n) for n in names]
    out_pos = np.empty_like(d["joint_pos"])
    for j, name in enumerate(names):
        tgt = out_names.index(mirror_joint_name(name))
        out_pos[:, tgt] = joint_sign(name) * d["joint_pos"][:, j]

    base_pos = d["base_pos_w"].copy()
    base_pos[:, 1] *= -1.0
    quat = d["base_quat_w"].copy()          # (w, x, y, z)
    quat[:, 1] *= -1.0
    quat[:, 3] *= -1.0

    np.savez(
        dst,
        framerate=d["framerate"],
        joint_names=np.array(out_names),
        joint_pos=out_pos,
        base_pos_w=base_pos,
        base_quat_w=quat,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--suffix", type=str, default="_L_")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)

    made = 0
    for src in sorted(args.src.glob("*.npz")):
        if f"_{args.suffix.strip('_')}_" in src.name:
            continue                       # already a mirrored clip
        dst = args.dst / src.name.replace("_R_", args.suffix)
        if args.dry_run:
            print(f"[dry] {src.name} -> {dst.name}")
        else:
            mirror_clip(src, dst)
            print(f"[ok ] {dst.name}")
        made += 1
    print(f"mirrored {made} clips into {args.dst}")


if __name__ == "__main__":
    main()
