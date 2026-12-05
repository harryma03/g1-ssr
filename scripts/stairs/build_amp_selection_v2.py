"""Build the AMP selection table from the current on-disk layout.

Groups (one reference-sampling group per terrain column):
  flat  -> assets/motion_reference/flat_npz/*.npz      (converted from the AMP_mjlab CSVs)
  up    -> assets/motion_reference/stairs/UP/*.npz
  down  -> assets/motion_reference/stairs/DOWN/*.npz
The old parkour clip is intentionally NOT used any more.
"""

from __future__ import annotations

import argparse
import collections
import glob
import os

import yaml

ROOT = "assets/motion_reference"

# Clips that must stay on disk but must NOT be sampled (2026-11-19 13:35):
#   * ``walk_backward_*``: the flat command range is now 0.3..1.1 m/s forward only, so backward walking
#     is a style the policy can never be asked to reproduce. Keeping it in the flat group would make the
#     discriminator separate real/fake on "walks backwards" alone -- an unreachable dimension that only
#     lowers the style reward it can give for the forward gait we actually train.
EXCLUDE = (
    "flat_npz/walk_backward_loop_001__A022_amp_flat.npz",
    "flat_npz/walk_backward_loop_001__A024_amp_flat.npz",
    # ``walk_sideway_left`` (0.54 m/s lateral, 14.3 s): flat commands have lin_vel_y = 0, so sideways
    # motion is unreachable in that group -- the discriminator could separate real/fake on the lateral
    # channel alone, which only lowers the style reward it can give for the forward gait. Removal is the
    # user's choice (2026-11-19 13:45); the alternative was to enable lateral flat commands instead.
    "flat_npz/walk_sideway_left_loop_002__A021_amp_flat.npz",
)
SOURCES = {
    "flat": "flat_npz/*.npz",
    # 2026-11-19 13:05: the walk clips only cover 0.25-0.42 m/s, while the stair command law samples
    # 0-1.2 m/s. The ``stairs_jog`` sets (converted from InstinctLab/Data/G1AMP/jog, 6 complete L/R
    # mirror pairs each, 0.34-0.65 m/s) extend the style coverage to the upper half of the command band.
    "up": ["stairs/UP/*.npz", "stairs_jog/UP/*.npz"],
    "down": ["stairs/DOWN/*.npz", "stairs_jog/DOWN/*.npz"],
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(ROOT, "stairs_amp_selection.yaml"))
    args = p.parse_args()
    files: list[str] = []
    groups: list[str] = []
    for group, patterns in SOURCES.items():
        if isinstance(patterns, str):
            patterns = [patterns]
        for pattern in patterns:
            for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
                rel = os.path.relpath(path, ROOT)
                if rel in EXCLUDE:
                    continue
                files.append(rel)
                groups.append(group)
    if not files:
        raise RuntimeError("no motion files found")
    per_group = collections.Counter(groups)
    weights = [1.0 / per_group[g] / len(per_group) for g in groups]
    table = {"selected_files": files, "motion_weights": weights, "motion_groups": groups}
    with open(args.out, "w", encoding="utf-8") as f:
        yaml.safe_dump(table, f, sort_keys=False)
    print(f"wrote {args.out}: {len(files)} files  {dict(per_group)}")


if __name__ == "__main__":
    main()
