"""Build the stairs-task AMP motion-selection table (``assets/motion_reference/stairs_amp_selection.yaml``).

The stairs task mixes three reference-motion groups with a fixed budget:

======================  ================  ===================================================
group                   default budget    matched terrain column (``stairs_env_cfg``)
======================  ================  ===================================================
``flat``                0.30              ``flat``        (perfectly flat ground)
``up``                  0.35              ``stairs_up``   (inverted pyramid stairs)
``down``                0.35              ``stairs_down`` (pyramid stairs)
======================  ================  ===================================================

Why the numbers matter: the terrain generator allocates environments to columns **by proportion**,
so ``flat/stairs_up/stairs_down = 0.30/0.35/0.35`` puts the same fraction of robots on each terrain
as the fraction of reference motions that come from that terrain. With the stairs task's
``resample_motion_by_terrain`` reset event, every robot's reference motion is additionally sampled
*from the group that matches its own terrain column*, so the two shares agree per environment, not
just in expectation.

The yaml schema is the one ``AmassMotion._refresh_motion_file_list`` already reads
(``selected_files`` + ``motion_weights``) plus one additive key, ``motion_groups``, which the
stairs task's ``TerrainGroupedAmassMotion`` consumes to mask the sampling weights per terrain
column. Files listed without a group fall back to ``flat``.

Usage
-----
::

    .venv/bin/python scripts/stairs/build_amp_selection.py                       # defaults 0.30/0.35/0.35
    .venv/bin/python scripts/stairs/build_amp_selection.py --flat 0.25 --up 0.40 --down 0.35
    .venv/bin/python scripts/stairs/build_amp_selection.py --check               # verify, write nothing

``motion_weights`` are per-file *sampling probabilities* (``torch.multinomial`` over the file list),
so a group's budget is split evenly across its files: weight = budget / #files.
"""

from __future__ import annotations

import argparse
import collections
import os
import sys

import yaml

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_SOURCE = os.path.join(REPO_ROOT, "assets", "motion_reference", "parkour_motion_without_run.yaml")
DEFAULT_OUT = os.path.join(REPO_ROOT, "assets", "motion_reference", "stairs_amp_selection.yaml")

GROUP_FLAT, GROUP_UP, GROUP_DOWN = "flat", "up", "down"


def motion_group_of(motion_file: str) -> str:
    """Classify a motion file into one of the three reference groups.

    The clip names are the only ground truth available (the retargetted npz files carry no terrain
    tag): ``*_up_*`` clips climb up, ``*down*`` clips descend, and the single original parkour clip
    is flat-dominated walking.
    """
    name = os.path.basename(motion_file).lower()
    if "down" in name:
        return GROUP_DOWN
    if "up" in name:
        return GROUP_UP
    return GROUP_FLAT


def build(source: str, budgets: dict[str, float]) -> dict:
    with open(source) as f:
        data = yaml.safe_load(f)
    files = list(data["selected_files"])

    groups = [motion_group_of(f) for f in files]
    counts = collections.Counter(groups)
    total = sum(budgets.values())
    if total <= 0:
        raise SystemExit("group budgets must sum to a positive value")

    weights = []
    for group in groups:
        budget = budgets[group]
        if counts[group] == 0:
            raise SystemExit(f"group {group!r} has no motion files; cannot honour its budget")
        # share the group budget evenly across its files (per-file sampling probability)
        weights.append((budget / total) / counts[group])

    return {
        "selected_files": files,
        "motion_weights": [round(w, 12) for w in weights],
        "motion_groups": groups,
    }


def summarize(table: dict, budgets: dict[str, float]) -> str:
    lines = []
    counts = collections.Counter(table["motion_groups"])
    per_group = collections.defaultdict(float)
    for w, g in zip(table["motion_weights"], table["motion_groups"], strict=True):
        per_group[g] += w
    lines.append(f"{'group':>6} {'files':>6} {'budget':>8} {'realised':>10} {'weight/file':>12}")
    for group in (GROUP_FLAT, GROUP_UP, GROUP_DOWN):
        n = counts[group]
        realised = per_group[group]
        wf = realised / n if n else 0.0
        lines.append(f"{group:>6} {n:>6} {budgets[group]/sum(budgets.values()):>8.3f} {realised:>10.4f} {wf:>12.6f}")
    lines.append(f"{'total':>6} {len(table['selected_files']):>6} {'':>8} {sum(per_group.values()):>10.4f}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", default=DEFAULT_SOURCE, help="existing selection yaml to read the file list from")
    ap.add_argument("--out", default=DEFAULT_OUT, help="destination yaml")
    ap.add_argument("--flat", type=float, default=0.30, help="budget of the flat parkour clips (30%%)")
    ap.add_argument("--up", type=float, default=0.35, help="budget of the up-stairs clips (35%%)")
    ap.add_argument("--down", type=float, default=0.35, help="budget of the down-stairs clips (35%%)")
    ap.add_argument("--check", action="store_true", help="only print the summary, write nothing")
    args = ap.parse_args(argv)

    budgets = {GROUP_FLAT: args.flat, GROUP_UP: args.up, GROUP_DOWN: args.down}
    table = build(args.source, budgets)
    print(f"# source: {os.path.relpath(args.source, REPO_ROOT)}")
    print(summarize(table, budgets))

    if args.check:
        if not os.path.exists(args.out):
            print(f"\n!! {os.path.relpath(args.out, REPO_ROOT)} does not exist yet", file=sys.stderr)
            return 1
        with open(args.out) as f:
            on_disk = yaml.safe_load(f)
        on_disk_weights = on_disk.get("motion_weights", [])
        weights_match = len(on_disk_weights) == len(table["motion_weights"]) and all(
            abs(a - b) < 1e-9 for a, b in zip(on_disk_weights, table["motion_weights"], strict=True)
        )
        same = (
            on_disk.get("selected_files") == table["selected_files"]
            and on_disk.get("motion_groups") == table["motion_groups"]
            and weights_match
        )
        print(f"\n{'OK' if same else 'MISMATCH'}: {os.path.relpath(args.out, REPO_ROOT)}")
        return 0 if same else 1

    with open(args.out, "w") as f:
        yaml.safe_dump(table, f, sort_keys=False, width=120)
    print(f"\nwrote {os.path.relpath(args.out, REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
