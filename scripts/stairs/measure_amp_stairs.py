"""Measure the stair geometry that the AMP clips were captured on (reproducible evidence for the
terrain's "level 0 = the AMP stair" claim).

The retargetted ``.npz`` files only contain ``base_pos_w`` / ``base_quat_w`` / ``joint_pos`` / ``framerate``
-- no terrain mesh and no contact labels -- so the step geometry has to be *inferred*. This script does
it with two independent estimators and prints their distributions:

``--method plateau`` (no extra deps)
    Smooth the pelvis height, find the frames where it is locally flat (plateau = a foot placement),
    and take the difference of successive plateaus: ``rise`` = height step, ``tread`` = horizontal
    advance. Robust, but a plateau can be fragmented by body sway.

``--method fk`` (needs ``mujoco`` + the G1 MJCF, which the repo ships)
    Forward-kinematics the ankle bodies for every frame, detect stance segments by foot speed, and
    compare **the same foot's** successive stances: that spans two stair steps, so
    ``tread = |Δy| / 2`` and ``rise = Δz / 2`` (one step per foot == two stair steps).

The two methods agree to the centimetre on this dataset (rise 0.13 m, tread 0.17-0.19 m), which is
what ``stairs_env_cfg`` uses for ``INSTINCT_STAIR_RISE_MIN`` / ``INSTINCT_STAIR_TREAD``.

Usage
-----
::

    .venv/bin/python scripts/stairs/measure_amp_stairs.py                      # both methods, summary
    .venv/bin/python scripts/stairs/measure_amp_stairs.py --per-clip           # + per-clip table
    .venv/bin/python scripts/stairs/measure_amp_stairs.py --expect-rise 0.13 --expect-tread 0.20 --tol 0.02

The last form exits non-zero when the measured medians disagree with the configured terrain, i.e. it
is the check the audit asked for ("is level 0 really the AMP stair?").
"""

from __future__ import annotations

import argparse
import collections
import glob
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
STAIRS_DIR = os.path.join(REPO_ROOT, "assets", "motion_reference", "stairs")
G1_XML = os.path.join(
    REPO_ROOT, "src", "instinct_mj", "assets", "resources", "unitree_g1", "xml", "g1_29dof_torsobase_popsicle.xml"
)


# ---------------------------------------------------------------------------------------------------
# shared
# ---------------------------------------------------------------------------------------------------
def group_of(path: str) -> str:
    name = os.path.basename(path).lower()
    return "down" if "down" in name else ("up" if "up" in name else "flat")


def _summarize(values: list[float]) -> str:
    if not values:
        return "n/a"
    a = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return f"median {med:+.3f}  IQR [{q1:+.3f}, {q3:+.3f}]  range [{a.min():+.3f}, {a.max():+.3f}]  n={a.size}"


# ---------------------------------------------------------------------------------------------------
# method A: pelvis-height plateaus
# ---------------------------------------------------------------------------------------------------
def plateau_estimates(path: str) -> tuple[list[float], list[float]]:
    data = np.load(path, allow_pickle=True)
    pos = data["base_pos_w"].astype(np.float64)
    height = pos[:, 2]
    # the clips walk along y (|Δy| > |Δx|); use the dominant horizontal axis as the advance direction
    axis = 1 if np.ptp(pos[:, 1]) >= np.ptp(pos[:, 0]) else 0
    advance = pos[:, axis]

    smooth = np.convolve(height, np.ones(7) / 7, mode="same")
    slope = np.abs(np.gradient(smooth))
    calm = slope < np.percentile(slope, 25)

    plateaus: list[tuple[float, float]] = []
    i = 0
    while i < calm.size:
        if not calm[i]:
            i += 1
            continue
        j = i
        while j + 1 < calm.size and calm[j + 1]:
            j += 1
        if j - i >= 8:  # >= ~0.07 s at 120 Hz
            plateaus.append((float(np.median(smooth[i : j + 1])), float(np.median(advance[i : j + 1]))))
        i = j + 1

    rises, treads = [], []
    for (h0, a0), (h1, a1) in zip(plateaus[:-1], plateaus[1:], strict=False):
        rises.append(h1 - h0)
        treads.append(abs(a1 - a0))
    return rises, treads


# ---------------------------------------------------------------------------------------------------
# method B: forward-kinematics stance detection
# ---------------------------------------------------------------------------------------------------
def fk_estimates(path: str, model, data, left_id: int, right_id: int) -> tuple[list[float], list[float]]:
    import mujoco

    raw = np.load(path, allow_pickle=True)
    names = [str(n) for n in raw["joint_names"]]
    q = raw["joint_pos"].astype(np.float64)
    pos = raw["base_pos_w"].astype(np.float64)
    quat = raw["base_quat_w"].astype(np.float64)
    framerate = float(raw["framerate"])
    qpos_adr = [model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]

    feet = np.zeros((len(q), 6))
    for k in range(len(q)):
        data.qpos[:] = 0.0
        data.qpos[0:3] = pos[k]
        data.qpos[3:7] = quat[k]
        data.qpos[qpos_adr] = q[k]
        mujoco.mj_forward(model, data)
        feet[k, :3] = data.xpos[left_id]
        feet[k, 3:] = data.xpos[right_id]

    rises, treads = [], []
    for foot in (0, 1):
        traj = feet[:, foot * 3 : foot * 3 + 3]
        speed = np.linalg.norm(np.diff(traj, axis=0), axis=1) * framerate
        # A planted foot is the slowest quarter of the clip; an absolute 0.06 m/s threshold finds
        # almost no frames on these clips (the pelvis never really stops while stepping), so use a
        # per-clip quantile floor instead.
        calm = speed < max(0.10, float(np.percentile(speed, 25)))
        segments: list[tuple[int, int, np.ndarray]] = []
        i = 0
        while i < calm.size:
            if not calm[i]:
                i += 1
                continue
            j = i
            while j + 1 < calm.size and calm[j + 1]:
                j += 1
            if j - i >= int(0.10 * framerate):
                segments.append((foot, i, j, np.median(traj[i : j + 1], axis=0)))
            i = j + 1
        for (f0, _, _, p0), (f1, _, _, p1) in zip(segments[:-1], segments[1:], strict=False):
            if f0 != f1:
                continue  # same foot only: one step per foot == two stair steps
            # The same foot touches down again two stair steps later (one step of each foot), so
            # both the height difference and the horizontal advance have to be halved.
            rises.append(float(p1[2] - p0[2]) / 2.0)
            treads.append(float(abs(p1[1] - p0[1]) / 2.0))
    return rises, treads


# ---------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", default=STAIRS_DIR, help="directory with the stair *.npz clips")
    ap.add_argument("--group", default="all", choices=["all", "up", "down"])
    ap.add_argument("--method", default="both", choices=["both", "plateau", "fk"])
    ap.add_argument("--per-clip", action="store_true", help="print one row per clip")
    ap.add_argument(
        "--expect-rise", type=float, default=None, help="exit non-zero if the median rise differs by more than --tol"
    )
    ap.add_argument("--expect-tread", type=float, default=None, help="same for the tread")
    ap.add_argument(
        "--tol",
        type=float,
        default=0.03,
        help="tolerance (m) for --expect-* (default 0.03: the terrain rounds to a 0.05 m horizontal grid, "
        "so a 0.18-0.19 m measured tread becomes a 0.20 m step)",
    )
    args = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(args.dir, "*_retargetted.npz")))
    if args.group != "all":
        files = [f for f in files if group_of(f) == args.group]
    if not files:
        print(f"no clips found in {args.dir}", file=sys.stderr)
        return 1

    do_plateau = args.method in ("both", "plateau")
    do_fk = args.method in ("both", "fk")
    model = data = None
    if do_fk:
        try:
            import mujoco

            model = mujoco.MjModel.from_xml_path(G1_XML)
            data = mujoco.MjData(model)
            left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
            right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        except Exception as exc:  # pragma: no cover - optional dependency
            print(f"[warn] mujoco unavailable ({exc}); falling back to the plateau method", file=sys.stderr)
            do_fk = False

    # group -> method -> {"rise": [...], "tread": [...]}; the two methods are kept separate so they
    # stay independent evidence instead of being pooled into one number.
    per_group: dict[str, dict[str, dict[str, list[float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(lambda: collections.defaultdict(list))
    )
    per_clip_rows = []
    methods = [m for m, on in (("plateau", do_plateau), ("fk", do_fk)) if on]
    for path in files:
        group = group_of(path)
        clip_rows = []
        for method in methods:
            if method == "plateau":
                rises, treads = plateau_estimates(path)
            else:
                rises, treads = fk_estimates(path, model, data, left_id, right_id)
            keep = [(r, t) for r, t in zip(rises, treads, strict=False) if 0.05 < abs(r) < 0.30 and 0.05 < t < 0.60]
            if not keep:
                continue
            per_group[group][method]["rise"] += [r for r, _ in keep]
            per_group[group][method]["tread"] += [t for _, t in keep]
            rise_med = float(np.median([r for r, _ in keep]))
            tread_med = float(np.median([t for _, t in keep]))
            clip_rows.append((group, os.path.basename(path), method, rise_med, tread_med, len(keep)))
        if clip_rows:
            per_clip_rows.append(clip_rows)

    print(f"clips: {len(files)}   method(s): {'+'.join(methods)}")
    medians = {}
    for group in ("flat", "up", "down"):
        if group not in per_group:
            continue
        for method in methods:
            fix = "rise " if method == "plateau" else "rise "
            print(f"{group:>6} [{method:>7}] {fix}{_summarize(per_group[group][method]['rise'])}")
            print(f"{'':>6} [{method:>7}] tread {_summarize(per_group[group][method]['tread'])}")
        # the FK estimator is the physically meaningful one (foot placement); prefer it for --expect-*
        chosen = "fk" if "fk" in per_group[group] else methods[0]
        medians[group] = (
            float(np.median(per_group[group][chosen]["rise"])),
            float(np.median(per_group[group][chosen]["tread"])),
        )

    if args.per_clip:
        print(f"\n{'group':>6}  {'clip':<52} {'method':>8} {'rise':>7} {'tread':>7} {'n':>4}")
        for rows in sorted(per_clip_rows):
            for group, name, method, rise, tread, n in rows:
                print(f"{group:>6}  {name:<52} {method:>8} {rise:>7.3f} {tread:>7.3f} {n:>4}")

    failed = False
    for group in ("up", "down"):
        if group not in medians:
            continue
        rise, tread = medians[group]
        if args.expect_rise is not None and abs(abs(rise) - args.expect_rise) > args.tol:
            print(
                f"[FAIL] {group}: measured rise {abs(rise):.3f} vs expected {args.expect_rise:.3f} (tol {args.tol})",
                file=sys.stderr,
            )
            failed = True
        if args.expect_tread is not None and abs(tread - args.expect_tread) > args.tol:
            print(
                f"[FAIL] {group}: measured tread {tread:.3f} vs expected {args.expect_tread:.3f} (tol {args.tol})",
                file=sys.stderr,
            )
            failed = True
    if args.expect_rise is not None or args.expect_tread is not None:
        print("OK: measured geometry matches the configured terrain" if not failed else "MISMATCH")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
