"""Watch a stairs run and compare it against a parkour SuperMimic baseline at matched iterations.

The SuperMimic warm-up looks alarming on its own: the policy is frozen for the first
``wm_only_iters = 500`` iterations, so ``sim/episode_length`` sits at ~55 steps (the random policy
falls over in ~1 s), ``sim/terminated_fraction`` is 1.00 and ``sim/terrain_level`` is 0.0 until the
policy actually starts improving around iteration 1500-2000. Judging a run before that point is
meaningless, so this tool prints the same scalars for the run under test *and* for a finished parkour
run at the same iteration numbers.

Usage
-----
::

    # newest stairs run vs the newest parkour run
    .venv/bin/python scripts/stairs/watch_training.py

    # a specific run / baseline
    .venv/bin/python scripts/stairs/watch_training.py \
        --run logs/instinct_rl/g1_stairs_supermimic/2026-11-10_19-52-43_stairs_v2 \
        --baseline /path/to/logs/instinct_rl/g1_parkour_supermimic/2026-11-08_23-34-51_v11_G0

    # add the per-reward-term imagination breakdown
    .venv/bin/python scripts/stairs/watch_training.py --terms
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_BASELINE_GLOB = os.path.join(
    os.path.dirname(REPO_ROOT), "InstinctMJ", "logs", "instinct_rl", "g1_parkour_supermimic", "*"
)

KEY_TAGS = [
    "sim/episode_length",
    "sim/terminated_fraction",
    "sim/terrain_level",
    "sim/reward",
    "imagination/survival",
    "wm/loss",
    "style/d_policy",
    "policy/loss",
]
MILESTONES = [50, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]


def load(path: str) -> dict[str, list[tuple[int, float]]]:
    from tensorboard.backend.event_processing import event_accumulator as ea

    acc = ea.EventAccumulator(path, size_guidance={"scalars": 0})
    acc.Reload()
    return {tag: [(e.step, e.value) for e in acc.Scalars(tag)] for tag in acc.Tags()["scalars"]}


def at(data: dict[str, list[tuple[int, float]]], tag: str, step: int) -> float | None:
    """Value of ``tag`` at (or the last value before) ``step``."""
    if tag not in data:
        return None
    value = None
    for s, v in data[tag]:
        if s > step:
            break
        value = v
    return value


def fmt(v: float | None) -> str:
    if v is None:
        return "     -"
    if abs(v) < 1e-3 and v != 0.0:
        return f"{v:6.1e}"
    return f"{v:6.2f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", default=None, help="stairs run dir (default: newest under logs/)")
    ap.add_argument("--baseline", default=None, help="parkour run dir to compare against (default: newest)")
    ap.add_argument("--steps", default=None, help="comma separated iteration list (default: fixed milestones)")
    ap.add_argument("--terms", action="store_true", help="also print the imagination reward-term breakdown")
    args = ap.parse_args(argv)

    run = args.run or max(
        glob.glob(os.path.join(REPO_ROOT, "logs", "instinct_rl", "g1_stairs_supermimic", "*")), key=os.path.getmtime
    )
    baseline = args.baseline
    if baseline is None:
        candidates = [p for p in glob.glob(DEFAULT_BASELINE_GLOB) if os.path.isdir(p)]
        candidates = [p for p in candidates if os.path.exists(p)]
        baseline = max(candidates, key=os.path.getmtime) if candidates else None

    print(f"run      : {run}")
    print(f"baseline : {baseline or '(none found)'}")
    data = load(run)
    base = load(baseline) if baseline and os.path.isdir(baseline) else {}

    steps = [int(s) for s in args.steps.split(",")] if args.steps else MILESTONES
    done = [s for s, _ in data.get("sim/episode_length", [])]
    if not done:
        print("no scalars yet (is the run still starting up?)")
        return 1
    last = done[-1]
    steps = [s for s in steps if s <= last] + ([last] if last not in steps else [])
    print(f"latest iteration: {last}\n")

    header = f"{'tag':26s}" + "".join(f"{('it' + str(s)):>9s}" for s in steps)
    print(f"{'':26s}{'this run':>{len(header) - 26}s}")
    print(header)
    for tag in KEY_TAGS:
        row = f"{tag:26s}" + "".join(f"{fmt(at(data, tag, s)):>9s}" for s in steps)
        print(row)
    if base:
        print(f"\n{'':26s}{'parkour baseline (same iterations)':>{len(header) - 26}s}")
        print(header)
        for tag in KEY_TAGS:
            row = f"{tag:26s}" + "".join(f"{fmt(at(base, tag, s)):>9s}" for s in steps)
            print(row)

    if args.terms:
        print("\nimagination reward terms (this run, latest iteration):")
        terms = sorted((t for t in data if t.startswith("imagination/reward_term/")), key=lambda t: t)
        rows = []
        for t in terms:
            v = at(data, t, last)
            if v is not None:
                rows.append((v, t.replace("imagination/reward_term/", "")))
        for v, name in sorted(rows, reverse=True):
            print(f"  {name:32s} {v:+.4f}")

    # verdict: only judge once the policy has been updating for a while
    if last < 1500:
        print(
            f"\n[wait] iteration {last} is inside the warm-up (policy updates start at wm_only_iters=500;\n"
            "       the parkour baseline only leaves ep_len~55 at ~1500-2000). Do not judge yet."
        )
    else:
        ep = at(data, "sim/episode_length", last)
        base_ep = at(base, "sim/episode_length", last) if base else None
        suffix = f" (baseline {fmt(base_ep).strip()})" if base_ep is not None else ""
        print(f"\n[check] ep_len={fmt(ep).strip()} steps at it {last}{suffix}")
        if ep is not None and base_ep is not None and ep < 0.5 * base_ep:
            print("       -> clearly behind the baseline: inspect the termination/reward terms.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
