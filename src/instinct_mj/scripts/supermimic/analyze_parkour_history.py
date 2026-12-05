"""Summarize TensorBoard scalars at a reproducible cutoff and plot training curves.

Usage: python -m instinct_mj.scripts.supermimic.analyze_parkour_history RUN --through-step 150000
Generated JSON/PNG live under the run directory and are not source artifacts.
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--through-step", type=int, default=150000)
    parser.add_argument("--window", type=int, default=100)
    parser.add_argument("--out-dir", default="analysis_ssr_20261101")
    args = parser.parse_args()
    out = args.run / args.out_dir
    out.mkdir(exist_ok=True, parents=True)
    acc = EventAccumulator(str(args.run), size_guidance={"scalars": 0}).Reload()
    summary, series = {}, {}
    for tag in acc.Tags()["scalars"]:
        # Last write wins for duplicate steps in resumed event streams.
        samples = {e.step: e.value for e in acc.Scalars(tag) if e.step <= args.through_step}
        if not samples:
            continue
        steps = np.array(sorted(samples))
        values = np.array([samples[s] for s in steps])
        series[tag] = (steps, values)
        summary[tag] = {"first_step": int(steps[0]), "last_step": int(steps[-1]),
                        "early_mean": float(values[:args.window].mean()),
                        "late_mean": float(values[-args.window:].mean()),
                        "late_min": float(values[-args.window:].min()),
                        "late_max": float(values[-args.window:].max()),
                        "nonfinite": int((~np.isfinite(values)).sum())}
    payload = {"run": str(args.run.resolve()), "through_step": args.through_step,
               "window_samples": args.window, "metrics": summary}
    (out / "training_summary.json").write_text(json.dumps(payload, indent=2))
    panels = [(["sim/reward"], "Simulator reward / s"),
              (["sim/terrain_level"], "Mean curriculum level"),
              (["sim/terminated_fraction"], "Failure fraction among ended episodes"),
              (["sim/episode_length"], "Episode length (control steps)"),
              (["wm/err_8step"], "World-model normalized 8-step error"),
              (["latent_gap/step_32_pred", "latent_gap/step_32_copy"], "Held-out depth latent error @32"),
              (["sim/analytic_reward_abs_gap"], "Analytic vs simulator reward gap / s"),
              (["imagination/reward_term/action_rate_l2"], "Imagined action-rate weighted reward")]
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), constrained_layout=True)
    for ax, (keys, title) in zip(axes.flat, panels):
        for key in keys:
            if key not in series:
                continue
            x, y = series[key]
            ax.plot(x / 1000, y, alpha=.18, linewidth=.5)
            n = min(args.window, len(y))
            ax.plot(x[n - 1:] / 1000, np.convolve(y, np.ones(n) / n, "valid"), label=key.split("/")[-1])
        ax.set(title=title, xlabel="Training iteration (thousands)")
        ax.grid(alpha=.2)
        if len(keys) > 1:
            ax.legend()
    fig.suptitle(f"G1 SuperMimic | {args.run.name} | cutoff {args.through_step:,}", fontsize=14)
    fig.savefig(out / "training_history.png", dpi=160)
    plt.close(fig)
    print(out.resolve())


if __name__ == "__main__":
    main()
