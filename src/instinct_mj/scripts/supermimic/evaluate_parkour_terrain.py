"""Evaluate parkour SuperMimic checkpoints on the terrain-type x difficulty-level pass-rate grid.

    instinct-supermimic-eval-terrain --run-dir <run> --every 5
    instinct-supermimic-eval-terrain --checkpoint <run>/model_5000.pt

Setting: the task's TRAINING env cfg (``play=False``: domain randomization, pushes, training terminations kept), with the
curriculum manager disabled. Envs are relocated onto a fixed ``(terrain_type, level)`` grid: every cell gets
``--envs-per-cell`` envs (default 4; 10 terrain types x 3 levels -> 120 envs) and the command's velocity ranges are
re-assigned from the new ``terrain_types`` (this also exercises the fixed column->terrain mapping). Each env plays
exactly ONE episode (first episode only, up to ``--episode-length-s`` s). The actor is deterministic (no training action
noise). With ``--save-best`` the best checkpoint by the mean ``complete`` rate is kept as ``model_best_parkour.pt``
(+ its sidecar) in the run dir.

Per-cell metrics (JSON under ``<run>/eval_parkour/``, one file per evaluated iteration, plus a growing ``results.csv``):
  * n                      -- envs in the cell
  * reached_any            -- fraction reaching >= 1 target (within ``--target-radius`` m) in the episode
  * complete               -- reached_any AND the episode did not end in a failure termination (the "pass" rate)
  * failed                 -- fraction of episodes ended by a failure termination (``time_out`` excluded)
  * stalled_when_commanded -- fraction of steps with a commanded linear speed > 0.3 m/s while the root xy speed < 0.15 m/s
  * net_target_progress    -- initial target distance minus final target distance (m, > 0 = net progress)
  * return_per_s           -- mean reward per second of simulation time
  * mean_steps             -- episode length in control steps
  * terminations           -- counts per termination term
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import tyro

import instinct_mj.tasks  # noqa: F401  (register the tasks)
from instinct_mj.tasks.registry import (
    load_env_cfg,
    load_env_cls,
    load_instinct_rl_cfg,
    load_runner_cls,
    load_vecenv_cls,
)

TASK = "Instinct-Parkour-Target-Amp-SuperMimic-G1-v0"
STALL_CMD_SPEED = 0.3
STALL_ROOT_SPEED = 0.15


@dataclass
class EvalArgs:
    checkpoint: str | None = None
    """A single ``model_<it>.pt`` checkpoint."""
    run_dir: str | None = None
    """Evaluate every ``every``-th ``model_<it>.pt`` of this run dir."""
    every: int = 1
    watch: bool = False
    """Keep polling ``run_dir`` for new checkpoints and append their results (run every 5k-iteration checkpoint)."""
    watch_poll_s: float = 120.0
    watch_max_idle_s: float = 3600.0
    envs_per_cell: int = 4
    levels: tuple[int, ...] = (2, 5, 8)
    episode_length_s: float = 20.0
    target_radius: float = 0.4
    device: str = "cuda:0"
    seed: int = 7
    out_dir: str = "eval_parkour"
    save_best: bool = False
    """Keep the best checkpoint (mean ``complete`` rate over the cells) as ``model_best_parkour.pt`` (+ sidecar)."""


def _checkpoint_iterations(path: Path) -> int:
    m = re.match(r"model_(\d+)\.pt", path.name)
    return int(m.group(1)) if m else 0


def _iter_checkpoints(args: EvalArgs):
    if args.checkpoint is not None:
        yield Path(args.checkpoint)
        return
    if args.run_dir is None:
        raise ValueError("need --checkpoint or --run-dir")
    files = []
    for p in Path(args.run_dir).glob("model_*.pt"):
        if re.match(r"model_\d+\.pt", p.name):
            files.append((_checkpoint_iterations(p), p))
    files.sort()
    for i, (_, p) in enumerate(files):
        if i % max(args.every, 1) == 0:
            yield p


class TerrainGridEvaluator:
    def __init__(self, args: EvalArgs):
        self.args = args
        cfg = load_env_cfg(TASK, play=False)
        gen_cfg = cfg.scene.terrain.terrain_generator
        self.terrain_names = list(gen_cfg.sub_terrains.keys())
        self.num_types = len(self.terrain_names)
        num_envs = self.num_types * len(args.levels) * args.envs_per_cell
        cfg.seed = args.seed
        cfg.scene.num_envs = num_envs
        cfg.episode_length_s = args.episode_length_s
        cfg.curriculum = {}
        cfg.monitors = {}
        torch.manual_seed(args.seed)
        env = load_env_cls(TASK)(cfg=cfg, device=args.device, render_mode=None)
        self.vec = load_vecenv_cls(TASK)(env, policy_group="policy", critic_group="critic")
        self.env = self.vec.unwrapped
        self.dt = self.env.step_dt
        # ---- relocate every env onto a fixed (terrain_type, level) grid ----
        terrain = self.env.scene.terrain
        n_lev = len(args.levels)
        self.env_type = np.repeat(np.arange(self.num_types), n_lev * args.envs_per_cell)
        self.env_level = np.tile(np.repeat(np.array(args.levels), args.envs_per_cell), self.num_types)
        n_rows, n_cols = terrain.terrain_origins.shape[:2]
        assert n_cols >= self.num_types and max(args.levels) < n_rows, (n_rows, n_cols, args.levels)
        terrain.terrain_types[:] = torch.tensor(self.env_type, dtype=torch.long, device=args.device)
        terrain.terrain_levels[:] = torch.tensor(self.env_level, dtype=torch.long, device=args.device)
        self.env.scene.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
        # re-assign velocity ranges / standing flags from the new terrain_types
        self.cmd = self.env.command_manager.get_term("base_velocity")
        self.cmd.assign_velocity_ranges()
        self.robot = self.env.scene["robot"]
        self.tm = self.env.termination_manager
        self.term_names = list(self.env.cfg.terminations.keys())
        self.agent_cfg = load_instinct_rl_cfg(TASK)
        self.agent_cfg.device = args.device
        self.runner = load_runner_cls(TASK)(self.vec, self.agent_cfg.to_dict(), log_dir=None, device=args.device)

    def _target_dist(self) -> torch.Tensor:
        root_pos = self.robot.data.root_link_pos_w[:, :2]
        return (self.cmd.pos_command_w[:, :2] - root_pos).norm(dim=-1)

    @torch.no_grad()
    def run(self, checkpoint: str) -> dict:
        t0 = time.time()
        self.runner.load(checkpoint)
        policy = self.runner.get_inference_policy(device=self.args.device)
        torch.manual_seed(self.args.seed)
        self.env.reset()
        obs, _ = self.vec.get_observations()
        N, dev = self.env.num_envs, self.args.device
        max_steps = int(self.args.episode_length_s / self.dt) + 5
        active = torch.ones(N, dtype=torch.bool, device=dev)
        steps = torch.zeros(N, device=dev)
        ret = torch.zeros(N, device=dev)
        reached_any = torch.zeros(N, dtype=torch.bool, device=dev)
        terminated = torch.zeros(N, dtype=torch.bool, device=dev)
        commanded_steps = torch.zeros(N, device=dev)
        stalled_steps = torch.zeros(N, device=dev)
        term_fired = {n: torch.zeros(N, dtype=torch.bool, device=dev) for n in self.term_names}
        init_dist = self._target_dist().clone()
        final_dist = init_dist.clone()
        for _ in range(max_steps):
            obs, rew, dones, _ = self.vec.step(policy(obs))
            done = dones.bool() & active
            steps += active
            ret += rew.sum(-1) * active
            target_dist = self._target_dist()
            reached_any |= (target_dist <= self.args.target_radius) & active
            final_dist = torch.where(active, target_dist, final_dist)
            cmd_speed = self.cmd.vel_command_b[:, :2].norm(dim=-1)
            root_speed = self.robot.data.root_link_lin_vel_b[:, :2].norm(dim=-1)
            commanded = cmd_speed > STALL_CMD_SPEED
            commanded_steps += commanded.float() * active
            stalled_steps += (commanded & (root_speed < STALL_ROOT_SPEED)).float() * active
            for name in self.term_names:
                term_fired[name] |= self.tm.get_term(name) & done
            timeout_done = self.tm.get_term("time_out") & done
            terminated |= done & ~timeout_done
            active &= ~done
            if not bool(active.any()):
                break

        cells = []
        for t in range(self.num_types):
            for li, lev in enumerate(self.args.levels):
                idx = (self.env_type == t) & (self.env_level == lev)
                cs = float(commanded_steps[idx].sum())
                cell = {
                    "terrain": self.terrain_names[t], "level": int(lev), "n": int(idx.sum()),
                    "reached_any": float(reached_any[idx].float().mean()),
                    "complete": float((reached_any[idx] & ~terminated[idx]).float().mean()),
                    "failed": float(terminated[idx].float().mean()),
                    "stalled_when_commanded": float(stalled_steps[idx].sum() / cs) if cs > 0 else 0.0,
                    "net_target_progress": float((init_dist[idx] - final_dist[idx]).float().mean()),
                    "return_per_s": float(ret[idx].sum() / (steps[idx].sum() * self.dt)) if steps[idx].sum() > 0 else 0.0,
                    "mean_steps": float(steps[idx].float().mean()),
                    "terminations": {name: int(term_fired[name][idx].sum()) for name in self.term_names},
                }
                cells.append(cell)
        iters = _checkpoint_iterations(Path(checkpoint))
        result = {
            "checkpoint": str(checkpoint), "iterations": iters,
            "num_envs": N, "envs_per_cell": self.args.envs_per_cell, "levels": list(self.args.levels),
            "target_radius": self.args.target_radius, "episode_length_s": self.args.episode_length_s,
            "wall_time_s": round(time.time() - t0, 1),
            "summary": {
                k: float(np.mean([c[k] for c in cells]))
                for k in ("reached_any", "complete", "failed", "stalled_when_commanded", "net_target_progress")
            },
            "cells": cells,
        }
        out_dir = Path(checkpoint).parent / self.args.out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        with open(out_dir / f"eval_{iters}.json", "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        self._append_csv(out_dir, result)
        if self.args.save_best:
            self._save_best(Path(checkpoint), result)
        print(f"eval iters={iters} reached_any={result['summary']['reached_any']:.3f} "
              f"complete={result['summary']['complete']:.3f} failed={result['summary']['failed']:.3f} "
              f"stalled={result['summary']['stalled_when_commanded']:.3f} ({result['wall_time_s']} s)")
        return result

    def _append_csv(self, out_dir: Path, result: dict) -> None:
        path = out_dir / "results.csv"
        header = ["iters", "checkpoint", "terrain", "level", "n", "reached_any", "complete", "failed",
                  "stalled_when_commanded", "net_target_progress", "return_per_s", "mean_steps"] + [
                  f"term_{n}" for n in self.term_names]
        new = not path.exists()
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(header)
            for c in result["cells"]:
                w.writerow([result["iterations"], result["checkpoint"], c["terrain"], c["level"], c["n"],
                            c["reached_any"], c["complete"], c["failed"], c["stalled_when_commanded"],
                            c["net_target_progress"], c["return_per_s"], c["mean_steps"]] +
                           [c["terminations"][n] for n in self.term_names])

    def _save_best(self, ckpt: Path, result: dict) -> None:
        """Keep the best checkpoint by mean ``complete`` rate as ``model_best_parkour.pt`` (+ sidecar) in the run dir."""
        best_path = ckpt.parent / "eval_parkour" / "best.json"
        complete = result["summary"]["complete"]
        prev = 0.0
        if best_path.exists():
            with open(best_path, encoding="utf-8") as f:
                prev = float(json.load(f)["complete"])
        if complete <= prev:
            return
        iters = result["iterations"]
        with open(best_path, "w", encoding="utf-8") as f:
            json.dump({"checkpoint": str(ckpt), "iterations": iters, "complete": complete,
                       "reached_any": result["summary"]["reached_any"]}, f, indent=2)
        target = ckpt.parent / "model_best_parkour.pt"
        shutil.copy2(ckpt, target)
        side = ckpt.with_name("supermimic_state_" + ckpt.name[len("model_"):])
        if side.exists():
            shutil.copy2(side, target.with_name("supermimic_state_" + target.name[len("model_"):]))
        print(f"\033[32mnew best parkour checkpoint: iters={iters} complete={complete:.3f} -> {target}\033[0m")


def main() -> None:
    args = tyro.cli(EvalArgs)
    if (args.checkpoint is None) == (args.run_dir is None):
        raise ValueError("exactly one of --checkpoint / --run-dir is required")
    evaluator = TerrainGridEvaluator(args)
    seen = set()
    last_time = time.time()
    while True:
        got = False
        for ckpt in _iter_checkpoints(args):
            key = str(ckpt)
            if key in seen:
                continue
            seen.add(key)
            try:
                evaluator.run(key)
            except Exception as exc:  # keep going on a broken checkpoint
                print(f"\033[31m{key}: {type(exc).__name__}: {exc}\033[0m")
            got = True
            last_time = time.time()
        if not args.watch:
            return
        if not got and time.time() - last_time > args.watch_max_idle_s:
            print(f"no new checkpoints within {args.watch_max_idle_s} s; exiting")
            return
        time.sleep(args.watch_poll_s)


if __name__ == "__main__":
    main()
