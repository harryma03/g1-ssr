"""Episode-driven curriculum for a single uninterrupted SSR training run."""

from collections import deque
from dataclasses import dataclass
from statistics import fmean


@dataclass
class BidirectionalCurriculumCfg:
    window_size: int = 5
    min_episodes: int = 32
    success: float = 0.85
    fall: float = 0.10
    max_tracking_error: float = 0.2
    forward_velocity_range: tuple[float, float] = (0.3, 0.7)
    backward_velocity_range: tuple[float, float] = (-0.35, -0.15)
    hold_duration_range: tuple[float, float] = (0.0, 1.0)
    rmse: float = 0.05
    edge_error: float = 0.10
    forward_retention: float = 0.95
    forward_success: float = 0.85
    flat_reverse_success: float = 0.85
    forward_eval_envs: int = 12
    downgrade_windows: int = 3
    downgrade_success_margin: float = 0.20
    downgrade_fall_margin: float = 0.10
    downgrade_forward_margin: float = 0.10
    evaluation_interval: int = 50
    forward_ratios: tuple[float, float, float, float] = (0.50, 0.45, 0.35, 0.30)
    backward_speeds: tuple[float, float, float, float] = (0.20, 0.25, 0.30, 0.35)
    hold_max_s: tuple[float, float, float, float] = (0.4, 1.0, 1.0, 3.0)

    def __post_init__(self):
        if self.forward_eval_envs < 3 or self.forward_eval_envs % 3:
            raise ValueError("forward_eval_envs must be a positive multiple of three")
        if not all(0 < x <= 1 for x in (self.forward_success, self.flat_reverse_success)):
            raise ValueError("Forward and flat reverse thresholds must be in (0, 1]")
        self.forward_velocity_range = tuple(self.forward_velocity_range)
        self.backward_velocity_range = tuple(self.backward_velocity_range)
        self.hold_duration_range = tuple(self.hold_duration_range)
        f0, f1 = self.forward_velocity_range
        b0, b1 = self.backward_velocity_range
        h0, h1 = self.hold_duration_range
        if not (0 < f0 <= f1 and b0 <= b1 < 0 and 0 <= h0 <= h1):
            raise ValueError("Expected positive forward, negative backward and nonnegative hold ranges")
        self.forward_ratios = tuple(self.forward_ratios)
        self.backward_speeds = tuple(self.backward_speeds)
        self.hold_max_s = tuple(self.hold_max_s)
        if any(len(values) != 4 for values in (
            self.forward_ratios, self.backward_speeds, self.hold_max_s
        )):
            raise ValueError("The curriculum needs one ratio, speed and hold range per stage")
        if self.window_size < 1 or self.min_episodes < 1 or self.downgrade_windows < 1:
            raise ValueError("Curriculum windows and minimum episode counts must be positive")
        if self.evaluation_interval < 1 or any(not 0.30 <= p < 1 for p in self.forward_ratios):
            raise ValueError("Use a positive evaluation interval and forward ratios in [0.30, 1)")


class BidirectionalCurriculumManager:
    # Stage 2 covers one and two treads. Stage 3 covers three through five.
    def __init__(self, cfg):
        self.cfg = cfg
        self.unified = False
        self.difficulty = -1
        self.windows = deque(maxlen=cfg.window_size)
        self.bad_windows = 0

    @property
    def stage(self):
        return (0, 1, 2, 2, 3, 3, 3, 4)[self.difficulty + 1]

    @property
    def backward_steps(self):
        return max(0, min(self.difficulty, 5))

    @property
    def forward_only_ratio(self):
        if self.unified:
            return 0.30
        return 1.0 if self.stage == 0 else self.cfg.forward_ratios[self.stage - 1]

    @property
    def backward_speed(self):
        return 0.0 if self.stage == 0 else self.cfg.backward_speeds[self.stage - 1]

    def update(self, sample):
        cfg = self.cfg
        if self.stage != 0 and sample["episodes"] < cfg.min_episodes:
            return False
        self.windows.append(dict(sample))
        if len(self.windows) < cfg.window_size:
            return False
        mean = {key: fmean(w[key] for w in self.windows) for key in sample}
        if self.unified:
            eligible = (mean["round_trip"] >= cfg.success and mean["fall"] <= cfg.fall
                        and mean["tracking"] <= cfg.max_tracking_error)
            old = self.difficulty
            if eligible:
                self.difficulty = min(old + 1, 6)
            if self.difficulty != old:
                self.windows.clear()
            return self.difficulty != old
        forward_ready = mean["forward"] >= cfg.forward_success and sample["forward"] >= cfg.forward_success
        if self.stage == 0:
            eligible = forward_ready
        elif self.stage == 1:
            eligible = (
                forward_ready and mean["round_trip"] >= cfg.flat_reverse_success
                and mean["fall"] <= cfg.fall
            )
        else:
            eligible = (
                forward_ready and mean["round_trip"] >= cfg.success and mean["fall"] <= cfg.fall
                and mean["rmse"] <= cfg.rmse and mean["edge_error"] <= cfg.edge_error
                and mean["forward"] >= cfg.forward_retention * mean["baseline"]
            )
        poor = (
            mean["round_trip"] < cfg.success - cfg.downgrade_success_margin
            or mean["fall"] > cfg.fall + cfg.downgrade_fall_margin
            or mean["forward"] < (cfg.forward_retention - cfg.downgrade_forward_margin) * mean["baseline"]
        )
        self.bad_windows = self.bad_windows + 1 if poor else 0
        old = self.difficulty
        if eligible:
            self.difficulty = min(old + 1, 6)
        elif old > 0 and self.bad_windows >= cfg.downgrade_windows:
            self.difficulty = max(old - 1, 0)
        if self.difficulty == old:
            return False
        self.windows.clear()
        self.bad_windows = 0
        return True

    def state_dict(self):
        return {
            "difficulty": self.difficulty, "stage": self.stage,
            "forward_only_ratio": self.forward_only_ratio,
            "windows": list(self.windows), "bad_windows": self.bad_windows,
        }

    def load_state_dict(self, state):
        self.difficulty = state["difficulty"]
        self.windows.clear()
        self.windows.extend(state["windows"])
        self.bad_windows = state["bad_windows"]
