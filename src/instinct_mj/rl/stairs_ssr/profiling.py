"""Opt-in stream timing for an SSR rollout and its learner updates."""

from contextlib import ExitStack, contextmanager
from functools import wraps
from time import perf_counter
from unittest.mock import patch

import torch


class SSRProfiler:
    def __init__(self, runner):
        self.runner = runner
        self.device = runner.device
        self.events = {}
        self.wall = {}
        self.calls = {}
        self.memory = {}
        self.warp_stream = None
        if self.device.type == "cuda":
            import warp as wp

            self.warp_stream = wp.stream_to_torch(wp.get_stream(runner.base.sim.wp_device))

    @contextmanager
    def span(self, name, *, include_warp=False):
        start = perf_counter()
        warp_done = None
        if self.device.type == "cuda":
            stream = torch.cuda.current_stream(self.device)
            first = torch.cuda.Event(enable_timing=True)
            last = torch.cuda.Event(enable_timing=True)
            first.record(stream)
            if include_warp and self.warp_stream != stream:
                self.warp_stream.wait_event(first)
                warp_done = torch.cuda.Event()
        try:
            yield
        finally:
            self.wall[name] = self.wall.get(name, 0.0) + perf_counter() - start
            self.calls[name] = self.calls.get(name, 0) + 1
            if self.device.type == "cuda":
                if warp_done is not None:
                    warp_done.record(self.warp_stream)
                    stream.wait_event(warp_done)
                last.record(stream)
                self.events.setdefault(name, []).append((first, last))

    def _install(self, stack, instance, attr, name, *, include_warp=False):
        original = getattr(instance, attr)

        @wraps(original)
        def timed(*args, **kwargs):
            with self.span(name, include_warp=include_warp):
                return original(*args, **kwargs)

        stack.enter_context(patch.object(instance, attr, timed))

    @contextmanager
    def instrument(self):
        from .terrain import geometry

        r = self.runner
        geom = geometry(r.base)
        with ExitStack() as stack:
            for instance, attr, name in (
                (r.base.sim, "step", "physics_step"),
                (r.base.sim, "forward", "physics_forward"),
                (r.base.sim, "sense", "sensor_pipeline"),
                (r.base.scene["camera"], "prepare_rays", "depth_prepare"),
                (r.base.scene["camera"], "postprocess_rays", "depth_postprocess"),
                (geom, "labels", "terrain_front_labels"),
                (geom, "rear_labels", "terrain_rear_labels"),
                (r, "collect", "rollout"),
                (r, "prediction_batch", "sequence_buffer"),
                (r, "after_update", "rollout_diagnostics"),
                (r.alg, "update_ppo", "ppo"),
                (r.alg, "update_prediction", "prediction"),
                (r.alg, "update_foothold", "foothold"),
                (r.alg, "update_discriminators", "amp_discriminator"),
            ):
                self._install(stack, instance, attr, name, include_warp=instance is r.base.sim)
            if hasattr(r, "coverage"):
                self._install(stack, r.coverage, "observe", "terrain_visibility")
                self._install(stack, r.coverage, "query", "terrain_visibility_query")
                self._install(stack, r, "rollout_labels", "rollout_rear_labels")
                self._install(stack, r.alg, "rear_prediction_loss", "rear_map_forward_loss")
                self._install(stack, r, "teacher_features", "teacher")
            yield

    def phase(self, phase):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            if phase == "before_rollout":
                torch.cuda.reset_peak_memory_stats(self.device)
            free, total = torch.cuda.mem_get_info(self.device)
            self.memory[f"GPU/{phase}/device_used_MiB"] = (total - free) / 2**20
            self.memory.update({
                f"GPU/{phase}/{key}_MiB": read(self.device) / 2**20
                for key, read in (
                    ("allocated", torch.cuda.memory_allocated),
                    ("reserved", torch.cuda.memory_reserved),
                    ("peak_allocated", torch.cuda.max_memory_allocated),
                    ("peak_reserved", torch.cuda.max_memory_reserved),
                )
            })

    def report(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        metrics = dict(self.memory)
        metrics["Profile/teacher_calls"] = self.calls.get("teacher", 0)
        metrics["Profile/teacher_cuda_s"] = 0.0
        for name, seconds in self.wall.items():
            metrics[f"Profile/{name}_host_s"] = seconds
            metrics[f"Profile/{name}_calls"] = self.calls[name]
        for name, events in self.events.items():
            metrics[f"Profile/{name}_cuda_s"] = sum(a.elapsed_time(b) for a, b in events) / 1000
        if self.device.type == "cuda":
            rollout = metrics.get("Profile/rollout_cuda_s", 0)
            if rollout:
                metrics["Profile/rollout_env_steps_per_s"] = (
                    self.runner.env.num_envs * self.runner.num_steps_per_env / rollout
                )
        self.events.clear()
        self.wall.clear()
        self.calls.clear()
        self.memory.clear()
        return metrics
