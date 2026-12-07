"""Opt-in MuJoCo Warp diagnostics for bidirectional SSR."""

import mujoco_warp as mjw
import torch
import warp as wp


class SolverDiagnostics:
    def __init__(self, sim, device):
        self.sim = sim
        self.device = device
        data = sim.wp_data
        self.flags = wp.to_torch(data.overflow)
        self.nefc = wp.to_torch(data.nefc)
        self.nacon = wp.to_torch(data.nacon)
        self.ncollision = wp.to_torch(data.ncollision)
        self.niter = wp.to_torch(data.solver_niter)
        self.names = tuple(flag for flag in mjw.OverflowType if flag.name != "ALL")
        self.masks = torch.tensor([int(flag) for flag in self.names], device=device)
        self.counts = torch.zeros_like(self.masks)
        self.peaks = torch.zeros(4, dtype=torch.long, device=device)
        self.steps = 0
        self.original_step = sim.step

    def step(self):
        # Warp keeps the bits set until reset. Clear immediately before each
        # physics step so one limit hit cannot be counted again on later steps.
        self.flags.zero_()
        self.original_step()
        self.counts.add_(((self.flags[:, None] & self.masks) != 0).sum(0))
        peaks = torch.stack((self.niter.max(), self.nefc.max(), self.nacon[0], self.ncollision[0]))
        torch.maximum(self.peaks, peaks, out=self.peaks)
        self.steps += 1

    def startup(self):
        model, data = self.sim.wp_model, self.sim.wp_data
        contacts = min(int(self.nacon[0]), data.naconmax)
        depth = wp.to_torch(data.contact.dist)[:contacts]
        forces = wp.zeros(contacts, dtype=wp.spatial_vector, device=data.contact.dist.device)
        if contacts:
            ids = wp.from_torch(
                torch.arange(contacts, dtype=torch.int32, device=self.device), dtype=wp.int32
            )
            with wp.ScopedDevice(data.contact.dist.device):
                mjw.contact_force(model, data, ids, True, forces)
        force = wp.to_torch(forces) if contacts else depth.new_empty((0, 6))
        qfrc = wp.to_torch(data.qfrc_actuator)
        checks = (wp.to_torch(data.qpos), wp.to_torch(data.qvel),
                  wp.to_torch(data.qacc), qfrc, depth, force)
        nonfinite = sum(int((~x.isfinite()).sum()) for x in checks)
        if contacts:
            deepest = int(depth.argmin())
            geoms = wp.to_torch(data.contact.geom)[deepest].tolist()
            world = int(wp.to_torch(data.contact.worldid)[deepest])
            names = [self.sim.mj_model.geom(index).name for index in geoms]
            bodies = [self.sim.mj_model.body(int(self.sim.mj_model.geom_bodyid[index])).name
                      for index in geoms]
            print(f"[SSR solver] deepest startup contact world={world} geoms={names} bodies={bodies}",
                  flush=True)
        force_magnitude = force[:, :3].norm(dim=-1)
        print(
            f"[SSR solver] startup contacts={contacts} penetrating={int((depth < 0).sum())} "
            f"penetration_max_m={float((-depth).clamp_min(0).max()) if contacts else 0:.6f} "
            f"contact_force_max_N={float(force_magnitude.max()) if contacts else 0:.3f} "
            f"joint_actuation_max_Nm={float(qfrc.abs().max()):.3f} nonfinite={nonfinite}",
            flush=True,
        )

    def report(self):
        samples = self.steps * self.flags.numel()
        peaks = self.peaks.tolist()
        counts = self.counts.tolist()
        metrics = {
            f"Solver/{flag.name.lower()}_fraction": count / max(samples, 1)
            for flag, count in zip(self.names, counts)
        }
        metrics.update(zip(("Solver/max_iterations", "Solver/max_constraints",
                            "Solver/max_contacts", "Solver/max_collision_pairs"), peaks))
        hits = " ".join(f"{flag.name.lower()}={count}" for flag, count in zip(self.names, counts) if count)
        print(f"[SSR solver] world_steps={samples} {hits or 'no limit hits'} "
              f"max_iter={peaks[0]} max_nefc={peaks[1]} max_nacon={peaks[2]} "
              f"max_collision={peaks[3]}", flush=True)
        self.counts.zero_()
        self.peaks.zero_()
        self.steps = 0
        return metrics
