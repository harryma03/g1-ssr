"""CPU correctness checks for delayed contact supervision and support gradients."""

import dataclasses
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from instinct_mj.rl.supermimic.buffer import ReplayBuffer
from instinct_mj.rl.supermimic.parkour.config import ParkourSuperMimicRunnerCfg
from instinct_mj.rl.supermimic.parkour.foothold import (
    FootholdGuidance, FootholdPredictor, SoleSupport, action_second_difference,
    first_contact, gaussian_nll, local_xy,
)
from instinct_mj.rl.supermimic.mdp import INV_DIM
from instinct_mj.rl.supermimic.terrain import HeightScanner
from instinct_mj.rl.supermimic.networks import RunningNorm
from instinct_mj.rl.supermimic.parkour.resume import migrate_constant_input
from instinct_mj.tasks.parkour.mdp.events import randomize_rigid_body_material


class _FootStubKin:
    """FK stand-in for the foothold tests: two ankle links below the root, configurable angular velocity."""

    def __init__(self, lateral: float = .12, w_z: float = 0.):
        self.lateral, self.w_z = lateral, w_z

    def forward(self, p, R, v, w, q, qd):
        B = p.shape[0]
        feet = p[:, None, :].expand(B, 2, 3).clone()
        feet[:, 0, 1] -= self.lateral
        feet[:, 1, 1] += self.lateral
        pos = torch.cat((p[:, None, :], feet), 1)  # index 0 is unused, the ankles are bodies 1:3
        rot = R[:, None, :, :].expand(B, 3, 3, 3)
        lin = torch.zeros_like(pos)
        ang = torch.zeros_like(pos)
        ang[..., 2] = self.w_z
        return pos, rot, lin, ang


def foothold_stub(cfg, heights, w_z: float = 0.):
    """``FootholdGuidance`` on a fake env: planar heightmap ``z = x`` and the stub FK above."""
    from instinct_mj.rl.supermimic.parkour.foothold import FootholdGuidance

    res = .025
    scanner = HeightScanner(heights, -1., -1., res, (.2, .2), .1, 10., "cpu")
    mdp = SimpleNamespace(
        kin=_FootStubKin(w_z=w_z), scanner=scanner, params={"feet_at_plane": {"height_offset": .058}},
        scan=lambda S: torch.zeros(S[0].shape[0], scanner.num_rays),
    )
    return FootholdGuidance(mdp, cfg, "cpu")


class FootholdTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.cfg = dataclasses.asdict(ParkourSuperMimicRunnerCfg())
        self.cfg["log_interval"] = 50

    def support(self, z):
        return SoleSupport(HeightScanner(z.astype(np.float32), -1., -1., .01, (.2, .2), .1, 10., "cpu"), self.cfg, "cpu")

    def test_first_sustained_contact_ignores_transient_and_stance(self):
        contact = torch.tensor([[[0, 1], [1, 0], [0, 0], [1, 1], [1, 1], [1, 0]]])
        index, mask = first_contact(contact, torch.zeros(1, 6, dtype=torch.bool), torch.tensor([[1, 0]]))
        self.assertEqual(index.tolist(), [[3, 3]])
        self.assertEqual(mask.tolist(), [[True, False]])

    def test_reset_timeout_and_unfinished_landing_are_censored(self):
        contact = torch.tensor([[[0, 0], [1, 0], [1, 0], [0, 1], [0, 1]]]).repeat(3, 1, 1)
        done = torch.zeros(3, 5, dtype=torch.bool)
        done[0, 1], done[1, 3] = True, True
        _, mask = first_contact(contact, done, torch.ones(3, 2, dtype=torch.bool))
        self.assertEqual(mask.tolist(), [[False, False], [True, False], [True, True]])
        _, mask = first_contact(contact[:, :2], done[:, :2], torch.ones(3, 2, dtype=torch.bool))
        self.assertFalse(mask.any())

    def test_source_frame_translation_and_heading(self):
        R = torch.tensor([[[0., -1, 0], [1, 0, 0], [0, 0, 1]]])
        p = torch.tensor([[10., 20., 3.]])
        foot = torch.tensor([[[10., 21., 1.], [9., 20., 2.]]])
        torch.testing.assert_close(local_xy(foot, p, R), torch.tensor([[[1., 0.], [0., 1.]]]))

    def test_nll_formula_and_mask(self):
        mu = torch.zeros(1, 2, 2, requires_grad=True)
        sigma = torch.full((1, 2), .1, requires_grad=True)
        target = torch.tensor([[[.1, .2], [1000., 1000.]]])
        loss = gaussian_nll(mu, sigma, target, torch.tensor([[1, 0]]))
        self.assertAlmostEqual(float(loss.detach()), 2.5 + 2 * np.log(.1), places=5)
        loss.backward()
        self.assertTrue(torch.isfinite(mu.grad).all())
        self.assertEqual(float(mu.grad[:, 1].abs().sum()), 0.)
        self.assertEqual(float(gaussian_nll(mu, sigma, target, torch.zeros(1, 2)).detach()), 0.)

    def test_flat_edge_void_and_outside_support(self):
        z = np.zeros((201, 201))
        z[:, :100] = -.3
        support = self.support(z)
        centers = torch.tensor([[[.5, 0., 0.], [0., 0., 0.], [2., 0., 0.]]])
        R = torch.eye(3).repeat(1, 3, 1, 1)
        rho = support.deficiency(centers, R, imagined=True, hard=True)
        self.assertEqual(float(rho[0, 0]), 0.)
        # The support patch is cropped to the forefoot (foothold_patch_heel_cut = -0.06):
        # the footprint now spans x in [-0.05, +0.10], so a sole centered exactly on the
        # edge leaves 2 of 7 rows (8 of 28 points) over the drop -> rho ~= 0.286.
        self.assertTrue(.2 < float(rho[0, 1]) < .5)
        self.assertEqual(float(rho[0, 2]), 1.)
        empty = self.support(np.full((201, 201), -100.))
        self.assertTrue(torch.equal(empty.deficiency(centers, R, imagined=True), torch.ones(1, 3)))

    def test_actor_gets_mean_gradient_but_not_sigma_gradient(self):
        z = np.zeros((201, 201)); z[:, :100] = -.3
        support = self.support(z)
        # Choose a location in a bilinear edge cell, away from symmetric ties.
        mu = torch.tensor([[[.0243, 0.]]], requires_grad=True)
        sigma = torch.tensor([[.02]], requires_grad=True)
        rho = support.expected_deficiency(mu, sigma, torch.eye(3).repeat(1, 1, 1, 1))
        rho.sum().backward()
        self.assertTrue(torch.isfinite(mu.grad).all())
        self.assertGreater(float(mu.grad.norm()), 1e-6)
        self.assertIsNone(sigma.grad)

    def test_frozen_predictor_still_propagates_input_gradient(self):
        net = FootholdPredictor(12)
        net.requires_grad_(False)
        x = torch.randn(8, 12, requires_grad=True)
        mu, sigma = net(x)
        self.assertTrue(((sigma >= .015) & (sigma <= .25)).all())
        mu.square().mean().backward()
        self.assertGreater(float(x.grad.norm()), 0.)
        self.assertTrue(all(p.grad is None for p in net.parameters()))

    def test_smoothness_constant_ramp_and_alternation(self):
        zero = torch.zeros(2, 29)
        self.assertTrue(torch.equal(action_second_difference(zero, zero, zero), torch.zeros(2)))
        self.assertTrue(torch.equal(action_second_difference(zero + 2, zero + 1, zero), torch.zeros(2)))
        self.assertTrue(torch.equal(action_second_difference(zero + 1, zero - 1, zero + 1), torch.full((2,), 16.)))

    def test_guidance_requires_warmup_accuracy_and_fresh_validation(self):
        g = SimpleNamespace(cfg=self.cfg, updates=500, validation_error=.03, validation_updates=500)
        self.assertEqual(FootholdGuidance.scale(g), 0.)
        g.updates = g.validation_updates = 2000
        self.assertEqual(FootholdGuidance.scale(g), .5)
        g.validation_error = .09
        self.assertEqual(FootholdGuidance.scale(g), 0.)
        g.validation_error, g.validation_updates = .03, 500
        self.assertEqual(FootholdGuidance.scale(g), 0.)

    def test_replay_wrap_and_targets_use_source_not_touchdown_frame(self):
        fields = {"s": (71, torch.float32), "s1": (71, torch.float32),
                  "a": (29, torch.float32), "a_prev": (29, torch.float32),
                  "cmd": (14, torch.float32), "timers": (4, torch.float32),
                  "timers1": (4, torch.float32), "done": ((), torch.bool)}
        b = ReplayBuffer(4, 1, 2, "cpu", fields=fields)
        for t in range(6):
            row = {k: torch.zeros((1,) + ((s,) if isinstance(s, int) else s), dtype=d) for k, (s, d) in fields.items()}
            row["s"][0, 0], row["s"][0, 3] = 98. + t, 1.
            row["s1"] = row["s"].clone(); row["s1"][0, 0] += 1
            row["timers"][:, :2] = .1
            row["timers1"][0, 2] = .1 if t >= 4 else 0.
            row["timers1"][0, 3] = .1 if t >= 3 else 0.
            b.add(row)
        g = SimpleNamespace(cfg={"foothold_batch": 4, "foothold_future_steps": 4, "foothold_contact_steps": 2}, device="cpu")
        g.soles = lambda S: (S[0][:, None].expand(-1, 2, -1), None)
        g.features = lambda S, *args: S[0]
        _, target, mask = FootholdGuidance.sample(g, b, (0, 1))
        torch.testing.assert_close(target, torch.tensor([[[3., 0.], [2., 0.]]]).expand(4, -1, -1))
        self.assertTrue(mask.all())
        b.data["done"][b._row(torch.tensor(1)), 0] = True
        self.assertFalse(FootholdGuidance.sample(g, b, (0, 1))[2].any())

    def test_constant_friction_migration_preserves_output_and_clears_moments(self):
        layer, norm = torch.nn.Linear(4, 5), RunningNorm(4)
        opt = torch.optim.Adam(layer.parameters())
        layer(torch.randn(8, 4)).sum().backward(); opt.step()
        x = torch.randn(8, 4); x[:, 2] = 0.
        norm.mean[2], norm.var[2] = .03, 0.
        expected = layer(norm(x)).detach()
        old_weights = layer.weight.detach().clone()
        migrate_constant_input(layer, norm, 2, opt)
        x[:, 2] = torch.linspace(-3, 3, 8)
        torch.testing.assert_close(layer(norm(x)), expected)
        torch.testing.assert_close(layer.weight[:, :2], old_weights[:, :2])
        self.assertEqual(float(opt.state[layer.weight]["exp_avg"][:, 2].abs().sum()), 0.)

    def test_material_wrapper_declares_expanded_field(self):
        # Match the official decorated geom_friction function's metadata.
        from mjlab.envs.mdp.dr import geom_friction
        self.assertEqual(randomize_rigid_body_material.__dict__, geom_friction.__dict__)


    def test_per_foot_height_patch_geometry_in_source_yaw_frame(self):
        res = .025
        xs = np.arange(-1., 1. + res / 2, res, dtype=np.float32)
        heights = np.tile(xs, (len(xs), 1))  # z = x: bilinear interpolation is exact on a plane
        guidance = foothold_stub(self.cfg, heights)
        p = torch.tensor([[.1, .2, .7]])
        self.assertEqual(guidance.foot_patch.shape, (17 * 9, 2))  # 0.40 x 0.20 m at 2.5 cm
        self.assertAlmostEqual(float(guidance.foot_patch[:, 0].min()), -.1, places=6)
        self.assertAlmostEqual(float(guidance.foot_patch[:, 0].max()), .3, places=6)
        self.assertAlmostEqual(float(guidance.foot_patch[:, 1].min()), -.1, places=6)
        for yaw in (0., np.pi / 2):
            c, s = np.cos(yaw), np.sin(yaw)
            R = torch.tensor([[[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]], dtype=torch.float32)
            for batch in (1, 2):  # batched states, as in ``sample`` / BPTT
                p_b, R_b = p.repeat(batch, 1), R.repeat(batch, 1, 1)
                S = (p_b, R_b, torch.zeros(batch, 3), torch.zeros(batch, 3),
                     torch.zeros(batch, 29), torch.zeros(batch, 29))  # fmt: skip
                feet, _ = guidance.soles(S)
                patch = guidance.foot_height_patch(S, feet)
                self.assertEqual(patch.shape, (batch, 2 * guidance.foot_patch.shape[0]))
                # Independent expectation: a lattice point is the sole center plus H @ offset (world xy),
                # and the stored value is root z - terrain z with terrain z = x.
                world_offsets = guidance.foot_patch @ R[0, :2, :2].T
                expected = torch.cat([p[0, 2] - (feet[0, foot, 0] + world_offsets[:, 0]) for foot in range(2)])
                torch.testing.assert_close(patch, expected.expand(batch, -1), atol=1e-5, rtol=0)

    def test_features_include_per_foot_maps_and_velocity(self):
        res = .025
        xs = np.arange(-1., 1. + res / 2, res, dtype=np.float32)
        heights = np.tile(xs, (len(xs), 1))
        S = (torch.tensor([[0., 0., .7]]), torch.eye(3)[None], torch.zeros(1, 3), torch.zeros(1, 3),
             torch.zeros(1, 29), torch.zeros(1, 29))  # fmt: skip
        a = torch.zeros(1, 29)
        guidance = foothold_stub(self.cfg, heights, w_z=1.)  # 1 rad/s of the ankle links
        features = guidance.features(S, a, a, None, torch.zeros(1, 4), velocity=torch.zeros(1, 3))
        patch_points = guidance.foot_patch.shape[0]
        base = INV_DIM + guidance.mdp.scanner.num_rays + 29 * 2 + 3 + 4 + 6
        self.assertEqual(features.shape[-1], base + 2 * patch_points + 6)
        self.assertEqual(features.shape[-1], guidance.model.net[0].in_features)
        # Sole center is 3.9 cm ahead of the ankle link: omega x r = (0, 0.039, 0) m/s for w = (0, 0, 1).
        torch.testing.assert_close(features[0, -6:].reshape(2, 3), torch.tensor([[0., .039, 0.], [0., .039, 0.]]),
                                   atol=1e-6, rtol=0)  # fmt: skip
        no_velocity = foothold_stub(dict(self.cfg, foothold_foot_velocity=False), heights)
        self.assertEqual(no_velocity.model.net[0].in_features, base + 2 * patch_points)

    def test_landing_points_invert_the_training_target_frame(self):
        from instinct_mj.rl.supermimic.parkour.foothold_viz import landing_points

        R = torch.tensor([[[0., -1, 0], [1, 0, 0], [0, 0, 1]]])
        p = torch.tensor([[10., 20., 3.]])
        mu = torch.tensor([[[1., 0.], [0., 1.]]])
        world = landing_points((p, R, None, None, None, None), mu)
        torch.testing.assert_close(world, torch.tensor([[[10., 21.], [9., 20.]]]))
        # Play-time conversion must be the exact inverse of the supervised target frame.
        z = torch.zeros_like(world[..., :1])
        torch.testing.assert_close(local_xy(torch.cat((world, z), -1), p, R), mu)

    def test_foothold_viz_draws_support_colored_footprints(self):
        from instinct_mj.rl.supermimic.parkour.foothold_viz import FootholdViz

        class Recorder:
            """Minimal DebugVisualizer stand-in that records the emitted geometry."""

            def __init__(self):
                self.calls = []

            def get_env_indices(self, num_envs):
                return [0]

            def add_box(self, **kwargs):
                self.calls.append(("box", kwargs))

            def add_ellipsoid(self, **kwargs):
                self.calls.append(("ellipsoid", kwargs))

            def add_sphere(self, **kwargs):
                self.calls.append(("sphere", kwargs))

            def add_arrow(self, **kwargs):
                self.calls.append(("arrow", kwargs))

        viz = object.__new__(FootholdViz)  # drawing only reads the stored prediction and the sole size
        viz.patch = (.2, .07)
        viz.prediction = {
            "points": np.tile(np.array([[[1., 2., .5], [1., 2., .5]]]), (1, 1, 1)),
            "sigma": np.full((1, 2), .05),
            "support": np.array([[1., 0.]]),
            "feet": np.zeros((1, 2, 3)),
            "yaw": np.tile(np.eye(3), (1, 2, 1, 1)),
            "swing": np.array([[True, False]]),
        }
        recorder = Recorder()
        viz.debug_vis(recorder)
        boxes = [kwargs for kind, kwargs in recorder.calls if kind == "box"]
        self.assertEqual(len(boxes), 2)
        self.assertAlmostEqual(boxes[0]["color"][0], 0., places=6)  # left, fully supported -> green
        self.assertAlmostEqual(boxes[1]["color"][0], 1., places=6)  # right, unsupported -> red
        self.assertEqual(sum(kind == "arrow" for kind, _ in recorder.calls), 1)  # swinging foot only
        viz.clear()
        self.assertIsNone(viz.prediction)


if __name__ == "__main__":
    unittest.main()
