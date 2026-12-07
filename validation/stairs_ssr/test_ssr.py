"""CPU regression tests for the G1 SSR training contract (no simulator or checkpoint required)."""

import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.nn import functional as F

from instinct_mj.rl.stairs_ssr.algorithm import SSRAlgorithm, gae
from instinct_mj.rl.stairs_ssr.camera import selected_pixels
from instinct_mj.rl.stairs_ssr.config import SSRConfig
from instinct_mj.rl.stairs_ssr.foothold import ContactTargets
from instinct_mj.rl.stairs_ssr.mdp import _depth_camera_mismatch, amp_history_valid
from instinct_mj.rl.stairs_ssr.networks import Perception
from instinct_mj.rl.stairs_ssr.runner import DeploymentPolicy
from instinct_mj.rl.stairs_ssr.symmetry import Mirror, swap_index
from instinct_mj.rl.stairs_ssr.terrain import TerrainGeometry

ROOT = Path(__file__).resolve().parents[2]


def names():
    xml = (
        ROOT
        / "src/instinct_mj/tasks/parkour/mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml"
    )
    return [
        n.attrib["name"]
        for n in ET.parse(xml).iter("joint")
        if "name" in n.attrib and n.attrib.get("type") != "free"
    ]


class SSRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(42)
        cls.m = Mirror(names())

    def test_mirror_involutions_and_g1_signs(self):
        for size, fn in (
            (96, self.m.proprio),
            (29, self.m.action),
            (147, self.m.actor),
            (399, self.m.critic),
        ):
            x = torch.randn(7, size)
            torch.testing.assert_close(fn(fn(x)), x)
        idx = names().index("left_hip_pitch_joint")
        peer = names().index("right_hip_pitch_joint")
        self.assertEqual(self.m.joint_index[idx], peer)
        self.assertEqual(self.m.joint_sign[idx], 1)
        self.assertEqual(self.m.joint_sign[names().index("left_wrist_yaw_joint")], -1)

    def test_equivariant_encoder_and_all_decoders(self):
        net = Perception(self.m)
        h = torch.randn(3, 256)
        p = torch.randn(3, 8, 96)
        d = torch.randn(3, 1, 36, 36)
        z, v, hn, lv = net(p, d, h)
        zm, vm, hm, lvm = net(self.m.proprio(p), d.flip(-1), h[:, swap_index(256)])
        torch.testing.assert_close(zm, self.m.latent(z), atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(vm, self.m.polar(v), atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(hm, hn[:, swap_index(256)], atol=3e-6, rtol=3e-5)
        torch.testing.assert_close(lvm, lv[:, swap_index(16)], atol=3e-6, rtol=3e-5)
        hb = net.base_decoder(z[:, 16:32]).reshape(3, 18, 10)
        hf = net.foot_decoder(z[:, :16]).reshape(3, 2, 10, 5)
        torch.testing.assert_close(
            net.base_decoder(zm[:, 16:32]).reshape_as(hb),
            hb.flip(-1),
            atol=3e-6,
            rtol=3e-5,
        )
        torch.testing.assert_close(
            net.foot_decoder(zm[:, :16]).reshape_as(hf),
            hf.flip((1, 3)),
            atol=3e-6,
            rtol=3e-5,
        )
        torch.testing.assert_close(
            net.next_decoder(zm[:, 32:]),
            self.m.proprio(net.next_decoder(z[:, 32:])),
            atol=3e-6,
            rtol=3e-5,
        )

    def test_sparse_camera_matches_dense_bilinear_then_crop(self):
        raw = torch.rand(2, 1, 360, 640)
        dense = F.interpolate(raw, size=(36, 64), mode="bilinear", align_corners=False)[
            :, :, :, 14:50
        ]
        pix = selected_pixels()
        selected = raw[:, :, pix[:, 1], pix[:, 0]].reshape(2, 1, 72, 72)
        sparse = F.interpolate(
            selected, size=(36, 36), mode="bilinear", align_corners=False
        )
        torch.testing.assert_close(sparse, dense, atol=1e-7, rtol=1e-6)

    def test_terrain_translation_and_missing_support(self):
        heights = np.zeros((201, 201), dtype=np.float32)
        g = TerrainGeometry(heights, -2.5, -2.5)
        root = torch.tensor([[0.0, 0.0, 0.9]])
        sole = torch.tensor([[[0.0, 0.15, 0.0], [0.0, -0.15, 0.0]]])
        yaw = torch.zeros(1)
        fy = torch.zeros(1, 2)
        a = g.labels(root, yaw, sole, fy)
        elevated = TerrainGeometry(heights + 2, -2.5, -2.5)
        b = elevated.labels(
            root + torch.tensor([0.0, 0.0, 2.0]),
            yaw,
            sole + torch.tensor([0.0, 0.0, 2.0]),
            fy,
        )
        torch.testing.assert_close(a["hb"], b["hb"])
        torch.testing.assert_close(a["hf"], b["hf"])
        self.assertEqual(tuple(a["hb"].shape), (1, 180))
        self.assertEqual(tuple(a["hf"].shape), (1, 100))
        torch.testing.assert_close(g.deficiency(sole[..., :2], fy), torch.zeros(1, 2))
        torch.testing.assert_close(
            g.deficiency(torch.full((1, 2, 2), 20.0), fy), torch.ones(1, 2)
        )
        # Edge parallel to the shoe's long axis must detect lateral overhang.
        heights[:, 101:] = -0.2
        edge = TerrainGeometry(heights, -2.5, -2.5)
        rho = edge.deficiency(torch.zeros(1, 2, 2), fy)
        self.assertTrue(((rho > 0) & (rho < 1)).all())

    def test_cold_start_skips_airborne_foothold_inference(self):
        geometry = TerrainGeometry(np.zeros((201, 201), dtype=np.float32), -2.5, -2.5)
        cfg = SSRConfig()

        def model(state, action):
            self.fail("Foothold inference ran before the label threshold")

        reward, rho = geometry.guidance(
            model, None, None, torch.zeros(1, 3), torch.zeros(1),
            torch.tensor([[[0.0, 0.0, 0.0], [0.0, 0.0, 0.2]]]), torch.zeros(1, 2),
            torch.tensor([[False, True]]), torch.zeros(1), cfg.guidance_min_labels - 1, cfg,
        )
        torch.testing.assert_close(rho, torch.tensor([[0.0, 1.0]]))
        torch.testing.assert_close(reward, torch.tensor([-1.0 / cfg.foothold_reward_variance]).exp())

    def test_depth_zero_randomization_preserves_clamping_and_rng(self):
        image = torch.tensor([[[[-0.1], [0.3], [1.1]]]])
        with torch.random.fork_rng():
            torch.manual_seed(29)
            expected = [torch.rand(1, 1, 1, 1) for _ in range(4)][-1]
            torch.manual_seed(29)
            actual = _depth_camera_mismatch(image, SimpleNamespace(_ssr_dr_scale=0.0))
            torch.testing.assert_close(actual, image.clamp(0, 1))
            torch.testing.assert_close(torch.rand(1, 1, 1, 1), expected)

    def test_future_contact_confirmation_frame_and_reset(self):
        cfg = replace(
            SSRConfig(),
            contact_horizon=4,
            contact_confirm_steps=2,
            foothold_replay_size=32,
        )
        q = ContactTargets(2, cfg, "cpu")
        state = torch.zeros(2, 399)
        action = torch.zeros(2, 29)
        root = torch.tensor([[10.0, 20.0, 0.9], [30.0, 40.0, 0.9]])
        yaw = torch.tensor([torch.pi / 2, 0.0])
        swing = torch.zeros(2, 2, dtype=torch.bool)
        q.add_queries(state, action, root, yaw, swing)
        feet = torch.tensor(
            [[[10.0, 21.0], [10.0, 19.0]], [[31.0, 40.0], [29.0, 40.0]]]
        )
        contact = torch.ones(2, 2, dtype=torch.bool)
        q.observe(feet, contact, contact, torch.tensor([False, True]))
        self.assertEqual(q.size, 0)
        q.observe(feet, contact, contact, torch.zeros(2, dtype=torch.bool))
        self.assertEqual(
            q.size, 2
        )  # reset env's queries must never receive next-episode labels
        result = q.replay[: q.size]
        torch.testing.assert_close(result[:, 429], torch.tensor([1.0, -1.0]))
        torch.testing.assert_close(result[:, 430], torch.zeros(2), atol=1e-6, rtol=0)
        restored = ContactTargets(2, cfg, "cpu")
        restored.load_state_dict(q.state_dict())
        self.assertFalse(restored.pending.any())
        self.assertEqual(restored.seen, q.seen)

    def test_gae_timeout_uses_terminal_value_not_reset_value(self):
        r = torch.ones(2, 2, 3)
        v = torch.zeros_like(r)
        nv = torch.full_like(r, 10.0)
        done = torch.tensor([[True, True], [False, False]])
        terminated = torch.tensor([[True, False], [False, False]])
        _adv, ret = gae(r, v, nv, terminated, done)
        torch.testing.assert_close(ret[0, 0], torch.ones(3))
        torch.testing.assert_close(ret[0, 1], torch.full((3,), 10.9))

    def test_optimizer_isolation_and_prediction_gradient(self):
        cfg = replace(SSRConfig(), epochs=1, mini_batches=1, auxiliary_env_batch=2)
        alg = SSRAlgorithm(names(), cfg, "cpu")
        before = {k: v.clone() for k, v in alg.actor_critic.state_dict().items()}
        pbefore = [p.clone() for p in alg.perception.parameters()]
        obs = torch.randn(3, 2, 2064)
        batch = {
            "observation": obs,
            "initial_hidden": torch.zeros(2, 256),
            "done": torch.zeros(3, 2, dtype=torch.bool),
            "hb": torch.zeros(3, 2, 180),
            "hf": torch.zeros(3, 2, 100),
            "hb_valid": torch.ones(3, 2, 180, dtype=torch.bool),
            "hf_valid": torch.ones(3, 2, 100, dtype=torch.bool),
            "next_proprio": torch.randn(3, 2, 96),
            "next_valid": torch.ones(3, 2, dtype=torch.bool),
            "velocity": torch.randn(3, 2, 3),
        }
        metrics = alg.update_prediction(batch)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        self.assertTrue(
            any(
                not torch.equal(a, b)
                for a, b in zip(pbefore, alg.perception.parameters())
            )
        )
        for k, v in alg.actor_critic.state_dict().items():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        d = DeploymentPolicy(alg.perception, alg.actor_critic)
        outputs = d(
            torch.zeros(2, 8, 96), torch.zeros(2, 1, 36, 36), torch.zeros(2, 256)
        )
        self.assertEqual(
            [tuple(x.shape) for x in outputs],
            [(2, 29), (2, 256), (2, 18, 10), (2, 2, 10, 5), (2, 3)],
        )

    def test_terrain_specific_discriminators(self):
        alg = SSRAlgorithm(names(), replace(SSRConfig(), mini_batches=1), "cpu")
        batch = {
            "amp_policy": torch.randn(2, 2, alg.cfg.amp_frame_dim * alg.cfg.amp_history),
            "amp_reference": torch.randn(2, 2, alg.cfg.amp_frame_dim * alg.cfg.amp_history),
            "groups": torch.ones(2, 2, dtype=torch.long),
        }
        before = [
            {k: v.clone() for k, v in head.state_dict().items()}
            for head in alg.discriminators.heads
        ]
        metrics = alg.update_discriminators(batch)
        self.assertIn("AMP/discriminator_1", metrics)
        self.assertNotIn("AMP/discriminator_0", metrics)
        self.assertEqual(metrics["AMP/optimizer_steps"], 1)
        for k, v in alg.discriminators.heads[0].state_dict().items():
            torch.testing.assert_close(v, before[0][k], rtol=0, atol=0)

    def test_amp_windows_do_not_cross_motion_or_episode_reset(self):
        ref = SimpleNamespace(
            _timestamp=torch.tensor([0.08, 1.0, 0.0, 1.0]),
            reference_frame=SimpleNamespace(
                validity=torch.tensor([[True], [True], [True], [False]])
            ),
        )
        env = SimpleNamespace(
            scene={"motion_reference": ref},
            episode_length_buf=torch.tensor([4, 0, 10, 10]),
            step_dt=0.02,
        )
        self.assertEqual(
            amp_history_valid(env).flatten().tolist(), [True, False, False, False]
        )
        alg = SSRAlgorithm(names(), SSRConfig(), "cpu")
        result = alg.update_discriminators(
            {
                "amp_policy": torch.zeros(1, 2, alg.cfg.amp_frame_dim * alg.cfg.amp_history),
                "amp_reference": torch.zeros(1, 2, alg.cfg.amp_frame_dim * alg.cfg.amp_history),
                "groups": torch.zeros(1, 2, dtype=torch.long),
                "amp_valid": torch.zeros(1, 2, dtype=torch.bool),
            }
        )
        self.assertEqual(result["AMP/valid_fraction"], 0.0)
        self.assertEqual(result["AMP/optimizer_steps"], 0)
        self.assertEqual(len(alg.optimizers["discriminators"].state), 0)

    def test_all_four_updates_and_optimizer_resume(self):
        cfg = replace(
            SSRConfig(),
            epochs=1,
            mini_batches=1,
            auxiliary_env_batch=3,
            foothold_replay_size=32,
            contact_horizon=4,
        )
        alg = SSRAlgorithm(names(), cfg, "cpu")
        t, n = 3, 3
        obs = torch.randn(t, n, 2064)
        state = torch.randn(t, n, 399)
        actor = torch.randn(t, n, 147)
        with torch.no_grad():
            dist = alg.actor_critic.distribution(actor)
            action = dist.sample()
            val = alg.actor_critic.value(state)
            mval = alg.actor_critic.value(alg.mirror.critic(state))
        batch = {
            "observation": obs,
            "actor": actor,
            "state": state,
            "action": action,
            "logp": dist.log_prob(action).sum(-1),
            "mean": dist.loc,
            "std": dist.scale,
            "value": val,
            "mirror_value": mval,
            "next_value": val,
            "mirror_next_value": mval,
            "reward": torch.rand(t, n, 3),
            "done": torch.zeros(t, n, dtype=torch.bool),
            "terminated": torch.zeros(t, n, dtype=torch.bool),
            "initial_hidden": torch.zeros(n, 256),
            "hb": state[..., 119:299],
            "hf": state[..., 299:399],
            "hb_valid": torch.ones(t, n, 180, dtype=torch.bool),
            "hf_valid": torch.ones(t, n, 100, dtype=torch.bool),
            "velocity": state[..., 96:99],
            "next_proprio": torch.randn(t, n, 96),
            "next_valid": torch.ones(t, n, dtype=torch.bool),
            "amp_policy": torch.randn(t, n, cfg.amp_frame_dim * cfg.amp_history),
            "amp_reference": torch.randn(t, n, cfg.amp_frame_dim * cfg.amp_history),
            "groups": torch.tensor([0, 1, 1]).expand(t, n),
        }
        targets = ContactTargets(n, cfg, "cpu")
        targets.add_queries(
            state[0],
            action[0],
            torch.zeros(n, 3),
            torch.zeros(n),
            torch.zeros(n, 2, dtype=torch.bool),
        )
        for _ in range(2):
            targets.observe(
                torch.zeros(n, 2, 2),
                torch.ones(n, 2, dtype=torch.bool),
                torch.ones(n, 2, dtype=torch.bool),
                torch.zeros(n, dtype=torch.bool),
            )
        metrics = alg.update(batch, targets)
        self.assertTrue(all(np.isfinite(v) for v in metrics.values()))
        # Before its first optimizer step the original policy has not changed.
        # The untrained mirrored policy can still disagree; this must not reduce lr.
        self.assertLess(abs(metrics["PPO/kl"]), 1e-6)
        self.assertGreater(metrics["PPO/augmented_kl"], 1e-4)
        self.assertEqual(metrics["PPO/lr"], cfg.learning_rate)
        self.assertTrue(all(len(opt.state) > 0 for opt in alg.optimizers.values()))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.pt"
            torch.save(
                {
                    "models": alg.models.state_dict(),
                    "opts": {k: v.state_dict() for k, v in alg.optimizers.items()},
                },
                path,
            )
            saved = torch.load(path, weights_only=True)
            restored = SSRAlgorithm(names(), cfg, "cpu")
            restored.models.load_state_dict(saved["models"])
            for key, opt in restored.optimizers.items():
                opt.load_state_dict(saved["opts"][key])
                self.assertEqual(len(opt.state), len(alg.optimizers[key].state))
                for p, s in zip(opt.state.values(), alg.optimizers[key].state.values()):
                    for name in ("step", "exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(p[name], s[name])

    def test_registered_task_configuration(self):
        import instinct_mj.tasks  # noqa: F401 -- register task factories
        from instinct_mj.tasks.registry import (
            load_env_cfg,
            load_env_cls,
            load_instinct_rl_cfg,
            load_runner_cls,
        )

        task = "Instinct-stairs-Teleop-PPO-G1-V0"
        cfg = load_env_cfg(task)
        self.assertEqual(cfg.scene.num_envs, 4096)
        camera = next(s for s in cfg.scene.sensors if s.name == "camera")
        self.assertEqual((camera.pattern.width, camera.pattern.height), (640, 360))
        self.assertEqual(camera.pattern.generate_rays(None, "cpu")[0].shape[0], 5184)
        self.assertEqual(load_runner_cls(task).__name__, "StairsSSRRunner")
        self.assertEqual(load_env_cls(task).__name__, "StairsSSREnv")
        self.assertEqual(
            load_instinct_rl_cfg(task).ssr.advantage_weights, (1.0, 0.25, 0.5)
        )
        self.assertNotIn("stair_quota_stage", cfg.curriculum)
        self.assertNotIn("climb_progress", cfg.rewards["rewards"])
        self.assertNotIn("leg_symmetry_penalty", cfg.rewards["rewards"])

    def test_onnx_recurrent_export_matches_torch(self):
        import importlib.util

        if not all(importlib.util.find_spec(x) for x in ("onnx", "onnxruntime")):
            self.skipTest("optional ONNX validation dependencies unavailable")
        import onnxruntime as ort

        alg = SSRAlgorithm(names(), SSRConfig(), "cpu")
        model = DeploymentPolicy(alg.perception, alg.actor_critic).eval()
        inputs = (torch.randn(2, 8, 96), torch.rand(2, 1, 36, 36), torch.randn(2, 256))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ssr.onnx"
            names_io = [
                "history",
                "depth",
                "hidden",
                "action",
                "hidden_out",
                "hb",
                "hf",
                "v",
            ]
            torch.onnx.export(
                model,
                inputs,
                path,
                input_names=names_io[:3],
                output_names=names_io[3:],
                dynamic_axes={n: {0: "batch"} for n in names_io},
                opset_version=17,
                dynamo=False,
            )
            options = ort.SessionOptions()
            options.intra_op_num_threads = 2
            session = ort.InferenceSession(
                str(path), options, providers=["CPUExecutionProvider"]
            )
            with torch.no_grad():
                expected = model(*inputs)
            actual = session.run(
                None, {n: x.numpy() for n, x in zip(names_io[:3], inputs)}
            )
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b.numpy(), atol=2e-5, rtol=2e-4)
            # Explicit hidden-state feedback and dynamic batch dimension.
            inputs = (inputs[0][:1], inputs[1][:1], expected[1][:1])
            with torch.no_grad():
                expected = model(*inputs)
            actual = session.run(
                None, {n: x.numpy() for n, x in zip(names_io[:3], inputs)}
            )
            for a, b in zip(actual, expected):
                np.testing.assert_allclose(a, b.numpy(), atol=2e-5, rtol=2e-4)


if __name__ == "__main__":
    unittest.main()
