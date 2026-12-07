"""CPU tests of the actual SSR tensor modules; no simulation runtime required."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
import weakref
import xml.etree.ElementTree as ET

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
if importlib.util.find_spec("instinct_rl") is None or importlib.util.find_spec("mjlab") is None:
    # Avoid only the package initializer's eager simulator-wrapper import.
    # All SSR modules underneath this package are imported from their source.
    package = types.ModuleType("instinct_mj.rl")
    package.__path__ = [str(ROOT / "src" / "instinct_mj" / "rl")]
    sys.modules[package.__name__] = package

from instinct_mj.rl.stairs_ssr.algorithm import SSRAlgorithm, gae
from instinct_mj.rl.stairs_ssr.bidirectional import BidirectionalDeploymentPolicy, BidirectionalSSRRunner
from instinct_mj.rl.stairs_ssr.config import BidirectionalSSRConfig, SSRConfig
from instinct_mj.rl.stairs_ssr.curriculum import BidirectionalCurriculumCfg, BidirectionalCurriculumManager
from instinct_mj.rl.stairs_ssr.memory import edge_totals
from instinct_mj.rl.stairs_ssr.runner import StairsSSRRunner
from instinct_mj.rl.stairs_ssr.route import (
    BACKWARD, FINISH, FORWARD, HOLD, bidirectional_style_pair, command_direction,
    forward_style_pair, next_phase,
)
from instinct_mj.rl.stairs_ssr.symmetry import swap_index
from instinct_mj.rl.stairs_ssr.terrain import TerrainGeometry


def joint_names():
    path = ROOT / "src/instinct_mj/tasks/parkour/mjcf/g1_29dof_torsoBase_popsicle_with_shoe.xml"
    return [n.attrib["name"] for n in ET.parse(path).iter("joint")
            if "name" in n.attrib and n.attrib.get("type") != "free"]


def algorithm(bidirectional=True):
    cfg = (BidirectionalSSRConfig if bidirectional else SSRConfig)(
        epochs=1, mini_batches=1, auxiliary_env_batch=2, discriminator_replay_size=0
    )
    return SSRAlgorithm(joint_names(), cfg, "cpu")


class BidirectionalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(29)

    def test_migration_and_no_privileged_deployment_inputs(self):
        old, new = algorithm(False), algorithm()
        runner = BidirectionalSSRRunner.__new__(BidirectionalSSRRunner)
        runner.alg, runner.cfg = new, new.cfg
        runner.joint_names, runner.device = joint_names(), torch.device("cpu")
        runner.log_dir, runner.hidden = None, torch.zeros(2, 256)
        runner.mode = runner.teacher_perception = None
        runner.curriculum = BidirectionalCurriculumManager(BidirectionalCurriculumCfg())
        runner._configure_optimizers()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "baseline.pt"
            torch.save({"format": "g1-stairs-ssr-v1", "joint_names": joint_names(),
                        "model_state_dict": old.models.state_dict()}, path)
            from contextlib import redirect_stdout
            from io import StringIO

            with redirect_stdout(StringIO()):
                runner.load(path)
        self.assertEqual(runner.mode, "pretrained")
        self.assertIsNone(runner.teacher_perception)
        obs = torch.randn(2, 2064)
        obs[:, 7 * 96 + 6] = torch.tensor([0.4, -0.25])
        h = torch.randn(2, 256)
        a, h_old = old.encode(obs, h)
        b, h_new = new.encode(obs, h)
        torch.testing.assert_close(a, b[:, :147], rtol=0, atol=0)
        torch.testing.assert_close(h_old, h_new, rtol=0, atol=0)
        torch.testing.assert_close(old.actor_critic(a), new.actor_critic(b), rtol=0, atol=0)
        hist, depth = new.inputs(obs)
        outputs = runner.deployment_policy()(hist, depth, h)
        torch.testing.assert_close(outputs[0], new.actor_critic(b))
        self.assertEqual(outputs[-1].shape, (2, 19, 11))

    def test_curriculum_waits_promotes_downgrades_and_restores(self):
        cfg = BidirectionalCurriculumCfg(window_size=2, min_episodes=2, downgrade_windows=2)
        manager = BidirectionalCurriculumManager(cfg)
        sample = dict(episodes=2, round_trip=0.9, fall=0.05, rmse=0.02,
                      edge_error=0.05, forward=0.95, baseline=1.0)
        self.assertEqual(manager.stage, 0)
        self.assertEqual(manager.forward_only_ratio, 1.0)
        for _ in range(5):
            self.assertFalse(manager.update({**sample, "forward": 0.5}))
        forward_only = dict(sample, episodes=0, round_trip=0.0)
        self.assertFalse(manager.update(forward_only))
        self.assertTrue(manager.update(forward_only))
        self.assertEqual(manager.stage, 1)
        for _ in range(4):
            self.assertFalse(manager.update(dict(sample, round_trip=0.5)))
        while manager.stage < 2:
            manager.update(sample)
        for _ in range(5):
            self.assertFalse(manager.update({**sample, "rmse": 0.06}))
        for _ in range(2 * (6 - manager.difficulty)):
            manager.update(sample)
            self.assertGreaterEqual(manager.forward_only_ratio, 0.3)
        copy = BidirectionalCurriculumManager(cfg)
        copy.load_state_dict(manager.state_dict())
        self.assertEqual(copy.stage, 4)
        self.assertEqual(copy.backward_steps, 5)
        for _ in range(3):
            copy.update({**sample, "round_trip": 0.3})
        self.assertEqual(copy.stage, 3)

    def test_route_and_hidden_across_hold_reverse_rollout_and_done(self):
        alg = algorithm()
        phase = torch.tensor([FORWARD, FORWARD])
        h = torch.zeros(2, 256)
        obs = torch.randn(2, 2064)
        for tick, (progress, expected) in enumerate(((0.4, FORWARD), (1.1, HOLD),
                                                     (1.1, BACKWARD), (0.08, FINISH))):
            value = torch.full((2,), progress)
            phase = next_phase(phase, torch.full((2,), 0.5), value, torch.ones(2),
                               torch.ones(2), torch.full((2,), 0.4), torch.zeros(2),
                               torch.zeros(2, dtype=torch.bool))
            self.assertTrue((phase == expected).all())
            obs[:, 7 * 96 + 6] = {FORWARD: 0.4, HOLD: 0, BACKWARD: -0.2, FINISH: 0}[expected]
            if tick == 2:
                # The collector snapshots this state for the next rollout.
                start_hidden = h.clone()
                torch.testing.assert_close(h, start_hidden, rtol=0, atol=0)
            _, h = alg.encode(obs, h)
            self.assertGreater(float(h.norm()), 0)
        h = h.masked_fill(torch.tensor([[True], [False]]), 0)
        self.assertEqual(float(h[0].norm()), 0)
        self.assertGreater(float(h[1].norm()), 0)

    def test_rear_geometry_and_reflection(self):
        size = 201
        grid = torch.arange(size).expand(size, -1).float() * 0.025
        geom = TerrainGeometry(grid, -2.5, -2.5)
        root = torch.tensor([[0.0, 0.0, 0.7], [0.0, 0.0, 0.9]])
        labels, valid, xy = geom.rear_labels(root, torch.tensor([0.0, torch.pi / 2]), (19, 11))
        self.assertTrue(valid.all())
        torch.testing.assert_close(labels, xy[..., 0] + 2.5 - root[:, 2, None])
        alg = algorithm()
        p = alg.perception
        h = torch.randn(2, 256)
        rear = p.rear_head(h)
        reflection = p.rear_head(h[:, swap_index(256)])
        torch.testing.assert_close(reflection, rear[:, swap_index(32)])
        torch.testing.assert_close(p.rear_decoder(reflection).reshape(-1, 19, 11),
                                   p.rear_decoder(rear).reshape(-1, 19, 11).flip(-1))
        features = torch.randn(2, 179)
        torch.testing.assert_close(alg.mirror.actor(alg.mirror.actor(features)), features)

    def test_edge_metric_and_style_trace_boundary(self):
        target = torch.zeros(1, 19, 11)
        target[:, 8:] = 0.1
        pred = torch.zeros_like(target)
        pred[:, 9:] = 0.1
        error, count = edge_totals(pred.flatten(1), target.flatten(1),
                                   torch.ones_like(target.flatten(1), dtype=torch.bool), (19, 11))
        self.assertAlmostEqual(float(error / count), 0.1, places=6)
        r = torch.ones(4, 1, 3)
        v = torch.zeros_like(r)
        done = torch.zeros(4, 1, dtype=torch.bool)
        mask = torch.tensor([[True], [False], [False], [True]])
        adv, _ = gae(r, v, v, done, done, 1.0, 1.0, mask, mask.roll(-1, 0))
        torch.testing.assert_close(adv[:, 0, 2], torch.tensor([1., 0., 0., 1.]))
        torch.testing.assert_close(adv[:, 0, 0], torch.tensor([4., 3., 2., 1.]))

    def test_signed_tracking_and_amp_pair_selection(self):
        command = torch.tensor([0.3, -0.3, -0.3, 0.0])
        actual = torch.tensor([0.25, -0.25, 0.25, 0.0])
        direction = command_direction(command)
        torch.testing.assert_close(direction * actual, torch.tensor([0.25, 0.25, -0.25, 0.0]))
        previous = torch.tensor([0.3, 0.3, -0.3, 0.3])
        self.assertEqual(forward_style_pair(previous, command).tolist(), [True, False, False, False])

    def test_freezing_keeps_optimizer_state_and_critic_trainable(self):
        runner = BidirectionalSSRRunner.__new__(BidirectionalSSRRunner)
        runner.alg = algorithm()
        runner.cfg = runner.alg.cfg
        runner.curriculum = BidirectionalCurriculumManager(BidirectionalCurriculumCfg())
        runner._configure_optimizers()
        runner._apply_freeze()
        critic = next(runner.alg.actor_critic.critics.parameters())
        self.assertTrue(critic.requires_grad)
        opt = runner.alg.optimizers["prediction"]
        params = tuple(opt.param_groups[1]["params"])
        self.assertTrue(params[0].requires_grad)
        self.assertEqual(opt.param_groups[1]["lr"], runner.cfg.learning_rate)
        self.assertTrue(next(runner.alg.actor_critic.experts.parameters()).requires_grad)
        self.assertFalse(next(runner.alg.actor_critic.residual.parameters()).requires_grad)
        runner.curriculum.difficulty = 1
        runner._apply_freeze()
        self.assertTrue(params[0].requires_grad)
        self.assertEqual(opt.param_groups[1]["lr"], runner.cfg.learning_rate * runner.cfg.perception_lr_scale)
        self.assertTrue(next(runner.alg.actor_critic.residual.parameters()).requires_grad)
        opt.zero_grad(set_to_none=True)
        params[0].sum().backward()
        opt.step()
        moment = opt.state[params[0]]["exp_avg"].clone()
        runner.curriculum.difficulty = 0
        runner._apply_freeze()
        runner.curriculum.difficulty = 1
        runner._apply_freeze()
        torch.testing.assert_close(opt.state[params[0]]["exp_avg"], moment)

    def test_public_train_cli_maps_options_to_registered_task(self):
        from dataclasses import dataclass, field
        from types import SimpleNamespace

        path = ROOT / "scripts" / "stairs" / "train_bidirectional_ssr.py"
        spec = importlib.util.spec_from_file_location("train_bidirectional_ssr", path)
        launcher = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(launcher)

        @dataclass(frozen=True)
        class Config:
            num_envs: int = 1024
            device: str | None = None
            agent: object = field(default_factory=lambda: SimpleNamespace(ssr=BidirectionalSSRConfig()))
            env: object = field(default_factory=SimpleNamespace)

            @staticmethod
            def from_task(task):
                if task != "Instinct-stairs-Bidirectional-SSR-G1-v0":
                    raise AssertionError(task)
                return Config()

        scratch = launcher.training_config(launcher.parse_args(["--legacy-training"]), Config)
        self.assertEqual(scratch.agent.ssr_mode, "scratch")
        self.assertIsNone(scratch.agent.ssr_checkpoint)
        self.assertEqual(scratch.num_envs, 4096)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "baseline.pt"
            checkpoint.touch()
            args = launcher.parse_args([
                "--checkpoint", str(checkpoint), "--num-envs", "16", "--max-iterations", "2",
                "--num-steps-per-env", "256", "--episode-length-s", "30",
                "--rear-map-shape", "21", "13", "--rear-map-coef", "1.5",
            ])
            cfg = launcher.training_config(args, Config)
        self.assertEqual(cfg.num_envs, 16)
        self.assertEqual(cfg.agent.max_iterations, 2)
        self.assertEqual(cfg.agent.num_steps_per_env, 256)
        self.assertEqual(cfg.agent.ssr.rear_map_shape, (21, 13))
        self.assertEqual(cfg.agent.ssr.rear_map_coef, 1.5)
        self.assertEqual(cfg.env.episode_length_s, 30)

    @unittest.skipUnless(importlib.util.find_spec("mjlab"), "requires mjlab task config")
    def test_solver_defaults_are_local_to_bidirectional_training(self):
        from instinct_mj.tasks.stairs.config.g1 import bidirectional_ssr_cfg, ssr_cfg

        def settings(cfg):
            sim = cfg.sim
            return (sim.mujoco.iterations, sim.mujoco.ls_iterations, sim.nconmax, sim.njmax)

        train = bidirectional_ssr_cfg.env_cfg()
        self.assertEqual(settings(train), (20, 40, 64, 384))
        self.assertIn("reset_limb_clearance", train.events)
        self.assertEqual(settings(ssr_cfg.env_cfg()), (10, 20, 128, 700))
        play = bidirectional_ssr_cfg.play_env_cfg()
        self.assertEqual(settings(play), (10, 20, 128, 700))
        self.assertNotIn("reset_limb_clearance", play.events)

    def test_batched_prediction_matches_sequential_reset_semantics(self):
        model = algorithm().perception.eval()
        history = torch.randn(4, 2, 8, 96)
        depth = torch.rand(4, 2, 1, 36, 36)
        initial = torch.randn(2, 256)
        reset = torch.tensor([[False, False], [False, True], [False, False], [True, False]])
        with torch.no_grad():
            batched = model.forward_sequence(history, depth, initial, reset)
            hidden = initial
            sequential = []
            for hist, image, done in zip(history, depth, reset):
                outputs = model(hist, image, hidden.masked_fill(done[:, None], 0))
                hidden = outputs[2]
                sequential.append(outputs)
        for actual, expected in zip(batched, zip(*sequential)):
            torch.testing.assert_close(actual, torch.stack(expected), rtol=1e-5, atol=1e-6)

    def test_rollout_released_before_next_collection(self):
        from contextlib import redirect_stdout
        from io import StringIO

        def collect():
            if allocations:
                self.assertIsNone(allocations[-1]())
            reward = torch.zeros(2, 2, 3)
            allocations.append(weakref.ref(reward))
            runner.episode_logs = [(1, {"Episode_Reward/tracking/sum": 1.25})]
            return {
                "reward": reward, "done": torch.zeros(2, 2, dtype=torch.bool),
                "terminated": torch.zeros(2, 2, dtype=torch.bool),
            }

        runner = StairsSSRRunner.__new__(StairsSSRRunner)
        allocations = []
        runner.collect = collect
        runner.alg = types.SimpleNamespace(
            models=torch.nn.Identity(),
            update=lambda *_: {"Prediction/terrain_reconstruction_loss": 0.25, "Prediction/tbptt_steps": 128},
        )
        runner.current_learning_iteration = 0
        runner.env = types.SimpleNamespace(num_envs=2)
        runner.num_steps_per_env = 2
        runner.profile_memory = False
        runner.targets = types.SimpleNamespace(seen=0)
        runner.log_dir = runner.writer = None
        runner.episode_logs = []
        runner.train_cfg = {"log_interval": 1}
        terrain = types.SimpleNamespace(terrain_levels=torch.zeros(2))
        runner.base = types.SimpleNamespace(scene=types.SimpleNamespace(terrain=terrain))
        runner.base.unwrapped = runner.base
        output = StringIO()
        with redirect_stdout(output):
            runner.learn(3)
        self.assertIn("[SSR] iter 1\n  task=0.0000\n  foothold=0.0000\n  style=0.0000\n", output.getvalue())
        self.assertIn("  episode_reward_sums\n    tracking=1.25\n", output.getvalue())
        self.assertIn("  prediction\n    terrain_reconstruction_loss=0.25\n    tbptt_steps=128\n", output.getvalue())
        self.assertEqual(len(allocations), 3)
        self.assertIsNone(allocations[-1]())

    def test_auxiliary_windows_keep_environment_order_and_episode_boundaries(self):
        from instinct_mj.rl.stairs_ssr.sequence_buffer import AuxiliarySequences

        buffer = AuxiliarySequences(length=4, sample_count=2, burn_in=1)

        def make(start):
            samples = torch.arange(start, start + 4).reshape(2, 2)
            return {
                "observation": samples[..., None].float(),
                "initial_hidden": torch.tensor([[1.0], [2.0]]),
                "done": samples == 2,
                "state": torch.zeros(2, 2, 399),
                "actor": torch.zeros(2, 2, 179),
                "rear": torch.zeros(2, 2, 1),
                "rear_valid": torch.ones(2, 2, 1, dtype=torch.bool),
                "rear_covered": torch.ones(2, 2, 1, dtype=torch.bool),
                "terrain_class": torch.tensor([[0, 1], [0, 1]]),
            }

        self.assertIsNone(buffer.append(make(0)))
        latest = make(4)
        latest["teacher_action"] = torch.ones(2, 2, 29)
        latest["teacher_valid"] = torch.ones(2, 2, dtype=torch.bool)
        batch = buffer.append(latest)
        torch.testing.assert_close(batch["observation"][..., 0], torch.arange(8).reshape(4, 2).float())
        self.assertEqual(batch["done"].nonzero().tolist(), [[1, 0]])
        self.assertEqual(batch["burn_in"], 1)
        self.assertFalse(batch["teacher_valid"][:2].any())
        self.assertTrue(batch["teacher_valid"][2:].all())
        torch.testing.assert_close(batch["teacher_action"][2:], latest["teacher_action"])
        self.assertEqual(buffer.steps, 0)
        self.assertEqual(buffer.fragments, [])

    def test_unified_window_replays_16_context_and_128_training_steps(self):
        from instinct_mj.rl.stairs_ssr.sequence_buffer import AuxiliarySequences

        buffer = AuxiliarySequences(144, 2, 16, update_interval=4)
        windows = []
        for start in range(0, 288, 32):
            ticks = torch.arange(start, start + 32)[:, None].expand(-1, 2)
            mask = torch.ones(32, 2, 1, dtype=torch.bool)
            window = buffer.append({
                "observation": ticks[..., None].float(), "done": ticks == 100,
                "initial_hidden": torch.full((2, 1), float(start)),
                "actor": torch.zeros(32, 2, 179), "state": torch.zeros(32, 2, 461),
                "rear_valid": mask, "rear_covered": mask,
                "terrain_class": torch.zeros_like(ticks),
            })
            if window is not None:
                windows.append(window)
        self.assertEqual(len(windows), 2)
        for start, window in zip((0, 128), windows):
            torch.testing.assert_close(window["observation"][16:, 0, 0],
                                       torch.arange(start + 16, start + 144).float())
            self.assertEqual(window["initial_hidden"][0, 0].item(), start)
        self.assertTrue(windows[0]["done"][100].all())

    def test_unified_map_and_full_window_gradient(self):
        cfg = BidirectionalSSRConfig(unified_terrain=True, rear_map_shape=(22, 11), tbptt_steps=128)
        alg = SSRAlgorithm(joint_names(), cfg, "cpu")
        g = TerrainGeometry(torch.zeros(200, 200), -2.5, -2.5)
        height, valid, xy = g.local_map(torch.tensor([[0., 0., 0.8]]), torch.zeros(1))
        self.assertEqual(tuple(height.shape), (1, 242))
        self.assertTrue(valid.all())
        torch.testing.assert_close(height, torch.full((1, 242), -0.8))
        torch.testing.assert_close(xy[0, [0, -1]], torch.tensor([[-0.9, -0.5], [1.2, 0.5]]))
        state = torch.randn(2, 461)
        torch.testing.assert_close(alg.mirror.critic(alg.mirror.critic(state)), state)
        self.assertEqual(alg.actor_critic.value(state).shape, (2, 3))
        self.assertEqual(alg.foothold(state, torch.zeros(2, 29))[0].shape, (2, 2, 2))
        features = torch.randn(128, 2, 256, requires_grad=True)
        reset = torch.zeros(128, 2, dtype=torch.bool)
        reset[64, 1] = True
        hidden = alg.perception.gru.forward_sequence(features, torch.zeros(2, 256), reset)
        prediction = alg.perception.decode_terrain(hidden[-1])
        grad, = torch.autograd.grad(prediction.square().mean(), (features,))
        self.assertGreater(torch.count_nonzero(grad[0, 0]).item(), 0)
        self.assertEqual(torch.count_nonzero(grad[:64, 1]).item(), 0)

    def test_reverse_style_requires_matching_reference_and_phase(self):
        previous = torch.tensor([-.2, -.2, -.2, .4, .4, 0.])
        current = torch.tensor([-.2, -.2, -.2, -.2, .4, .4])
        flat = torch.tensor([True, False, True, True, False, True])
        valid = torch.tensor([True, True, False, True, True, True])
        self.assertEqual(bidirectional_style_pair(previous, current, flat, valid).tolist(),
                         [True, False, False, False, True, False])

    def test_unified_foothold_replay_preserves_signed_backward_target(self):
        from instinct_mj.rl.stairs_ssr.foothold import ContactTargets

        cfg = BidirectionalSSRConfig(unified_terrain=True, rear_map_shape=(22, 11))
        targets = ContactTargets(1, cfg, "cpu")
        targets.add_queries(torch.zeros(1, 461), torch.zeros(1, 29), torch.zeros(1, 3),
                            torch.zeros(1), torch.tensor([[False, True]]))
        for _ in range(cfg.contact_confirm_steps):
            targets.observe(torch.tensor([[[-0.25, 0.1], [0.1, 0.]]]),
                            torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 2, dtype=torch.bool),
                            torch.zeros(1, dtype=torch.bool))
        state, action, foot, xy = targets.sample(1)
        self.assertEqual((state.shape[-1], action.shape[-1], foot.item()), (461, 29, 0))
        torch.testing.assert_close(xy, torch.tensor([[-0.25, 0.1]]))

    def test_ppo_and_prediction_update_with_finite_gradients(self):
        alg = algorithm()
        alg.cfg.tbptt_steps = 2
        obs = torch.randn(4, 2, 2064)
        obs[:, :, 7 * 96 + 6] = torch.tensor([0.4, -0.25])
        hidden = torch.zeros(2, 256)
        done = torch.tensor([[False, False], [False, True], [False, False], [False, False]])
        with torch.no_grad():
            actor = []
            for x, ended in zip(obs, done):
                features, hidden = alg.encode(x, hidden)
                actor.append(features)
                hidden = hidden.masked_fill(ended[:, None], 0)
            actor = torch.stack(actor)
            state = torch.randn(4, 2, 399)
            dist = alg.actor_critic.distribution(actor)
            action = dist.sample()
            values = alg.actor_critic.value(state)
            mirrors = alg.actor_critic.value(alg.mirror.critic(state))
        valid = lambda n: torch.ones(4, 2, n, dtype=torch.bool)
        style = actor[..., 6] > 0
        batch = dict(
            observation=obs, initial_hidden=torch.zeros(2, 256), actor=actor, state=state,
            action=action, reward=torch.rand(4, 2, 3), done=done, terminated=done,
            logp=dist.log_prob(action).sum(-1), mean=dist.loc, std=dist.scale.detach(),
            value=values, next_value=values, mirror_value=mirrors, mirror_next_value=mirrors,
            style_mask=style, next_style_mask=style, hb=torch.randn(4, 2, 180),
            hf=torch.randn(4, 2, 100), hb_valid=valid(180), hf_valid=valid(100),
            next_valid=~done, next_proprio=torch.randn(4, 2, 96), velocity=torch.randn(4, 2, 3),
            rear=torch.randn(4, 2, 209), rear_valid=valid(209), rear_covered=valid(209),
            teacher_action=torch.randn(4, 2, 29), teacher_valid=style,
        )
        weight = next(alg.perception.gru.h_proj.parameters())
        before = weight.detach().clone()
        from copy import deepcopy

        reference = deepcopy(alg)
        # Compare the accumulated gradients directly. Adam can amplify
        # rounding differences for parameters with nearly zero gradients.
        for learner in (alg, reference):
            learner.optimizers["ppo"] = torch.optim.SGD(
                learner.actor_critic.parameters(), lr=alg.cfg.learning_rate
            )
        alg.cfg.ppo_max_samples = 3
        torch.manual_seed(83)
        ppo = alg.update_ppo(batch)
        torch.manual_seed(83)
        expected_ppo = reference.update_ppo(batch)
        self.assertEqual(ppo["PPO/optimizer_steps"], expected_ppo["PPO/optimizer_steps"])
        self.assertLess(ppo["PPO/microbatch_samples"], ppo["PPO/minibatch_samples"])
        for actual, expected in zip(alg.actor_critic.parameters(), reference.actor_critic.parameters()):
            torch.testing.assert_close(actual.grad, expected.grad, atol=1e-6, rtol=1e-5)
            torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        metrics = ppo | alg.update_prediction(batch)
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        self.assertEqual(getattr(alg, "skipped", {}), {})
        self.assertFalse(torch.equal(weight, before))

    @unittest.skipUnless(importlib.util.find_spec("onnx") and importlib.util.find_spec("onnxruntime"),
                         "requires onnx and onnxruntime")
    def test_onnx_multistep(self):
        import onnxruntime

        alg = algorithm()
        model = BidirectionalDeploymentPolicy(alg.perception, alg.actor_critic, (19, 11)).eval()
        h = torch.zeros(2, 256)
        hist, depth = torch.randn(2, 8, 96), torch.rand(2, 1, 36, 36)
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            path = Path(directory) / "policy.onnx"
            names = ("proprio_history", "depth", "hidden_in")
            torch.onnx.export(model, (hist, depth, h), path, input_names=names,
                              opset_version=17, dynamo=False)
            session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            oh = h.numpy().copy()
            for speed in (0.4, 0.4, 0.0, -0.25, -0.25):
                hist[:, -1, 6] = speed
                pt = model(hist, depth, h)
                ort = session.run(None, dict(zip(names, (hist.numpy(), depth.numpy(), oh))))
                for a, b in zip(pt, ort):
                    torch.testing.assert_close(a, torch.from_numpy(b), rtol=1e-5, atol=1e-6)
                h, oh = pt[1], ort[1]


if __name__ == "__main__":
    unittest.main()
