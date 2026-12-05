"""Bounded GPU integration test, using a scratch output and an existing actor.

Exercises real contact labels, head fitting, BPTT through active swing guidance,
full learn/log/save path, and sidecar reload. This is NOT a policy performance
experiment; the accuracy gate is bypassed only for the branch-coverage step.
Run with MUJOCO_GL=egl and --checkpoint <model.pt> --output <scratch directory>.
"""

import argparse
import copy
import json
from pathlib import Path

import torch

import instinct_mj.tasks  # noqa: F401
from instinct_mj.tasks.registry import load_env_cfg, load_env_cls, load_instinct_rl_cfg, load_runner_cls, load_vecenv_cls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--updates", type=int, default=200)
    p.add_argument("--full-policy-batch", type=int, default=0, help="Optional 32-step BPTT memory test, e.g. 1024")
    p.add_argument("--export", action="store_true", help="Check depth encoder + actor ONNX numerical parity")
    args = p.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    task = "Instinct-Parkour-Target-Amp-SuperMimic-G1-v0"
    cfg = load_env_cfg(task)
    cfg.seed = 7
    cfg.scene.num_envs = 40
    cfg.scene.terrain.terrain_generator.num_rows = 3
    cfg.scene.terrain.max_init_terrain_level = 2
    cfg.monitors = {}
    ac = load_instinct_rl_cfg(task)
    overrides = dict(foothold_enabled=True, action_smoothness_coef=.06, heightmap_resolution=.025,
                     heightmap_cache_dir="/tmp/g1_foothold_heightmaps", buffer_steps=400,
                     compile=False, compile_policy=False, wm_batch=32, wm_batches=1,
                     latent_windows=32, latent_recon_images=16, fail_windows=16,
                     pi_batch=8, horizon=8, critic_epochs=1, critic_minibatches=1,
                     foothold_batch=256, style_batch=32, style_minibatches=1,
                     warmup_steps=4, log_interval=1, save_interval=1)
    for k, v in overrides.items():
        setattr(ac, k, v)
    env = load_env_cls(task)(cfg=cfg, device="cuda:0", render_mode=None)
    vec = load_vecenv_cls(task)(env, policy_group="policy", critic_group="critic")
    runner = load_runner_cls(task)(vec, ac.to_dict(), str(out), "cuda:0")
    runner.load(args.checkpoint)
    runner.setup_training()
    stats = {k: [] for k in ("r", "r_gap", "ep_len", "term", "done")}
    runner.cfg["action_noise"] = 0.  # diagnostic actions of the deterministic deployed actor
    runner.collect(400, stats)
    with torch.no_grad():
        w = runner.buffer.sample_windows(64, 8, runner.buffer.holdout_envs)
        xi = runner.episode_context(w["lags"], runner.fr_n[w["env"]][:, None].expand(-1, 8, -1))
        z = runner.encode_depth(w["depth"][:, 0].float() / 255.)
        states, logits, _ = runner.wm_rollout(w["s"], w["a"], runner.wm_context(xi, w["a_prev"]), z)
        wm_loss, (wm_error, _) = runner.wm_err(states, logits, w["s1"], w["contact"], w["mask"])
    result = {"checkpoint": str(Path(args.checkpoint).resolve()), "collect_steps": 400,
              "sim_metrics": {k: float(torch.stack(v).float().mean()) for k, v in stats.items() if v},
              "before": runner.foothold.validate(runner.buffer),
              "friction_std": float(runner.reader.friction().std(correction=0)),
              "wm_initial_loss_per_step": float(wm_loss / 8),
              "wm_initial_8step_error": float((wm_error * w["mask"][:, -1]).sum() / w["mask"][:, -1].sum())}
    assert result["friction_std"] > .05, "friction must vary across simulation worlds"
    assert torch.isfinite(wm_loss)
    if args.export:
        import numpy as np
        import onnxruntime as ort

        export = out / "exported"
        export.mkdir()
        obs = runner.obs[:1].clone()
        runner.export_as_onnx(obs, str(export))
        options = ort.SessionOptions(); options.intra_op_num_threads = 2
        encoder = ort.InferenceSession(str(export / "0-depth_encoder.onnx"), options, providers=["CPUExecutionProvider"])
        actor = ort.InferenceSession(str(export / "actor.onnx"), options, providers=["CPUExecutionProvider"])
        depth = obs[:, runner.depth_slice].reshape(1, 8, 18, 32).cpu().numpy()
        latent = encoder.run(None, {encoder.get_inputs()[0].name: depth})[0]
        actor_input = np.concatenate((obs[:, :runner.depth_slice.start].cpu().numpy(), latent), axis=-1)
        actual = actor.run(None, {actor.get_inputs()[0].name: actor_input})[0]
        with torch.no_grad():
            gpu_expected = runner.ac.act_inference(runner.normalize_policy_obs(obs)).cpu().numpy()
            # Training enables TF32 on CUDA; compare ONNX CPU against full FP32
            # PyTorch CPU, and separately report the TF32 inference difference.
            cpu_actor = copy.deepcopy(runner.ac).cpu()
            expected = cpu_actor.act_inference(runner.normalize_policy_obs(obs).cpu()).numpy()
        result["onnx_max_abs_error"] = float(np.abs(actual - expected).max())
        result["onnx_vs_cuda_tf32_max_abs_error"] = float(np.abs(actual - gpu_expected).max())
        assert result["onnx_max_abs_error"] < 1e-4, result
    if stats.get("landing_count"):
        count = sum(stats["landing_count"])
        result["sim_metrics"].update(landing_count=float(count),
            landing_support=float(sum(stats["landing_support_sum"]) / count),
            safe_landing=float(sum(stats["safe_landing_sum"]) / count))
    before = {k: v.detach().clone() for k, v in runner.ac.state_dict().items()}
    for _ in range(args.updates):
        result["training"] = runner.foothold.update(runner.buffer)
    result["after"] = runner.foothold.validate(runner.buffer)
    assert runner.foothold.updates == args.updates, "no valid contact labels"
    assert all(torch.equal(v, runner.ac.state_dict()[k]) for k, v in before.items()), "head fitting changed actor"
    # Force the new reward path for a single disposable actor update. Never save
    # this checkpoint as a deployment candidate or report its traversal results.
    g = runner.foothold
    g.cfg["foothold_warmup_updates"], g.cfg["foothold_ramp_updates"] = 0, 1
    g.cfg["foothold_max_error_m"] = 100.
    runner.buffer.data["foothold_eligible"][..., 1] = 1.
    old_head = {k: v.detach().clone() for k, v in g.model.state_dict().items()}
    loss, value, reward, grad, survival, terms = runner.policy_update()
    assert all(torch.equal(v, g.model.state_dict()[k]) for k, v in old_head.items()), "actor update changed predictor"
    assert torch.isfinite(grad) and grad > 0
    result["active_guidance_bptt"] = {"loss": float(loss), "grad_norm": float(grad),
                                       "foothold_reward": float(terms["foothold"]),
                                       "smoothness_reward": float(terms["action_smoothness"])}
    if args.full_policy_batch:
        old_horizon, old_batch = runner.horizon, runner.cfg["pi_batch"]
        runner.horizon, runner.cfg["pi_batch"] = 32, args.full_policy_batch
        torch.cuda.reset_peak_memory_stats()
        _, _, _, full_grad, _, _ = runner.policy_update()
        assert torch.isfinite(full_grad) and full_grad > 0
        result["full_bptt"] = {"batch": args.full_policy_batch, "horizon": 32,
                               "grad_norm": float(full_grad), "peak_memory_gb": torch.cuda.max_memory_allocated() / 2**30}
        runner.horizon, runner.cfg["pi_batch"] = old_horizon, old_batch
    # Restore real gates before exercising the ordinary training loop.
    for key in ("foothold_warmup_updates", "foothold_ramp_updates", "foothold_max_error_m"):
        runner.cfg[key] = getattr(ac, key)
    before_warmup = {k: v.detach().clone() for k, v in runner.ac.state_dict().items()}
    runner.learn(runner.it + 2)
    if runner.it <= runner.policy_start_it:
        assert all(torch.equal(v, runner.ac.state_dict()[k]) for k, v in before_warmup.items()), "resume warm-up changed actor"
    saved = out / f"model_{runner.it}.pt"
    g.updates = -1
    runner._load_sidecar(str(saved))
    assert g.updates == args.updates + 2
    assert g.scale() == 0., "resumed head must revalidate before guidance"
    result["reload_updates"] = g.updates
    result["peak_memory_gb"] = torch.cuda.max_memory_allocated() / 2**30
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    if runner.writer:
        runner.writer.close()
    vec.close()


if __name__ == "__main__":
    main()
