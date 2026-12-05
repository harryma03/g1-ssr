# InstinctMJ · SuperMimic

[![mjlab](https://img.shields.io/badge/framework-mjlab-4C7AF2.svg)](https://github.com/mujocolab/mjlab)
[![MuJoCo Warp](https://img.shields.io/badge/simulator-MuJoCo%20Warp-silver.svg)](https://github.com/google-deepmind/mujoco_warp)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://docs.python.org/3/)
[![instinct_rl](https://img.shields.io/badge/training-instinct__rl-brightgreen.svg)](https://github.com/project-instinct/instinct_rl)

This branch trains the G1 perceptive shadowing parkour policy (`Instinct-Perceptive-Shadowing-G1-*`, depth camera) with
**SuperMimic**: the simulator only collects data, one differentiable world model predicts the robot state and the visual latent of
the policy's depth encoder, and the policy is trained by backpropagation through 32-step imagined rollouts. No PPO. InstinctMJ is
the `mjlab` port of [InstinctLab](https://github.com/project-instinct/InstinctLab) ([Project-Instinct](https://project-instinct.github.io/)).

![world model](src/instinct_mj/rl/supermimic/assets/world_model_simple.png)

One RTX 3090, 1024 environments: **97% success** on the 10 motions of the released dataset (diveroll, knee climb onto a 50 cm
step, jump-sit, roll vault) after 8000 iterations (3.2 h). Method, results and configuration:
[src/instinct_mj/rl/supermimic/README.md](src/instinct_mj/rl/supermimic/README.md).

The same method also trains the goal-reaching parkour policy (`Instinct-Parkour-Target-Amp-SuperMimic-G1-*`: depth camera,
target point, AMP style reward): terrain curriculum level about 6 (of 0–9), and about 90% of the 20 s episodes end without a fall after 8.4 h.

## Installation

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # if uv is not installed
uv sync
```

- Python 3.10–3.13, Linux x86_64.
- `mjlab 1.6.0` must be next to this directory as `../mjlab` (installed editable from that path).
- `instinct_rl 1.0.2` is installed from the commit recorded in `uv.lock`.

## Data and weights

Download from the [SuperMimic release](https://github.com/project-instinct/InstinctMJ/releases/latest):

- `20251116_50cm_kneeClimbStep1.zip`: the dataset. Unzip into `~/Datasets/` (the default `MOTION_FOLDER` in
  `src/instinct_mj/tasks/shadowing/perceptive/config/g1/perceptive_shadowing_cfg.py`).
- The trained policy checkpoint, its ONNX export and the world-model state (to resume training).

## Usage

```bash
# train
uv run instinct-train Instinct-Perceptive-Shadowing-G1-v0 --num-envs 1024
# evaluate (success rate per motion)
uv run python -m instinct_mj.scripts.supermimic.evaluate --checkpoint <run>/model_<it>.pt --motion-folder ~/Datasets/20251116_50cm_kneeClimbStep1 --num-envs 128
# web viewer (viser)
uv run python webplay_supermimic.py <run>/model_<it>.pt
# play + ONNX export
uv run instinct-play Instinct-Perceptive-Shadowing-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt --viewer none --export-onnx True
```

Runs are written to `logs/instinct_rl/g1_perceptive_shadowing/`.

Parkour (motion reference for the style reward in `~/Xyk/Datasets/data&model/parkour_motion_reference`, see
`src/instinct_mj/tasks/parkour/README.md`); `instinct-train` cannot parse the parkour env cfg, so use the launcher:

```bash
uv run python -m instinct_mj.scripts.supermimic.train_parkour --num-envs 1024 --agent.max-iterations 40000
uv run python webplay_parkour_supermimic.py <run>/model_<it>.pt
# gamepad teleop play (Xbox sticks instead of navigate-to-point, camera follows the robot)
uv run instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt \
  --num-envs 1 --use-onnx True --gamepad True --viewer native
# same, plus the SSR foothold predictor's imagined landing points (restored from <run>/supermimic_state_<it>.pt)
uv run instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt \
  --num-envs 1 --use-onnx True --gamepad True --viewer native --foothold-viz True
# ... and spawn on a chosen terrain cell (name or column index; level = difficulty row, 0-based)
uv run instinct-play Instinct-Parkour-Teleop-SuperMimic-G1-Play-v0 --checkpoint-file <run>/model_<it>.pt \
  --num-envs 1 --use-onnx True --gamepad True --viewer native --foothold-viz True \
  --terrain-type pyramid_stairs_inv --terrain-level 3
```

Spawn pinning (`--terrain-type/--terrain-level/--terrain-rows/--terrain-pin-all`): the play cfg generates a
4 x 10 terrain and spawns each robot on a random cell (the reset event and the curriculum re-draw cells, so the
pin is frozen across `X` resets). `--terrain-type` accepts a sub-terrain name (unique substring such as
`inv_high`, or the full name), or a column index; the available columns are printed at startup, e.g.
`0:perlin_rough, 1:perlin_rough_stand, 2:square_gaps, 3:pyramid_stairs, 4:pyramid_stairs_high,
5:pyramid_stairs_inv, 6:pyramid_stairs_inv_high, 7:boxes, 8:mesh_boxes, 9:hf_pyramid_slope_inv`.
`--terrain-level` is a row index, so with the default 4 rows only 0..3 exist; pass `--terrain-rows 10`
to reach the harder stair levels of the training terrain (bigger build, more memory).
```

Runs are written to `logs/instinct_rl/g1_parkour_supermimic/`.

## Acknowledgements

This work builds on **SuperMimic** (Liao et al., CoRL 2026), whose method this branch follows, and on
[**supermimic_vibed**](https://github.com/zita-ch/supermimic_vibed) by Chong Zhang (ETH Zurich, MIT License), the open
reproduction from which the world model, replay buffer, rotation utilities and training loop were adapted. Many thanks to the
authors of both. This branch is not affiliated with the SuperMimic authors.

```bibtex
@misc{liao2026supermimic,
  title         = {SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model},
  author        = {Liao, Qiayuan and Shao, Yiyang and Long, Junfeng and Zakka, Kevin and Horowitz, Roberto and Abbeel, Pieter and Sreenath, Koushil},
  year          = {2026},
  eprint        = {2610.28480},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  note          = {CoRL 2026},
  url           = {https://arxiv.org/abs/2610.28480}
}

@misc{zhang2026supermimicvibed,
  title        = {supermimic\_vibed: an open reproduction of SuperMimic},
  author       = {Zhang, Chong},
  year         = {2026},
  howpublished = {\url{https://github.com/zita-ch/supermimic_vibed}}
}
```

## License

[CC BY-NC 4.0](LICENSE): no commercial use. Contributions: see [CONTRIBUTING.md](CONTRIBUTING.md) and
[CONTRIBUTOR_AGREEMENT.md](CONTRIBUTOR_AGREEMENT.md).

Checkpoints trained outside InstinctMJ are not compatible: the joint order comes from the MJCF and differs from IsaacLab.
