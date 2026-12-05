# Stairs Task (`Instinct-stairs-Teleop-SuperMimic-G1-V0`)

G1 SuperMimic stair-climbing policy: **the same network, algorithm and reward set as the parkour
task**, but with exactly three terrains (flat / up-stairs / down-stairs) and an AMP reference
mixture of **35% up-stairs + 35% down-stairs + 30% original flat parkour**.

**Task IDs**

| id | purpose |
|---|---|
| `Instinct-stairs-Teleop-SuperMimic-G1-V0` | training |
| `Instinct-stairs-Teleop-SuperMimic-G1-Play-v0` | Xbox teleop play of a trained checkpoint |

The parkour task (`Instinct-Parkour-*`) stays registered and untouched, so both can be trained and
compared from the same repo.

---

## 1. What changed relative to the parkour task

| | parkour task | stairs task |
|---|---|---|
| terrains | 10 columns: perlin rough ×2, square gaps, 4 stair columns, boxes, mesh boxes, inverted slope | **3 columns: `flat`, `stairs_up`, `stairs_down`** |
| env allocation | by 10-column proportion | 30% flat / 35% up / 35% down |
| AMP mixture | 70% parkour / 15% up / 15% down | **30% parkour(flat) / 35% up / 35% down** |
| reference ↔ terrain | one global mixture for every env | **each env only samples the group of its own terrain column** |
| stair geometry | tread 0.30 m, riser 0.05-0.23 m | **tread 0.20 m, riser 0.13 → 0.20 m** (level 0 == the AMP stair) |
| stair command speed | 0.15-0.80 m/s | **0.20-0.55 m/s** (AMP stair speed is 0.40/0.38 m/s) |
| terrain columns | allocated by proportion (mjlab path) | **enforced 30/35/35** by the `assign_terrain_quota` startup event, and each env keeps its column for life (the return-based column sampler is removed) |
| root-height termination | `root_z - clamp(origin_z,0) < 0.5` (absolute) | **`<-2.0` absolute floor**: the up-stairs spawn platform is at z = -1.17, so the parkour rule killed 35% of the envs at birth |
| terrain curriculum | velocity tracking only | **velocity tracking + > 2 m travel from spawn** (`terrain_levels_by_travel`), standing-command episodes neutral |
| command ranges | assigned once at init | re-derived on every reset (`refresh_command_ranges`) |
| motion preprocessing | parkour `AmassMotionCfg` | **the same subclass** (start-in-middle, 50 Hz resampling) — asserted field by field |
| network | MoE actor + depth encoder + critic + AMP discriminator | **identical** (asserted by `scripts/stairs/check_stairs_task.py`) |

Everything else — observations, rewards, terminations, domain randomization, actuator delay model,
SSR foothold head, SuperMimic hyperparameters — is inherited from the parkour task.

## 2. Train

`--agent.foothold-enabled True` and `--agent.heightmap-resolution 0.025` are mandatory (same as the
parkour task: the second one otherwise trips the heightmap/foothold init assertion).

```bash
MUJOCO_GL=egl .venv/bin/python -m instinct_mj.scripts.supermimic.train_stairs \
  --num-envs 1024 --device cuda:0 \
  --agent.max-iterations 300000 --agent.save-interval 5000 \
  --agent.run-name stairs_v1 \
  --agent.foothold-enabled True --agent.heightmap-resolution 0.025
```

Logs go to `logs/instinct_rl/g1_stairs_supermimic/<timestamp>_stairs_v1/`.

**Per-column scalars.** The runner logs one set of numbers *per terrain column* (the names come from
the task's own terrain generator, so the same code reports the parkour task's 10 columns):

| scalar | meaning |
|---|---|
| `terrain_level/<column>` | mean curriculum level of the environments standing on that column |
| `ep_len/<column>` | mean episode length (control steps) of the episodes that ended on that column in the log window |
| `term_frac/<column>` | fraction of those episodes that ended by *termination* (a fall) instead of a timeout |

This is the honest "is the stair column learning?" signal — the aggregate `sim/terrain_level` mixes
flat with both stair columns, so a stalled stair column can hide behind a healthy flat one. The
console line also appends a compact `lvl[flat=.. stair=.. ...]` for tasks with at most 4 columns.
A healthy stairs run looks like: `term_frac/stairs_up` falling below `term_frac/flat`'s level,
`ep_len/stairs_up` climbing, and `terrain_level/stairs_up` above 1-2 by ~20k iterations. Resume with an absolute
`--agent.load-run`; any terrain/reward change invalidates the critic scale, so warm the world model
first (`--agent.wm-only-iters <it + 500>`).

The generic entry point works too:
`python -m instinct_mj.scripts.supermimic.train_parkour --task Instinct-stairs-Teleop-SuperMimic-G1-V0 ...`.

## 3. Play (Xbox teleop)

**Recommended entry: `scripts/stairs/play_stairs.py`.** It runs the stock play loop (gamepad, ONNX,
viewer, foothold viz — same flags as `instinct-play`) and additionally places the robot on the flat
platform **in front of the first step** instead of on the middle of the cell:

```bash
python scripts/stairs/play_stairs.py \
  --checkpoint-file logs/instinct_rl/g1_stairs_supermimic/<run>/model_50000.pt \
  --gamepad --viewer native --gamepad-max-lin-x 0.8 \
  --terrain-type stairs_up --terrain-level 0        # 0 = the AMP stair, 9 = steepest
```

The generator's spawn origin is the centre of the 2.5 m platform, so a stock play episode starts with
~1.25 m of flat walking before anything stair-like happens. `play_stairs.py` shifts the pinned cell's
origin outward by `platform_half − --spawn-distance` (default `0.35` m), so the robot starts 0.35 m
before the first riser on flat ground, facing the stairs. Measured on the real map: the first riser
is 0.31 m ahead of the spawn and the spawn is exactly at platform height. `--spawn-mode center`
restores the old behaviour; `--spawn-distance` tunes the gap.

`--use-onnx` / `--export-onnx` and `--foothold-viz` also work for this task: they are features of the
SuperMimic parkour task family (same runner, same policy/observation groups, same foothold head), and
the play script's guard is now a capability check instead of a `"Parkour" in task_id` name check.
With `--export-onnx True --use-onnx True` the artifacts land in `<run>/exported/` and are loaded from
there in the same run; drop `--use-onnx` to play the PyTorch policy instead (identical weights).

Everything below still works and is what `play_stairs.py` delegates to.


```bash
.venv/bin/instinct-play Instinct-stairs-Teleop-SuperMimic-G1-Play-v0 \
  --checkpoint-file <run>/model_<it>.pt --num-envs 1 \
  --use-onnx True --gamepad True --viewer native --no-obs-noise True \
  --terrain-type stairs_up --terrain-level 0
```

`--terrain-type` accepts `flat`, `stairs_up`, `stairs_down` (or a unique substring such as `up`).
Play and training share the **same 10 difficulty rows**, so `--terrain-level i` means the same
rise/tread in both (0 = the AMP stair, 9 = steepest, 0.20 m riser / 0.20 m tread). Remember the play
env keeps the training walls and the training depth-noise pipeline on purpose.

## 4. Terrain layout

Every cell is 8 × 8 m with a 1 m flat border ring and a 2.5 m flat platform in the middle; the robot
spawns on the middle platform and `PoseVelocityCommand` puts the walking target 3.7 m outward on the
border, i.e. **the robot always crosses the whole flight**:

* `stairs_up` (inverted pyramid): middle platform is the lowest point, each ring rises 0.13-0.20 m
  with a 0.20 m tread → walking outward climbs (level 0: +1.17 m, level 9: +1.80 m).
* `stairs_down` (normal pyramid): middle platform is the highest point, rings fall outward →
  walking outward descends (level 0: -1.17 m, level 9: -1.80 m).
* `flat`: perfectly planar at every level (no Perlin noise), so the 30% flat reference clips are
  trained on genuinely flat ground.

Curriculum: row `i` of 10 sets `difficulty = i/9`, and `step_height = 0.13 + difficulty*(0.20-0.13)`
at a fixed 0.20 m tread. Level 0 reproduces the stair measured in the AMP clips (rise 0.13 m,
tread 0.18-0.19 m); higher levels are stairs that appear nowhere in the AMP data. Training starts
on levels 0-2 (`max_init_terrain_level = 2`) and the task's return-based column sampler keeps
re-balancing flat/up/down afterwards. `terrain_levels` is still promoted by velocity tracking.

Knobs (environment variables, recorded in `params/env.yaml`):

| variable | default | meaning |
|---|---|---|
| `INSTINCT_STAIR_TREAD` | `0.20` | tread depth (m) |
| `INSTINCT_STAIR_RISE_MIN` | `0.13` | riser at level 0 (= the AMP stair) |
| `INSTINCT_STAIR_RISE_MAX` | `0.20` | riser at the top level (beyond the AMP data) |
| `INSTINCT_STAIR_NOISE` | `0.0` | Perlin roughness on step surfaces (0 = exactly planar) |
| `INSTINCT_STAIR_PLATFORM_WIDTH` | `2.5` | flat platform in the middle of each cell |

## 5. AMP reference mixture

`assets/motion_reference/stairs_amp_selection.yaml` (built by
`scripts/stairs/build_amp_selection.py`):

| group | files | budget | weight / file | used on |
|---|---|---|---|---|
| `flat` | 1 (`parkour_motion_without_run_retargetted.npz`) | 0.30 | 0.300000 | `flat` |
| `up` | 24 `stairs_climbing_*_up_*` | 0.35 | 0.014583 | `stairs_up` |
| `down` | 44 `stairs_climbing_*down*` | 0.35 | 0.007955 | `stairs_down` |

The yaml keeps the schema `AmassMotion` already reads (`selected_files` + `motion_weights`, where
`motion_weights` are per-file *sampling probabilities*) plus one additive key `motion_groups`.
`TerrainGroupedAmassMotion` (`mdp/motion_group.py`) masks those weights with the env's group, and
the `resample_motion_reference` reset event (`mdp/events.py`) refreshes the group from the terrain
column before `reset_base` — without it the pairing would lag one episode, because the stock motion
reset (`scene.reset`) runs *before* the reset events. The column itself is fixed per env (the parkour
return-based column sampler is removed), so the event is what keeps the group, the per-terrain
command ranges and the reference motion in sync after the startup quota.

## 6. Verify without training

```bash
MUJOCO_GL=egl .venv/bin/python scripts/stairs/check_stairs_task.py                      # 96 checks, ~10 s
MUJOCO_GL=egl .venv/bin/python scripts/stairs/check_stairs_task.py --amp --terrain      # 123 checks, ~2 min
MUJOCO_GL=egl .venv/bin/python scripts/stairs/measure_amp_stairs.py --expect-rise 0.13 --expect-tread 0.20   # stair geometry evidence
```

It asserts the 30/35/35 budgets, the three-terrain structure, the env wiring and reset-event
ordering, that the **network is identical to the parkour task**, that grouped sampling never leaves
its group, that all 69 reference clips load and are sampled per group through the real
`AmassMotion` buffer (`--amp`), and the built map's direction/height/flatness (`--terrain`).

## 7. Look at the built terrain (no robot)

Two tools, both read-only w.r.t. training code:

```bash
# A) static images: top-down map (levels x 3 terrains), cross-sections, 3-D view
MUJOCO_GL=egl python scripts/stairs/view_terrain.py --levels 0,5,9          # -> ./terrain_view/*.png
MUJOCO_GL=egl python scripts/stairs/view_terrain.py --mode text --levels 0,9 --col stairs_up   # ASCII, over SSH
MUJOCO_GL=egl python scripts/stairs/view_terrain.py --mode obj  --levels 0  # -> ./terrain_view/*.obj

# B) "play" the terrain itself, no robot: interactive viewer + measured geometry table
python scripts/stairs/play_terrain.py                                      # MuJoCo window (needs DISPLAY)
python scripts/stairs/play_terrain.py --viewer viser --port 8090           # browser, works over SSH
python scripts/stairs/play_terrain.py --viewer none                        # terminal table only
python scripts/stairs/play_terrain.py --levels 0,9 --col stairs_up --no-markers --walls
```

`play_terrain.py` compiles the **same spec the training env builds**
(`FiledTerrainGenerator.compile`), then drops the cells you did not select, optionally adds
spawn/target markers and, without `--walls`, removes the 5 m border walls that hide the view. It also
prints the measured geometry per cell by **raycasting the compiled model**:

```
level       column  spawn z    riser    tread  steps    total
    0         flat    +0.00   planar        -      0   +0.00m
    0    stairs_up    -1.17  +13.0cm   20.0cm      9   +1.17m
    0  stairs_down    +1.17  -13.0cm   20.0cm      9   -1.17m
    9    stairs_up    -1.80  +20.0cm   20.6cm      9   +1.80m
```

> **Why raycast instead of the generator's meshes?** `FiledTerrainGenerator._terrain_meshes` (used for
> the virtual-obstacle edges) is a *resampled helper mesh*; the physics surface is the 30 **hfield**
> geoms. Measuring the helper mesh reports ~12.8 cm treads and 6.5 cm risers, i.e. a twice-too-steep
> staircase that does not exist. Raycasting the compiled model gives 13.0 cm / 20.0 cm at level 0,
> matching `STAIRS_TERRAINS_CFG` and the AMP clips.

## 8. Regenerate the AMP table

```bash
.venv/bin/python scripts/stairs/build_amp_selection.py                       # 0.30 / 0.35 / 0.35
.venv/bin/python scripts/stairs/build_amp_selection.py --flat 0.25 --up 0.40 --down 0.35
.venv/bin/python scripts/stairs/build_amp_selection.py --check               # verify the checked-in yaml
```

See `docs/STAIRS_TASK.md` for the full design rationale and the measurements behind every number.

## 9. Known limitations (see `docs/STAIRS_TASK.md` §10 for the full audit follow-up)

* **The AMP discriminator is shared and terrain-unconditional.** References are paired with the
  terrain (data assignment), but the discriminator still fits one mixture over flat/up/down, so a
  flat gait is not *structurally* excluded from being scored as acceptable style on stairs. Fixing
  this needs a conditional discriminator (network change), which the task's hard constraint forbids.
* **The 10-frame AMP history can straddle a clip change.** Stair clips are 3-6 s and an episode is
  20 s, so `dataset_exhausted` silently resamples the reference several times per episode without
  rebuilding the history window. The fix (sample contiguous windows from the motion library) is an
  AMP-pipeline change and is not implemented.
* **Rewards are inherited unchanged apart from the `dont_wait` gate** (`v_cmd_min` 0.3 -> 0.15).
  `swing_clearance` still has a vanishing gradient at a low foot next to a 13 cm riser (~5e-6/m), so
  "step up" learning relies on the other terms early on.
* **Foothold guidance is off by default** (`foothold_enabled=False`, as in parkour). Pass
  `--agent.foothold-enabled True --agent.heightmap-resolution 0.025` if you want it.
* **No held-out stair layout.** The hard levels only raise the riser (0.13 -> 0.20 m) at a fixed
  0.20 m tread; tread/step-count variation and a separate evaluation layout are not implemented.
