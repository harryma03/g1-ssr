"""Launch the viser web viewer for the SuperMimic-trained parkour policy.

Usage: python webplay_parkour_supermimic.py [checkpoint]
(default: the newest non-empty ``model_*.pt`` of the newest run under logs/instinct_rl/g1_parkour_supermimic/ that has
one; 0-byte checkpoints of interrupted / crashed saves are skipped). Runs the task's Play config
(``Instinct-Parkour-Target-Amp-SuperMimic-G1-Play-v0``) through ``run_play``, without tyro parsing the env cfg.
"""
import glob
import os
import re
import sys

os.environ.setdefault("MUJOCO_GL", "egl")

import instinct_mj.tasks  # noqa: F401  (register tasks)
from instinct_mj.scripts.instinct_rl.play import PlayConfig, run_play

TASK = "Instinct-Parkour-Target-Amp-SuperMimic-G1-Play-v0"
RUNS_GLOB = "logs/instinct_rl/g1_parkour_supermimic/*supermimic*"


def _newest_checkpoint(run: str) -> str | None:
    """Newest ``model_<it>.pt`` of ``run`` that is not an empty leftover of an interrupted save."""
    ckpts = [p for p in glob.glob(f"{run}/model_*.pt") if os.path.getsize(p) > 0]
    if not ckpts:
        return None
    return max(ckpts, key=lambda p: int(re.search(r"model_(\d+)", p).group(1)))


if len(sys.argv) > 1:
    CKPT = sys.argv[1]
else:
    runs = sorted(glob.glob(RUNS_GLOB))
    ckpts = [c for c in (_newest_checkpoint(r) for r in reversed(runs)) if c is not None]
    if not ckpts:
        raise FileNotFoundError(
            f"No non-empty model_*.pt under {RUNS_GLOB} (empty checkpoints are left by interrupted saves); "
            "pass a checkpoint path."
        )
    CKPT = ckpts[0]
print(f"[webplay] checkpoint: {CKPT}", flush=True)
run_play(TASK, PlayConfig(viewer="viser", checkpoint_file=CKPT))
