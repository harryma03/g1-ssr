"""Visualise the **training** terrain of the stairs task (``STAIRS_TERRAINS_CFG``).

The training map is a 10 (difficulty rows) x 3 (terrain columns) grid of 8 x 8 m cells:
column 0 = ``flat``, column 1 = ``stairs_up`` (inverted pyramid, climbs outward),
column 2 = ``stairs_down`` (pyramid, descends outward). This tool builds exactly the map the
training task builds (``FiledTerrainGenerator`` + ``mujoco.MjSpec``) and renders / exports it, so you
can check the geometry without starting a run.

Modes
-----
``image`` (default)
    Writes to ``--out``:
      * ``overview.png``  -- top-down height map of every selected level x 3 columns, annotated with
                             the spawn height (origin z) and the height range of the cell;
      * ``profiles.png``  -- cross-section along +x from the spawn platform for every selected level,
                             with the measured riser/tread printed in the legend;
      * ``scene3d.png``   -- 3-D surface of the three columns at the hardest selected level.
``profile``
    Numeric cross-section table (plateau heights + tread spacing) for the selected cells.
``text``
    ASCII height profile -- handy over SSH, no matplotlib needed.
``obj``
    Export the selected cells to ``.obj`` (open with MeshLab/Blender/`trimesh`).
``mujoco``
    Open the compiled map in the interactive MuJoCo viewer (needs a display / EGL).

Examples
--------
::

    # level 0 (the AMP stair), level 5, level 9 (steepest) -> PNGs in ./terrain_view
    python scripts/stairs/view_terrain.py

    # only two levels, own output dir
    python scripts/stairs/view_terrain.py --levels 0,9 --out /tmp/terrain

    # terminal check of the up-stairs column at the easiest and hardest level
    python scripts/stairs/view_terrain.py --mode text --levels 0,9 --col stairs_up

    # export one cell per column as OBJ (open in any mesh viewer)
    python scripts/stairs/view_terrain.py --mode obj --levels 0 --out /tmp/terrain

    # interactive MuJoCo window (run this in your own terminal, not headless)
    python scripts/stairs/view_terrain.py --mode mujoco --levels 0

Notes
-----
* The ``flat`` column is exactly planar at every level (``noise_scale=[0,0]``); the stair columns are
  planar staircases unless ``INSTINCT_STAIR_NOISE`` is set.
* Heights in the plots are **relative to the cell's spawn origin** (``terrain_origins[row, col]``),
  which is what the robot experiences: 0 = the platform it spawns on, positive = uphill.
* The generator fills ``_terrain_meshes`` **column-major** (``index = col * num_rows + row``).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Make ``instinct_mj`` importable straight from this checkout (no install / PYTHONPATH needed).
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
# matplotlib would otherwise try to write ~/.config/matplotlib, which may be read-only.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

GRID_RES = 0.05  # horizontal scale of the heightfield, i.e. the vertex grid spacing
IMAGE_RES = 0.10  # sampling of the rendered images (raycast from the compiled model)
MODEL_HALF = 3.9  # raycast half-extent inside a 4 m tile half (borders can miss)


# ---------------------------------------------------------------------------------------------------
# terrain construction
# ---------------------------------------------------------------------------------------------------
def build_map(rows: int | None = None):
    """Build the training terrain exactly as the task does and return (generator, cfg, names)."""
    import mujoco

    from instinct_mj.tasks.stairs.config.stairs_env_cfg import STAIRS_TERRAINS_CFG
    from instinct_mj.terrains.terrain_generator import FiledTerrainGenerator

    cfg = STAIRS_TERRAINS_CFG
    if rows is not None:
        import copy

        cfg = copy.deepcopy(STAIRS_TERRAINS_CFG)
        cfg.num_rows = int(rows)
    names = list(cfg.sub_terrains)
    gen = FiledTerrainGenerator(cfg, device="cpu")
    gen.compile(mujoco.MjSpec())
    return gen, cfg, names


def cell_mesh(gen, cfg, row: int, col: int):
    """Surface mesh of one cell (the generator stores cells column-major)."""
    return gen._terrain_meshes[col * cfg.num_rows + row]


def height_image(mesh, origin: np.ndarray, half_size: float = 4.0, res: float = GRID_RES):
    """Rasterise a cell's surface mesh to a regular height image by interpolation.

    The filed generator resamples every sub-terrain through a heightfield, so the mesh vertices are
    NOT on an exact ``half_size``-aligned grid (measured spacing 0.0503 m instead of 0.05 m). Binning
    them onto a regular grid therefore leaves empty rows/columns (visible as NaN stripes), so the
    image is produced with linear interpolation plus a nearest-neighbour fill at the borders.

    Returns ``(array, extent)`` where ``array[i, j]`` is the height (m) relative to ``origin`` at
    ``x = origin_x - half + j*res``, ``y = origin_y - half + i*res`` (matplotlib ``imshow`` order).
    """
    from scipy.interpolate import griddata

    verts = np.asarray(mesh.vertices, dtype=np.float64)
    lx = verts[:, 0] - origin[0]
    ly = verts[:, 1] - origin[1]
    lz = verts[:, 2] - origin[2]
    keep = (np.abs(lx) <= half_size + 1e-6) & (np.abs(ly) <= half_size + 1e-6)
    lx, ly, lz = lx[keep], ly[keep], lz[keep]

    n = int(round(2 * half_size / res)) + 1
    axis = np.linspace(-half_size, half_size, n)
    gyy, gxx = np.meshgrid(axis, axis, indexing="ij")  # img[i, j] <- (x = axis[j], y = axis[i])
    points = np.stack([lx, ly], axis=1)
    img = griddata(points, lz, (gxx, gyy), method="linear")
    missing = ~np.isfinite(img)
    if missing.any():
        img[missing] = griddata(points, lz, (gxx[missing], gyy[missing]), method="nearest")

    extent = (origin[0] - half_size, origin[0] + half_size, origin[1] - half_size, origin[1] + half_size)
    return img, extent


def cross_section(img, res: float = GRID_RES):
    """Profile from the cell centre outward along +x (left half of the image is the centre half)."""
    n = img.shape[1]
    mid_col = n // 2
    mid_row = n // 2
    row = img[mid_row, mid_col:]
    x = np.arange(row.size) * res
    return x, row


def measure_table(rows: int | None = None):
    """Authoritative geometry per cell, measured on the **compiled** training spec (raycasts).

    Reuses ``play_terrain`` lazily (that module imports this one at import time, so a module-level
    import here would be circular). The generator's own ``_terrain_meshes`` are a resampled helper
    mesh and report a twice-too-steep staircase, so every printed number must come from here.
    """
    from play_terrain import build_training_spec, measure_cell

    gen, cfg, names, spec = build_training_spec(rows, walls=False)
    import mujoco

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    table = {}
    for row in range(cfg.num_rows):
        for col in range(len(names)):
            table[(row, col)] = measure_cell(model, data, np.asarray(gen.terrain_origins[row, col], dtype=float))
    return table, cfg, names, model, data


def model_grid(model, data, origin, res: float = 0.10):
    """Height grid (m, relative to the spawn) of one cell, sampled from the **compiled** model.

    The images/ASCII plots must not use ``_terrain_meshes`` either: that helper mesh has ramped
    risers, which is why the stairs looked like a smooth funnel before.
    """
    from play_terrain import cell_mesh_from_model

    out = cell_mesh_from_model(model, data, origin, res)
    if out is None:
        return None
    verts, _faces = out
    n = int(round(np.sqrt(verts.shape[0])))
    grid = verts[:, 2].reshape(n, n) - float(origin[2])
    spacing = 2.0 * MODEL_HALF / (n - 1)  # cell_mesh_from_model samples [-half, +half]
    return grid, spacing


def mode_image(gen, cfg, names, levels, cols, out_dir, dpi, show):
    import matplotlib

    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    table, _, _, model, data = measure_table(cfg.num_rows)

    # ---- overview: levels x columns, top-down height map ----
    fig, axes = plt.subplots(
        len(levels), len(cols), figsize=(4.2 * len(cols), 3.9 * len(levels)), squeeze=False, constrained_layout=True
    )
    for r, row in enumerate(levels):
        for c, col in enumerate(cols):
            ax = axes[r][c]
            origin = gen.terrain_origins[row, col]
            got = model_grid(model, data, origin, IMAGE_RES)
            if got is None:
                continue
            img, spacing = got
            img = np.where(np.abs(img) < 1e-6, 0.0, img)  # kill float noise on planar cells
            extent = (origin[0] - MODEL_HALF, origin[0] + MODEL_HALF, origin[1] - MODEL_HALF, origin[1] + MODEL_HALF)
            im = ax.imshow(img, origin="lower", extent=extent, cmap="viridis")
            ax.set_title(
                f"row {row} (level {row})  ·  {names[col]}\n"
                f"spawn z = {origin[2]:+.2f} m   ·   cell z [{np.nanmin(img):+.2f}, {np.nanmax(img):+.2f}] m",
                fontsize=9,
            )
            ax.set_xlabel("x [m]  (target is +3.7 m)")
            ax.set_ylabel("y [m]")
            # mark the spawn platform and the walking target
            ax.plot(origin[0], origin[1], "w+", ms=10, mew=1.6)
            patches = gen.flat_patches.get("target")
            if patches is not None:
                tgt = np.asarray(patches[row, col])
                ax.plot(tgt[:, 0], tgt[:, 1], ".", color="red", ms=2, alpha=0.6)
            fig.colorbar(im, ax=ax, shrink=0.85, label="z − spawn_z [m]")
    fig.suptitle("stairs training terrain — top-down height (white + = spawn, red dots = walking targets)")
    path = os.path.join(out_dir, "overview.png")
    fig.savefig(path, dpi=dpi)
    print(f"[image] {path}")

    # ---- profiles: one subplot per column, one curve per level ----
    fig, axes = plt.subplots(1, len(cols), figsize=(5.2 * len(cols), 4.0), squeeze=False, constrained_layout=True)
    for c, col in enumerate(cols):
        ax = axes[0][c]
        for row in levels:
            origin = gen.terrain_origins[row, col]
            got = model_grid(model, data, origin, 0.05)
            if got is None:
                continue
            img, spacing = got
            x = np.arange(img.shape[1] // 2 + 1) * spacing
            z = img[img.shape[0] // 2, img.shape[1] // 2 :]
            riser, tread, n_steps, total = table[(row, col)]
            if n_steps == 0:
                label = f"level {row}: planar"
            else:
                label = (
                    f"level {row}: rise {riser * 100:+.1f} cm, tread {tread * 100:.1f} cm "
                    f"({n_steps} steps, total {total:+.2f} m)"
                )
            ax.plot(x, z, lw=1.6, label=label)
        ax.set_title(f"{names[col]} — cross-section through the spawn platform")
        ax.set_xlabel("distance from spawn along +x [m]   (right = walking direction)")
        ax.set_ylabel("z − spawn_z [m]")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    path = os.path.join(out_dir, "profiles.png")
    fig.savefig(path, dpi=dpi)
    print(f"[image] {path}")

    # ---- 3-D surface of the hardest selected level ----
    hard = max(levels)
    fig = plt.figure(figsize=(6.0 * len(cols), 5.2), constrained_layout=True)
    for c, col in enumerate(cols):
        ax = fig.add_subplot(1, len(cols), c + 1, projection="3d")
        origin = gen.terrain_origins[hard, col]
        got = model_grid(model, data, origin, IMAGE_RES)
        if got is None:
            continue
        img, spacing = got
        n = img.shape[0]
        # decimate only mildly: a 0.20 m tread needs >= 3 samples to stay visible as a step
        step = max(1, round(0.10 / spacing))
        xs = (np.arange(n)[::step] * spacing * step) - MODEL_HALF
        zz = img[::step, ::step]
        xx, yy = np.meshgrid(xs, xs)
        ax.plot_surface(
            xx, yy, zz, cmap="viridis", linewidth=0, antialiased=True, rcount=zz.shape[0], ccount=zz.shape[1]
        )
        ax.set_title(f"{names[col]}  ·  level {hard}")
        ax.set_xlabel("x [m]")
        ax.set_ylabel("y [m]")
        ax.set_zlabel("z − spawn_z [m]")
        if float(np.nanmax(np.abs(zz))) < 1e-3:  # perfectly planar cell: float noise is meaningless
            ax.set_zlim(-0.05, 0.05)
            ax.set_title(f"{names[col]}  ·  level {hard}  (planar)")
        ax.view_init(elev=28, azim=-60)
    path = os.path.join(out_dir, "scene3d.png")
    fig.savefig(path, dpi=dpi)
    print(f"[image] {path}")

    if show:
        plt.show()


def mode_profile(gen, cfg, names, levels, cols):
    """Per-cell geometry table measured on the compiled model (same numbers as play_terrain)."""
    table, _, _, model, data = measure_table(cfg.num_rows)
    print(f"{'level':>5} {'column':>12} {'spawn z':>8} {'riser':>8} {'tread':>8} {'steps':>6} {'total':>8}")
    for row in levels:
        for col in cols:
            origin = gen.terrain_origins[row, col]
            riser, tread, n_steps, total = table[(row, col)]
            riser_s = "planar" if n_steps == 0 else f"{riser * 100:+.1f}cm"
            tread_s = "-" if n_steps == 0 else f"{tread * 100:.1f}cm"
            print(
                f"{row:>5} {names[col]:>12} {origin[2]:>+8.2f} "
                f"{riser_s:>8} {tread_s:>8} {n_steps:>6} {total:>+7.2f}m"
            )


def mode_text(gen, cfg, names, levels, cols, width: int = 66):
    table, _, _, model, data = measure_table(cfg.num_rows)
    for row in levels:
        for col in cols:
            origin = gen.terrain_origins[row, col]
            got = model_grid(model, data, origin, 0.05)
            if got is None:
                continue
            img, spacing = got
            x = np.arange(img.shape[1] // 2 + 1) * spacing
            z = img[img.shape[0] // 2, img.shape[1] // 2 :]
            riser, tread, n_steps, total = table[(row, col)]
            print(f"\n=== row {row} (level {row})  {names[col]}  spawn z={origin[2]:+.2f} m ===")
            if n_steps == 0:
                print("    planar (no steps)")
            else:
                print(
                    f"    rise {riser * 100:+.1f} cm, tread {tread * 100:.1f} cm, {n_steps} steps"
                    "   (x: spawn -> +4 m)"
                )
            zmin, zmax = np.nanmin(z), np.nanmax(z)
            span = max(zmax - zmin, 1e-6)
            heights = 10
            # sample the profile into `width` columns and print one ASCII row per height bucket
            idx = np.linspace(0, z.size - 1, width).round().astype(int)
            zs = z[idx]
            grid = np.full((heights, width), " ")
            for k, zz in enumerate(zs):
                if not np.isfinite(zz):
                    continue
                lvl = int(round((zz - zmin) / span * (heights - 1)))
                grid[heights - 1 - lvl, k] = "#"
            for r in range(heights):
                label = f"{zmin + span * (heights - 1 - r) / (heights - 1):+6.2f} |"
                print(label + "".join(grid[r]))
            print("        +" + "-" * width)
            print("         0 m" + " " * max(1, width - 12) + "+4 m")


def mode_obj(gen, cfg, names, levels, cols, out_dir, resolution: float = 0.05):
    """Export the selected cells as OBJ, sampled from the **compiled** spec.

    Exporting ``_terrain_meshes`` would write the generator's helper mesh (a twice-too-steep
    staircase); this samples the physics surface (the hfield geoms) by raycasting the compiled model.
    """
    import trimesh

    from play_terrain import build_training_spec, cell_mesh_from_model

    _gen, _cfg, _names, spec = build_training_spec(cfg.num_rows, walls=False)
    import mujoco

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    os.makedirs(out_dir, exist_ok=True)
    for row in levels:
        for col in cols:
            origin = np.asarray(gen.terrain_origins[row, col], dtype=float)
            mesh = cell_mesh_from_model(model, data, origin, resolution)
            if mesh is None:
                print(f"[obj] level {row} {names[col]}: no surface sampled, skipped")
                continue
            verts, faces = mesh
            path = os.path.join(out_dir, f"level{row:02d}_{names[col]}.obj")
            trimesh.Trimesh(vertices=verts, faces=faces, process=False).export(path)
            print(f"[obj] {path}")


def mode_mujoco(gen, cfg, names, levels, cols):
    """Interactive viewer: delegate to ``play_terrain.py`` so there is one implementation."""
    import play_terrain

    argv = [
        "--viewer",
        "mujoco",
        "--levels",
        ",".join(str(row) for row in levels),
        "--col",
        ",".join(names[c] for c in cols),
    ]
    return play_terrain.main(argv)


# ---------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--mode", default="image", choices=["image", "profile", "text", "obj", "mujoco"])
    ap.add_argument("--levels", default="0,5,9", help="difficulty rows to show, e.g. 0,5,9 (default) or 0,9")
    ap.add_argument("--col", default="all", help="all | flat | stairs_up | stairs_down (comma separated)")
    ap.add_argument("--rows", type=int, default=None, help="override the number of difficulty rows (default: cfg)")
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "terrain_view"), help="output directory")
    ap.add_argument("--dpi", type=int, default=130)
    ap.add_argument("--show", action="store_true", help="open matplotlib windows instead of writing PNGs")
    args = ap.parse_args(argv)

    gen, cfg, names = build_map(args.rows)
    levels = [int(s) for s in args.levels.split(",") if s.strip() != ""]
    for lv in levels:
        if not 0 <= lv < cfg.num_rows:
            raise SystemExit(f"--levels {lv} out of range: this map has rows 0..{cfg.num_rows - 1}")

    if args.col.strip().lower() == "all":
        cols = list(range(len(names)))
    else:
        wanted = [s.strip() for s in args.col.split(",")]
        missing = [w for w in wanted if w not in names]
        if missing:
            raise SystemExit(f"unknown --col {missing}; choose from {names}")
        cols = [names.index(w) for w in wanted]

    shown = [names[c] for c in cols]
    print(f"map: {cfg.num_rows} rows x {len(names)} columns {names}; showing levels {levels}, columns {shown}")

    if args.mode == "image":
        mode_image(gen, cfg, names, levels, cols, args.out, args.dpi, args.show)
        return 0
    if args.mode == "profile":
        mode_profile(gen, cfg, names, levels, cols)
        return 0
    if args.mode == "text":
        mode_text(gen, cfg, names, levels, cols)
        return 0
    if args.mode == "obj":
        mode_obj(gen, cfg, names, levels, cols, args.out)
        return 0
    if args.mode == "mujoco":
        return mode_mujoco(gen, cfg, names, levels, cols)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
