"""Play the **training terrain without a robot** — inspect the map the stairs task trains on.

Builds exactly the terrain the task trains on: ``FiledTerrainGenerator.compile(spec)`` on
``STAIRS_TERRAINS_CFG``, which produces the 30 heightfield geoms (10 difficulty rows x 3 columns) plus
the border walls. A robot, a policy and physics are **not** involved — you only look at the map.

Terrain columns (colour-coded in the viewers):

=============  ==============================================================
column         geometry
=============  ==============================================================
``flat``       perfectly planar (spawn z = 0)
``stairs_up``  inverted pyramid: the spawn platform is the LOWEST point, rings rise outward
``stairs_down``  pyramid: the spawn platform is the HIGHEST point, rings fall outward
=============  ==============================================================

Viewers
-------
``mujoco`` (default)
    Native MuJoCo window: drag to orbit, scroll to zoom, ``WASD``/``QE`` to fly, ``F1`` help,
    ``Esc`` quit. Needs a desktop session (``DISPLAY``).
``viser``
    Browser viewer (also works over SSH): open the printed ``http://<host>:<port>`` URL.
``none``
    Headless: print the map summary measured **on the compiled model** and exit.

The printed numbers are measured by raycasting the compiled MuJoCo model (``mujoco.mj_ray``), i.e. the
surface the robot actually stands on: 13.0 cm riser / 20.0 cm tread at level 0 and 20.0 / 20.0 at
level 9, matching both ``STAIRS_TERRAINS_CFG`` and the geometry measured from the AMP clips.

Examples
--------
::

    # whole map, MuJoCo window (drag to orbit)
    python scripts/stairs/play_terrain.py

    # only the AMP level (0) and the steepest level (9), up-stairs column, no markers
    python scripts/stairs/play_terrain.py --levels 0,9 --col stairs_up --no-markers

    # browser viewer over SSH
    python scripts/stairs/play_terrain.py --viewer viser --port 8090 --levels 0,5,9

    # terminal summary only (no GUI)
    python scripts/stairs/play_terrain.py --viewer none

Notes
-----
* ``--levels``/``--col`` delete the other cells' geoms from the spec; the geometry itself is
  untouched (the generator always builds the full grid).
* Border walls are **dropped by default** because they are 5 m tall and hide the terrain from an
  orbit camera; pass ``--walls`` to keep them (that is what training looks like to the depth camera).
* Nothing here touches training code: the terrain cfg is only read.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(HERE))
if os.path.join(REPO_ROOT, "src") not in sys.path:
    sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from view_terrain import build_map  # noqa: E402

COLORS = {  # RGB 0-255, used by both viewers
    "flat": (158, 160, 165),
    "stairs_up": (220, 90, 85),
    "stairs_down": (70, 135, 240),
}
SPAWN_COLOR = (250, 250, 250)
TARGET_COLOR = (255, 205, 40)
MARKER_GROUP = 3
"""Geom group of the spawn/target markers: kept out of the raycasts used for measurement."""
TERRAIN_GEOMGROUP = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)
"""Ray-cast mask: only group 0 (the terrain), so markers/walls never bias the profile."""


# ---------------------------------------------------------------------------------------------------
# map / spec
# ---------------------------------------------------------------------------------------------------
def build_training_spec(rows: int | None = None, walls: bool = False):
    """Compile a spec with the training terrain (heightfields) and optional border walls."""
    import mujoco

    from instinct_mj.terrains.terrain_generator import FiledTerrainGenerator

    gen, cfg, names = build_map(rows)
    spec = mujoco.MjSpec()
    gen.compile(spec)  # <- the authoritative terrain: one hfield geom per cell (+ wall boxes)
    if not walls:
        for geom in list(spec.geoms):
            if int(geom.type) == int(mujoco.mjtGeom.mjGEOM_BOX):
                spec.delete(geom)
    return gen, cfg, names, spec


def cell_of_geom(geom, origins: np.ndarray):
    """(row, col) of an hfield geom, matched by its x/y position against the spawn origins."""
    xy = np.asarray(geom.pos, dtype=float)[:2]
    flat = origins[:, :, :2].reshape(-1, 2)
    idx = int(np.argmin(np.linalg.norm(flat - xy, axis=1)))
    return np.unravel_index(idx, origins.shape[:2])


def filter_cells(spec, origins, levels, cols):
    """Delete every terrain geom whose (row, col) is not selected."""
    import mujoco

    wanted = {(int(r), int(c)) for r in levels for c in cols}
    removed = 0
    for geom in list(spec.geoms):
        if int(geom.type) != int(mujoco.mjtGeom.mjGEOM_HFIELD):
            continue
        if cell_of_geom(geom, origins) not in wanted:
            spec.delete(geom)
            removed += 1
    return removed


def add_markers(spec, gen, cells, markers: bool = True):
    """Add the spawn marker + walking-target spheres (no collision)."""
    import mujoco

    if not markers:
        return
    body = spec.worldbody.add_body(name="markers")
    for row, col in cells:
        origin = np.asarray(gen.terrain_origins[row, col], dtype=float)
        body.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=(float(origin[0]), float(origin[1]), float(origin[2]) + 0.30),
            size=(0.06, 0.30, 0.0),
            rgba=(*(v / 255.0 for v in SPAWN_COLOR), 0.95),
            contype=0,
            conaffinity=0,
            group=MARKER_GROUP,
        )
        patches = gen.flat_patches.get("target")
        if patches is None:
            continue
        tgt = np.asarray(patches[row, col], dtype=float)
        tgt = tgt[np.isfinite(tgt).all(axis=1)]
        for t in tgt[:: max(1, len(tgt) // 6)]:
            body.add_geom(
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                pos=(float(t[0]), float(t[1]), float(t[2]) + 0.06),
                size=(0.05, 0.0, 0.0),
                rgba=(*(v / 255.0 for v in TARGET_COLOR), 1.0),
                contype=0,
                conaffinity=0,
                group=MARKER_GROUP,
            )


# ---------------------------------------------------------------------------------------------------
# measurement on the compiled model
# ---------------------------------------------------------------------------------------------------
def ray_height(model, data, x: float, y: float, z0: float = 8.0) -> float:
    """Terrain height at (x, y) on the compiled model (``nan`` when the ray misses)."""
    import mujoco

    gid = np.zeros(1, dtype=np.int32)
    dist = mujoco.mj_ray(model, data, np.array([x, y, z0]), np.array([0.0, 0.0, -1.0]), TERRAIN_GEOMGROUP, 1, -1, gid)
    if gid[0] < 0 or not np.isfinite(dist):
        return float("nan")
    return z0 - dist


def measure_cell(model, data, origin, step: float = 0.05, edge_thr: float = 0.05, merge_dx: float = 0.06):
    """(riser, tread, n_steps, total_rise) from a raycast cross-section along +x at the spawn row.

    The terrain is a heightfield: ``mj_ray`` returns the bilinearly interpolated height, so sampling
    finer than one heightfield cell (0.05 m) turns every riser into a ramp and hides the steps. One
    sample per cell keeps each riser a single jump.
    """
    xs = np.arange(0.0, 3.95, step)
    zs = np.array([ray_height(model, data, origin[0] + x, origin[1]) for x in xs]) - origin[2]
    good = np.isfinite(zs)
    xs, zs = xs[good], zs[good]
    if xs.size < 10:
        return float("nan"), float("nan"), 0, float("nan")
    total = float(zs[-1] - zs[0])
    if abs(total) < 0.02:
        return float("nan"), float("nan"), 0, total
    dz = np.diff(zs)
    jumps = np.abs(dz) > edge_thr
    pos: list[float] = []
    jump: list[float] = []
    i = 0
    while i < jumps.size:
        if not jumps[i]:
            i += 1
            continue
        j = i
        while j + 1 < jumps.size and jumps[j + 1] and (xs[j + 1] - xs[i]) < merge_dx:
            j += 1
        pos.append(float(xs[i]))
        jump.append(float(zs[j + 1] - zs[i]))
        i = j + 1
    n_steps = len(pos)
    if n_steps == 0:
        return float("nan"), float("nan"), 0, total
    # The detected jump of a single riser depends on where the 0.05 m samples happen to fall across
    # the heightfield edge (it can be split over two samples), so the reliable riser is the total
    # height difference divided by the number of detected steps. The tread (spacing of the detected
    # edges) is alignment-insensitive and used as measured.
    riser = total / n_steps
    tread = float(np.mean(np.diff(pos))) if n_steps > 1 else total / max(abs(riser), 1e-9)
    return riser, tread, n_steps, total


# ---------------------------------------------------------------------------------------------------
# viewers
# ---------------------------------------------------------------------------------------------------
def run_mujoco(model, data, cells_np, args):
    """Open the native MuJoCo window.

    NOTE: MuJoCo's C++ viewer calls ``exit()`` when it cannot create a GL context (no display,
    broken GLX, remote session), which cannot be caught from Python -- so bail out with a friendly
    message first when there is no display at all.
    """
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        print("[mujoco] no DISPLAY/WAYLAND_DISPLAY: cannot open a native window.", file=sys.stderr)
        print("[mujoco] use --viewer viser (browser) or --viewer none instead.", file=sys.stderr)
        return 1
    import mujoco
    import mujoco.viewer

    if args.no_markers:
        print("[mujoco] markers disabled: terrain surfaces only")
    print("[mujoco] drag = orbit, scroll = zoom, WASD/QE = fly, F1 = help, Esc = quit")
    try:
        with mujoco.viewer.launch_passive(model, data) as viewer:
            viewer.cam.lookat[:] = (
                float(np.mean(cells_np[:, 0])),
                float(np.mean(cells_np[:, 1])),
                float(np.mean(cells_np[:, 2])) + 0.5,
            )
            span = max(float(np.ptp(cells_np[:, 0])), float(np.ptp(cells_np[:, 1])), 8.0)
            viewer.cam.distance = args.distance if args.distance > 0 else span * args.distance_scale
            viewer.cam.azimuth = args.azimuth
            viewer.cam.elevation = args.elevation
            while viewer.is_running():
                viewer.sync()
                time.sleep(1.0 / 60.0)
    except Exception as exc:  # no display / GL context
        print(f"[mujoco] viewer failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print("[mujoco] no desktop session? use --viewer viser or --viewer none", file=sys.stderr)
        return 1
    return 0


def cell_mesh_from_model(model, data, origin, resolution: float = 0.10, half: float = 3.9):
    """Triangle mesh of one cell, sampled by raycasting the compiled model.

    ``half`` is kept just inside the 4 m tile half-size: rays grazing the tile border can miss (or
    leave the hfield and return nothing), and a nearest-neighbour fill of such a hole shows up as a
    vertical spike in the rendered surface.
    """
    n = int(round(2 * half / resolution)) + 1
    xs = np.linspace(origin[0] - half, origin[0] + half, n)
    ys = np.linspace(origin[1] - half, origin[1] + half, n)
    zz = np.full((n, n), np.nan)
    for j, y in enumerate(ys):
        for i, x in enumerate(xs):
            zz[j, i] = ray_height(model, data, x, y)
    if np.isnan(zz).any():
        good = ~np.isnan(zz)
        if not good.any():
            return None
        # fill holes row-wise with the nearest valid height *in that row* (keeps the profile
        # continuous; a global nearest neighbour can jump to a different terrace -> visible spike)
        for j in range(n):
            row = zz[j]
            ok = ~np.isnan(row)
            if ok.all() or not ok.any():
                continue
            idx = np.nonzero(ok)[0]
            pos = np.interp(np.arange(n), idx, row[idx])
            row[~ok] = pos[~ok]
        if np.isnan(zz).any():
            zz[np.isnan(zz)] = float(np.nanmedian(zz))
    xx, yy = np.meshgrid(xs, ys)
    verts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    faces = []
    for j in range(n - 1):
        for i in range(n - 1):
            a = j * n + i
            faces.append([a, a + 1, a + n + 1])
            faces.append([a, a + n + 1, a + n])
    return verts.astype(np.float32), np.asarray(faces, dtype=np.uint32)


def run_viser(model, data, gen, cfg, names, cells, args):
    import viser

    server = viser.ViserServer(host=args.host, port=args.port)
    print(f"[viser] open http://{args.host}:{args.port}   (Ctrl-C to stop)")
    try:
        server.scene.add_grid(
            "/grid", width=args.grid_size, height=args.grid_size, plane="xy", cell_size=1.0, section_size=4.0
        )
        for row, col in cells:
            name = names[col]
            origin = np.asarray(gen.terrain_origins[row, col], dtype=float)
            mesh = cell_mesh_from_model(model, data, origin, args.mesh_resolution)
            if mesh is None:
                continue
            verts, faces = mesh
            server.scene.add_mesh_simple(
                f"/cell_{row:02d}_{col}",
                vertices=verts,
                faces=faces,
                color=COLORS.get(name, (200, 200, 200)),
                side="double",
            )
            if args.no_markers:
                continue
            server.scene.add_icosphere(
                f"/spawn_{row:02d}_{col}",
                radius=0.10,
                color=SPAWN_COLOR,
                position=(float(origin[0]), float(origin[1]), float(origin[2]) + 0.10),
            )
            server.scene.add_label(
                f"/label_{row:02d}_{col}",
                text=f"L{row} · {name}",
                position=(float(origin[0]), float(origin[1]), float(origin[2]) + 1.2),
            )
            patches = gen.flat_patches.get("target")
            if patches is None:
                continue
            tgt = np.asarray(patches[row, col], dtype=float)
            tgt = tgt[np.isfinite(tgt).all(axis=1)]
            for k, t in enumerate(tgt[:: max(1, len(tgt) // 6)]):
                server.scene.add_icosphere(
                    f"/target_{row:02d}_{col}_{k}",
                    radius=0.06,
                    color=TARGET_COLOR,
                    position=(float(t[0]), float(t[1]), float(t[2]) + 0.06),
                )
        print(f"[viser] {len(cells)} cells loaded")
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\n[viser] stopped")
        return 0
    finally:
        server.stop()
    return 0


# ---------------------------------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--viewer", default="mujoco", choices=["mujoco", "viser", "none"])
    ap.add_argument("--levels", default="0,5,9", help="difficulty rows to show ('all' = every row)")
    ap.add_argument("--col", default="all", help="all | flat | stairs_up | stairs_down (comma separated)")
    ap.add_argument("--rows", type=int, default=None, help="number of difficulty rows to build (default: cfg, 10)")
    ap.add_argument("--walls", action="store_true", help="keep the 5 m border walls (they hide the view)")
    ap.add_argument("--no-markers", action="store_true", help="do not draw spawn / target markers")
    ap.add_argument("--host", default="127.0.0.1", help="viser bind address (0.0.0.0 to reach it remotely)")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--azimuth", type=float, default=135.0)
    ap.add_argument("--elevation", type=float, default=-32.0)
    ap.add_argument("--distance", type=float, default=0.0, help="camera distance (0 = auto)")
    ap.add_argument("--distance-scale", type=float, default=0.9)
    ap.add_argument("--grid-size", type=float, default=60.0)
    ap.add_argument("--mesh-resolution", type=float, default=0.10, help="viser mesh sampling (m)")
    args = ap.parse_args(argv)

    import mujoco

    gen, cfg, names, spec = build_training_spec(args.rows, walls=args.walls)
    origins = np.asarray(gen.terrain_origins)
    levels = (
        list(range(cfg.num_rows))
        if args.levels.strip().lower() == "all"
        else [int(s) for s in args.levels.split(",") if s.strip()]
    )
    for row in levels:
        if not 0 <= row < cfg.num_rows:
            raise SystemExit(f"--levels {row} out of range: the map has rows 0..{cfg.num_rows - 1}")
    cols = (
        list(range(len(names)))
        if args.col.strip().lower() == "all"
        else [names.index(s.strip()) for s in args.col.split(",") if s.strip() in names]
    )
    if not cols:
        raise SystemExit(f"no valid --col given; choose from {names}")

    removed = filter_cells(spec, origins, levels, cols)
    cells = [(row, col) for row in levels for col in cols]
    add_markers(spec, gen, cells, markers=not args.no_markers)
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    print(
        f"training terrain: {cfg.num_rows} rows x {len(names)} columns {names} | showing {len(cells)} cells "
        f"(rows {levels}, columns {[names[c] for c in cols]}, {removed} cells removed)"
        + ("" if args.walls else " | border walls dropped (--walls to keep)")
    )
    print(f"{'level':>5} {'column':>12} {'spawn z':>8} {'riser':>8} {'tread':>8} {'steps':>6} {'total':>8}")
    for row, col in cells:
        origin = origins[row, col]
        riser, tread, n_steps, total = measure_cell(model, data, origin)
        riser_s = "planar" if n_steps == 0 else f"{riser * 100:+.1f}cm"
        tread_s = "-" if n_steps == 0 else f"{tread * 100:.1f}cm"
        print(f"{row:>5} {names[col]:>12} {origin[2]:>+8.2f} {riser_s:>8} {tread_s:>8} {n_steps:>6} {total:>+7.2f}m")
    print(
        "legend: flat = grey, stairs_up = red (climbs outward), stairs_down = blue (descends outward); "
        "white = spawn platform, yellow = walking target"
    )

    if args.viewer == "none":
        return 0
    cells_np = np.array([origins[r, c] for r, c in cells], dtype=float)
    if args.viewer == "mujoco":
        return run_mujoco(model, data, cells_np, args)
    return run_viser(model, data, gen, cfg, names, cells, args)


if __name__ == "__main__":
    raise SystemExit(main())
