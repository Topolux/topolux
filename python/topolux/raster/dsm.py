"""Digital surface model from a point cloud."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from topolux import accel
from topolux.core import memory
from topolux.core.events import report_progress
from topolux.core.model import Reconstruction
from topolux.io.cloudsource import WORK_BYTES_PER_POINT, Buckets, PointSource
from topolux.raster import tiles
from topolux.raster.grid import GridSpec

log = logging.getLogger(__name__)
# working bytes per cell of one tile: grid, counts and the hole filling
DSM_BYTES_PER_CELL = 24


@dataclass
class DsmResult:
    grid: np.ndarray  # float32, stored-frame heights, NaN = nodata
    spec: GridSpec
    count: np.ndarray | None  # points per cell (None when built tile by tile)
    gsd: float | None
    filled: int
    asked_res: float | None = None  # the resolution asked for, when the grid needed a coarser one


def ground_sampling_distance(recon: Reconstruction, ground_z: float | None = None) -> float | None:
    """Median ground sampling distance (m per pixel) of the registered images.

    The ground height is the median of the sparse points unless given.
    Returns None when the frame has no metric scale.
    """
    if not recon.poses or not recon.frame.is_georeferenced:
        return None
    if ground_z is None:
        if len(recon.points) == 0:
            return None
        ground_z = float(np.median(recon.points[:, 2]))
    gsds = []
    for i, pose in recon.poses.items():
        cam = recon.cameras[recon.images[i].camera_id]
        f = 0.5 * (cam.brown[0] + cam.brown[1])
        h = pose.center[2] - ground_z
        if f > 0 and h > 0:
            gsds.append(h / f)
    return float(np.median(gsds)) if gsds else None


def nice_resolution(value: float) -> float:
    """Round up to 1, 2 or 5 times a power of ten."""
    if value <= 0 or not math.isfinite(value):
        raise ValueError("resolution must be positive")
    exp = math.floor(math.log10(value))
    for m in (1, 2, 2.5, 5, 10):
        r = m * 10**exp
        if r >= value * 0.999:
            return float(r)
    return float(10 ** (exp + 1))


def robust_bounds(xyz, q: float = 0.1, margin: float = 0.02, keep=None):
    """XY bounds that ignore the outermost ``q`` percent of points.

    ``xyz`` may be a :class:`~topolux.io.cloudsource.PointSource`; its bounds come from an even sample.
    ``keep(xyz) -> bool`` limits them to the points it keeps.
    """
    if isinstance(xyz, PointSource):
        xyz = xyz.sample()
    xyz = np.asarray(xyz, np.float64)
    if keep is not None:
        xyz = xyz[keep(xyz)]
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) == 0:
        raise ValueError("no points to grid")
    lo = np.percentile(xyz[:, :2], q, axis=0)
    hi = np.percentile(xyz[:, :2], 100 - q, axis=0)
    pad = (hi - lo) * margin
    return lo[0] - pad[0], lo[1] - pad[1], hi[0] + pad[0], hi[1] + pad[1]


def _finite(keep):
    def k(xyz):
        ok = np.isfinite(xyz).all(axis=1)
        return ok & keep(xyz) if keep is not None else ok
    return k


def build_dsm(points, resolution: float, reducer: str = "max", fill_iterations: int = 32,
              bounds=None, gsd: float | None = None, tile: int | None = None, out=None,
              keep=None, workdir=None) -> DsmResult:
    """Grid point heights, then fill small holes.

    ``points`` is an (N, 3) array or a :class:`~topolux.io.cloudsource.PointSource`;
    ``keep(xyz) -> bool`` drops points (e.g. outside the processing area).
    With ``tile`` the grid is built tile by tile (each tile with a halo as
    wide as the hole filling reaches, so the result equals the one-pass
    grid). A cloud larger than the memory budget is always built tile by
    tile, with tiles small enough that the points around one tile fit.
    ``out`` is an optional ``(nrows, ncols)`` array to write into,
    e.g. a memory map from :func:`topolux.raster.tiles.create_grid`; pass a
    callable ``out(spec)`` to create it once the grid size is known.
    """
    src = points if isinstance(points, PointSource) else PointSource.from_arrays(points)
    keep = _finite(keep)
    if bounds is None:
        bounds = robust_bounds(src, keep=keep)
    spec = GridSpec.fitting(*bounds, resolution, step=nice_resolution)
    asked = None
    if spec.res != resolution:
        asked = resolution
        log.warning("a surface model of %.0f x %.0f m at %.3f m would be too large; using %.3f m",
                    bounds[2] - bounds[0], bounds[3] - bounds[1], resolution, spec.res)
    if callable(out):
        out = out(spec)
    t = tiles.budget_tile(tile, DSM_BYTES_PER_CELL)
    halo = max(fill_iterations, 0)
    whole = src.fits()
    if not whole:
        t = min(t, _budget_tile(src, keep, spec, halo))
    if whole and t >= max(spec.nrows, spec.ncols):
        xyz = src.load()[0]
        xyz = xyz[keep(xyz)]
        if len(xyz) == 0:
            raise ValueError("no points to grid")
        grid, count = accel.rasterize(xyz, spec.x_left, spec.y_top, spec.res, spec.nrows, spec.ncols, reducer)
        del xyz
        before = int(np.isnan(grid).sum())
        if fill_iterations > 0 and before:
            grid = accel.fill_nodata(grid, fill_iterations)
        filled = before - int(np.isnan(grid).sum())
        if out is not None:
            out[:] = grid
            grid = out
    else:
        grid = out if out is not None else memory.array((spec.nrows, spec.ncols), np.float32, fill=np.nan)
        filled = _build_tiled(src, keep, spec, reducer, fill_iterations, t, grid, workdir)
        count = None
    log.info("DSM %d x %d at %.3f m, %d cells filled", spec.nrows, spec.ncols, spec.res, filled)
    return DsmResult(grid, spec, count, gsd, filled, asked)


def _budget_tile(src: PointSource, keep, spec: GridSpec, halo: int) -> int:
    """Largest tile whose 3 x 3 neighbourhood of points and grid window fit one piece of the budget."""
    sample = src.sample()
    share = float(keep(sample).mean()) if len(sample) else 1.0
    density = max(src.n * share / max(spec.nrows * spec.ncols, 1), 1e-9)  # points per cell
    piece = memory.piece()
    t = 64
    while t < max(spec.nrows, spec.ncols):
        nt = t * 2
        need = 9 * nt * nt * density * WORK_BYTES_PER_POINT + (nt + 2 * halo) ** 2 * 32
        if need > piece:
            break
        t = nt
    return t


def _build_tiled(src: PointSource, keep, spec: GridSpec, reducer: str, fill_iterations: int, t: int, out,
                 workdir=None) -> int:
    t = tiles.tile_size(t)
    across = -(-spec.ncols // t)
    down = -(-spec.nrows // t)

    def key(xyz):
        col = np.floor((xyz[:, 0] - spec.x_left) / spec.res).astype(np.int64)
        row = np.floor((spec.y_top - xyz[:, 1]) / spec.res).astype(np.int64)
        ok = (col >= 0) & (col < spec.ncols) & (row >= 0) & (row < spec.nrows) & keep(xyz)
        return np.where(ok, (row // t) * across + col // t, -1)

    halo = min(max(fill_iterations, 0), t)
    filled = 0
    n_tiles = across * down
    with Buckets(src, key, n_tiles, workdir=workdir) as buckets:
        if buckets.count == 0:
            raise ValueError("no points to grid")
        for k, w in enumerate(tiles.windows(spec.nrows, spec.ncols, t, halo)):
            report_progress(k / n_tiles, "")
            tr, tc = w.r0 // t, w.c0 // t
            near = [r * across + c for r in range(max(0, tr - 1), min(down, tr + 2))
                    for c in range(max(0, tc - 1), min(across, tc + 2))]
            xyz, _ = buckets.get(near)
            ws = w.spec(spec)
            if len(xyz):
                col = np.floor((xyz[:, 0] - spec.x_left) / spec.res)
                row = np.floor((spec.y_top - xyz[:, 1]) / spec.res)
                xyz = xyz[(row >= w.hr0) & (row < w.hr1) & (col >= w.hc0) & (col < w.hc1)]
            grid, _ = accel.rasterize(xyz, ws.x_left, ws.y_top, ws.res, ws.nrows, ws.ncols, reducer)
            del xyz
            core = grid[w.inner]
            before = int(np.isnan(core).sum())
            if fill_iterations > 0 and before:
                grid = accel.fill_nodata(grid, fill_iterations)
                core = grid[w.inner]
            filled += before - int(np.isnan(core).sum())
            out[w.core] = core
    return filled


def default_resolution(recon: Reconstruction, xyz) -> tuple[float, float | None]:
    """DSM resolution: twice the median GSD, or a grid of about 4 points per cell.

    ``xyz`` is an array or a :class:`~topolux.io.cloudsource.PointSource`.
    """
    gsd = ground_sampling_distance(recon)
    if gsd:
        return nice_resolution(2 * gsd), gsd
    x0, y0, x1, y1 = robust_bounds(xyz)
    area = max((x1 - x0) * (y1 - y0), 1e-9)
    return nice_resolution(math.sqrt(4 * area / max(len(xyz), 1))), None
