"""Digital surface model from a point cloud."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np

from topolux import accel
from topolux.core.events import report_progress
from topolux.core.model import Reconstruction
from topolux.raster import tiles
from topolux.raster.grid import GridSpec

log = logging.getLogger(__name__)


@dataclass
class DsmResult:
    grid: np.ndarray  # float32, stored-frame heights, NaN = nodata
    spec: GridSpec
    count: np.ndarray | None  # points per cell (None when built tile by tile)
    gsd: float | None
    filled: int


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


def robust_bounds(xyz: np.ndarray, q: float = 0.1, margin: float = 0.02):
    """XY bounds that ignore the outermost ``q`` percent of points."""
    lo = np.percentile(xyz[:, :2], q, axis=0)
    hi = np.percentile(xyz[:, :2], 100 - q, axis=0)
    pad = (hi - lo) * margin
    return lo[0] - pad[0], lo[1] - pad[1], hi[0] + pad[0], hi[1] + pad[1]


def build_dsm(xyz: np.ndarray, resolution: float, reducer: str = "max", fill_iterations: int = 32,
              bounds=None, gsd: float | None = None, tile: int | None = None, out=None) -> DsmResult:
    """Grid point heights, then fill small holes.

    With ``tile`` the grid is built tile by tile (each tile with a halo as
    wide as the hole filling reaches, so the result equals the one-pass
    grid). ``out`` is an optional ``(nrows, ncols)`` array to write into,
    e.g. a memory map from :func:`topolux.raster.tiles.create_grid`; pass a
    callable ``out(spec)`` to create it once the grid size is known.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) == 0:
        raise ValueError("no points to grid")
    if bounds is None:
        bounds = robust_bounds(xyz)
    spec = GridSpec.from_bounds(*bounds, resolution)
    if callable(out):
        out = out(spec)
    t = tiles.tile_size(tile)
    if t >= max(spec.nrows, spec.ncols):
        grid, count = accel.rasterize(xyz, spec.x_left, spec.y_top, spec.res, spec.nrows, spec.ncols, reducer)
        before = int(np.isnan(grid).sum())
        if fill_iterations > 0 and before:
            grid = accel.fill_nodata(grid, fill_iterations)
        filled = before - int(np.isnan(grid).sum())
        if out is not None:
            out[:] = grid
            grid = out
    else:
        grid = out if out is not None else np.full((spec.nrows, spec.ncols), np.nan, np.float32)
        filled = _build_tiled(xyz, spec, reducer, fill_iterations, t, grid)
        count = None
    log.info("DSM %d x %d at %.3f m, %d cells filled", spec.nrows, spec.ncols, spec.res, filled)
    return DsmResult(grid, spec, count, gsd, filled)


def _build_tiled(xyz, spec: GridSpec, reducer: str, fill_iterations: int, t: int, out) -> int:
    col = np.floor((xyz[:, 0] - spec.x_left) / spec.res).astype(np.int64)
    row = np.floor((spec.y_top - xyz[:, 1]) / spec.res).astype(np.int64)
    ok = (col >= 0) & (col < spec.ncols) & (row >= 0) & (row < spec.nrows)
    xyz, row, col = xyz[ok], row[ok], col[ok]
    across = -(-spec.ncols // t)
    down = -(-spec.nrows // t)
    tid = (row // t) * across + col // t
    order = np.argsort(tid, kind="stable")
    xyz, row, col, tid = xyz[order], row[order], col[order], tid[order]
    starts = np.searchsorted(tid, np.arange(across * down + 1))
    halo = min(max(fill_iterations, 0), t)
    filled = 0
    n_tiles = across * down
    for k, w in enumerate(tiles.windows(spec.nrows, spec.ncols, t, halo)):
        report_progress(k / n_tiles, "")
        tr, tc = w.r0 // t, w.c0 // t
        parts = []
        for r in range(max(0, tr - 1), min(down, tr + 2)):
            for c in range(max(0, tc - 1), min(across, tc + 2)):
                k = r * across + c
                parts.append(np.arange(starts[k], starts[k + 1]))
        idx = np.concatenate(parts) if parts else np.zeros(0, np.int64)
        sel = idx[(row[idx] >= w.hr0) & (row[idx] < w.hr1) & (col[idx] >= w.hc0) & (col[idx] < w.hc1)]
        ws = w.spec(spec)
        grid, _ = accel.rasterize(xyz[sel], ws.x_left, ws.y_top, ws.res, ws.nrows, ws.ncols, reducer)
        core = grid[w.inner]
        before = int(np.isnan(core).sum())
        if fill_iterations > 0 and before:
            grid = accel.fill_nodata(grid, fill_iterations)
            core = grid[w.inner]
        filled += before - int(np.isnan(core).sum())
        out[w.core] = core
    return filled


def default_resolution(recon: Reconstruction, xyz: np.ndarray) -> tuple[float, float | None]:
    """DSM resolution: twice the median GSD, or a grid of about 4 points per cell."""
    gsd = ground_sampling_distance(recon)
    if gsd:
        return nice_resolution(2 * gsd), gsd
    x0, y0, x1, y1 = robust_bounds(xyz)
    area = max((x1 - x0) * (y1 - y0), 1e-9)
    return nice_resolution(math.sqrt(4 * area / max(len(xyz), 1))), None
