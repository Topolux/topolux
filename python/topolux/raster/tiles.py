"""Tiled raster processing: grids kept on disk and windows with halos.

Large surveys give rasters that do not fit in memory at full resolution.
Grids are stored as raw ``.npy`` files with a JSON sidecar holding the
:class:`GridSpec`, so later stages open them memory-mapped and read only the
window they work on.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from topolux.raster.geotiff import TILE
from topolux.raster.grid import GridSpec

DEFAULT_TILE = 4096  # cells per side; a multiple of the GeoTIFF tile


@dataclass(frozen=True)
class Window:
    """Core window [r0:r1, c0:c1] and the halo window [hr0:hr1, hc0:hc1] around it."""

    r0: int
    r1: int
    c0: int
    c1: int
    hr0: int
    hr1: int
    hc0: int
    hc1: int

    @property
    def core(self) -> tuple[slice, slice]:
        return slice(self.r0, self.r1), slice(self.c0, self.c1)

    @property
    def halo(self) -> tuple[slice, slice]:
        return slice(self.hr0, self.hr1), slice(self.hc0, self.hc1)

    @property
    def inner(self) -> tuple[slice, slice]:
        """The core window inside an array that covers the halo window."""
        return slice(self.r0 - self.hr0, self.r1 - self.hr0), slice(self.c0 - self.hc0, self.c1 - self.hc0)

    def spec(self, grid: GridSpec, halo: bool = True) -> GridSpec:
        r0, r1, c0, c1 = (self.hr0, self.hr1, self.hc0, self.hc1) if halo else (self.r0, self.r1, self.c0, self.c1)
        return GridSpec(grid.x_left + c0 * grid.res, grid.y_top - r0 * grid.res, grid.res, r1 - r0, c1 - c0)


def tile_size(value: int | None) -> int:
    """Round a tile size to the GeoTIFF tile; 0 or None means one tile for the whole grid."""
    if not value:
        return 1 << 30
    return max(TILE, int(value) // TILE * TILE)


def budget_tile(value: int | None, bytes_per_cell: float, share: float = 0.25) -> int:
    """:func:`tile_size`, made smaller when one tile (with its working arrays of ``bytes_per_cell``)
    would not fit ``share`` of the active memory budget; ``0`` (whole grid) is capped the same way."""
    from topolux.core import memory

    t = tile_size(value)
    side = int((memory.piece(share) / max(bytes_per_cell, 1.0)) ** 0.5)
    return max(TILE, min(t, side // TILE * TILE))


def windows(nrows: int, ncols: int, tile: int | None = DEFAULT_TILE, halo: int = 0) -> Iterator[Window]:
    """Row-major tiles of ``tile`` cells, each with ``halo`` extra cells clipped to the grid."""
    t = tile_size(tile)
    for r0 in range(0, nrows, t):
        r1 = min(nrows, r0 + t)
        for c0 in range(0, ncols, t):
            c1 = min(ncols, c0 + t)
            yield Window(r0, r1, c0, c1, max(0, r0 - halo), min(nrows, r1 + halo), max(0, c0 - halo),
                         min(ncols, c1 + halo))


def _sidecar(path: Path) -> Path:
    return path.with_suffix(".json")


def create_grid(path, spec: GridSpec, dtype=np.float32, fill=np.nan) -> np.memmap:
    """A writable memory-mapped grid on disk, filled with ``fill``."""
    path = Path(path)
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(spec.nrows, spec.ncols))
    arr[:] = fill
    spec.save(_sidecar(path))
    return arr


def save_grid(path, grid: np.ndarray, spec: GridSpec) -> Path:
    path = Path(path)
    np.save(path, np.asarray(grid))
    spec.save(_sidecar(path))
    return path


def open_grid(path, mode: str = "r") -> tuple[np.ndarray, GridSpec]:
    """Open a grid written by :func:`create_grid` / :func:`save_grid` (memory-mapped).

    Older ``.npz`` grids (``grid``, ``x_left``, ``y_top``, ``res``) are read into memory.
    """
    path = Path(path)
    if path.suffix == ".npz":
        z = np.load(path)
        g = z["grid"]
        return g, GridSpec(float(z["x_left"]), float(z["y_top"]), float(z["res"]), *g.shape)
    arr = np.load(path, mmap_mode=mode)
    return arr, GridSpec.load(_sidecar(path))


def resample_window(grid: np.ndarray, src: GridSpec, dst: GridSpec) -> np.ndarray:
    """Nearest-neighbour cells of a (memory-mapped) ``grid`` at the cell centres of ``dst``.

    Reads only the rows and columns it needs.
    """
    xs, ys = dst.cell_centers()
    cols = np.floor((xs - src.x_left) / src.res).astype(np.int64)
    rows = np.floor((src.y_top - ys) / src.res).astype(np.int64)
    okc = (cols >= 0) & (cols < src.ncols)
    okr = (rows >= 0) & (rows < src.nrows)
    out = np.full((dst.nrows, dst.ncols), np.nan, dtype=np.float32)
    if not okc.any() or not okr.any():
        return out
    rr, cc = rows[okr], cols[okc]
    block = np.asarray(grid[rr.min() : rr.max() + 1, cc.min() : cc.max() + 1], dtype=np.float32)
    out[np.ix_(np.nonzero(okr)[0], np.nonzero(okc)[0])] = block[np.ix_(rr - rr.min(), cc - cc.min())]
    return out


class Subsampler:
    """Collects every ``step``-th cell of tiles into a small preview array."""

    def __init__(self, nrows: int, ncols: int, max_size: int = 1200, bands: int | None = None, dtype=np.float32,
                 fill=np.nan):
        self.step = max(1, int(np.ceil(max(nrows, ncols) / max_size)))
        shape = (-(-nrows // self.step), -(-ncols // self.step))
        self.array = np.full(shape + ((bands,) if bands else ()), fill, dtype=dtype)

    def add(self, r0: int, c0: int, block: np.ndarray) -> None:
        k = self.step
        i0, j0 = (-r0) % k, (-c0) % k
        sub = block[i0::k, j0::k]
        pr, pc = (r0 + i0) // k, (c0 + j0) // k
        self.array[pr : pr + sub.shape[0], pc : pc + sub.shape[1]] = sub


def grid_stats(grid: np.ndarray, rows_per_block: int | None = None) -> dict:
    """Valid-cell count, min and max of a (memory-mapped) float grid, read in row blocks
    (sized from the memory budget unless given)."""
    from topolux.core import memory

    rows_per_block = rows_per_block or min(4096, memory.rows_for(grid.shape[1] * 12))
    n, lo, hi = 0, np.inf, -np.inf
    for r in range(0, grid.shape[0], rows_per_block):
        blk = np.asarray(grid[r : r + rows_per_block], dtype=np.float32)
        v = blk[np.isfinite(blk)]
        n += len(v)
        if len(v):
            lo, hi = min(lo, float(v.min())), max(hi, float(v.max()))
    return {"valid": n, "cells": int(grid.shape[0] * grid.shape[1]), "min": lo if n else None,
            "max": hi if n else None}


def write_height_geotiff(path, grid: np.ndarray, geo, z_offset: float, nodata: float = -9999.0, threads: int = 4,
                         rows_per_block: int = 2048) -> Path:
    """Write stored-frame heights as absolute heights, block by block, NaN as ``nodata``."""
    from topolux.core import memory
    from topolux.raster.geotiff import GeoTiffWriter

    rows_per_block = min(rows_per_block, memory.rows_for(grid.shape[1] * 16))
    step = max(TILE, rows_per_block // TILE * TILE)
    with GeoTiffWriter(path, grid.shape[0], grid.shape[1], 1, np.float32, geo, threads=threads) as w:
        for r in range(0, grid.shape[0], step):
            blk = np.asarray(grid[r : r + step], dtype=np.float32)
            w.write(r, 0, np.where(np.isnan(blk), np.float32(nodata), blk + np.float32(z_offset)))
    return Path(path)
