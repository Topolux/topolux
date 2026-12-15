"""Raster grid definition shared by DSM and orthomosaic."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from topolux.core import memory

MAX_CELLS = 2_000_000_000


@dataclass
class GridSpec:
    """North-up grid in the stored (offset) frame of a reconstruction."""

    x_left: float
    y_top: float
    res: float
    nrows: int
    ncols: int

    @classmethod
    def from_bounds(cls, xmin, ymin, xmax, ymax, res, max_cells: int = MAX_CELLS) -> "GridSpec":
        if res <= 0:
            raise ValueError("resolution must be positive")
        x_left = math.floor(xmin / res) * res
        y_top = math.ceil(ymax / res) * res
        ncols = max(1, int(math.ceil((xmax - x_left) / res)))
        nrows = max(1, int(math.ceil((y_top - ymin) / res)))
        if nrows * ncols > max_cells:
            raise ValueError(f"grid of {nrows} x {ncols} cells is too large; increase the resolution value")
        return cls(x_left, y_top, res, nrows, ncols)

    @classmethod
    def fitting(cls, xmin, ymin, xmax, ymax, res, max_cells: int = MAX_CELLS,
                step=None) -> "GridSpec":
        """Like :meth:`from_bounds`, but a grid that would have more than ``max_cells`` cells gets a
        coarser resolution (``step(res)`` rounds it, e.g. to a nice value) instead of failing."""
        try:
            return cls.from_bounds(xmin, ymin, xmax, ymax, res, max_cells)
        except ValueError:
            if res <= 0:
                raise
        cells = math.ceil((xmax - xmin) / res + 1) * math.ceil((ymax - ymin) / res + 1)
        new = res * math.sqrt(cells / max_cells) * 1.01
        for _ in range(64):
            new = step(new) if step else new
            try:
                return cls.from_bounds(xmin, ymin, xmax, ymax, new, max_cells)
            except ValueError:
                new *= 1.1
        raise ValueError("no resolution fits the grid limit")

    def with_resolution(self, res: float) -> "GridSpec":
        return GridSpec.from_bounds(self.x_left, self.y_top - self.nrows * self.res,
                                    self.x_left + self.ncols * self.res, self.y_top, res)

    def cell_centers(self):
        xs = self.x_left + (np.arange(self.ncols) + 0.5) * self.res
        ys = self.y_top - (np.arange(self.nrows) + 0.5) * self.res
        return xs, ys

    def window(self, xmin, ymin, xmax, ymax):
        """Row/column slice covering the bounds, clipped to the grid."""
        c0 = max(0, int(math.floor((xmin - self.x_left) / self.res)))
        c1 = min(self.ncols, int(math.ceil((xmax - self.x_left) / self.res)))
        r0 = max(0, int(math.floor((self.y_top - ymax) / self.res)))
        r1 = min(self.nrows, int(math.ceil((self.y_top - ymin) / self.res)))
        return r0, r1, c0, c1

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(asdict(self)))

    @classmethod
    def load(cls, path) -> "GridSpec":
        return cls(**json.loads(Path(path).read_text()))


def resample_nearest(grid: np.ndarray, src: GridSpec, dst: GridSpec, out: np.ndarray | None = None) -> np.ndarray:
    """Nearest-neighbour resampling of ``grid`` onto ``dst``, in bands of rows."""
    xs, ys = dst.cell_centers()
    cols = np.floor((xs - src.x_left) / src.res).astype(np.int64)
    rows = np.floor((src.y_top - ys) / src.res).astype(np.int64)
    okc = (cols >= 0) & (cols < src.ncols)
    okr = (rows >= 0) & (rows < src.nrows)
    if out is None:
        out = memory.array((dst.nrows, dst.ncols), np.float32, fill=np.nan)
    else:
        out[:] = np.nan
    cin = np.nonzero(okc)[0]
    step = band_rows(dst.ncols, cell_bytes=16)
    for b0 in range(0, dst.nrows, step):
        b1 = min(dst.nrows, b0 + step)
        rin = np.nonzero(okr[b0:b1])[0]
        if len(rin) and len(cin):
            out[np.ix_(rin + b0, cin)] = grid[np.ix_(rows[b0:b1][rin], cols[cin])]
    return out


def sample_bilinear(grid: np.ndarray, spec: GridSpec, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Bilinear interpolation at points (x, y) between cell centres; NaN outside."""
    fc = (np.asarray(x, float) - spec.x_left) / spec.res - 0.5
    fr = (spec.y_top - np.asarray(y, float)) / spec.res - 0.5
    c0 = np.clip(np.floor(fc).astype(np.int64), 0, max(spec.ncols - 2, 0))
    r0 = np.clip(np.floor(fr).astype(np.int64), 0, max(spec.nrows - 2, 0))
    c1 = np.minimum(c0 + 1, spec.ncols - 1)
    r1 = np.minimum(r0 + 1, spec.nrows - 1)
    ax = np.clip(fc - c0, 0.0, 1.0)
    ay = np.clip(fr - r0, 0.0, 1.0)
    g = grid  # indexed first and converted after, so a float32 grid is never copied whole
    top = g[r0, c0].astype(np.float64) * (1 - ax) + g[r0, c1].astype(np.float64) * ax
    bot = g[r1, c0].astype(np.float64) * (1 - ax) + g[r1, c1].astype(np.float64) * ax
    out = top * (1 - ay) + bot * ay
    outside = (fc < -0.5) | (fr < -0.5) | (fc > spec.ncols - 0.5) | (fr > spec.nrows - 0.5)
    out[outside] = np.nan
    return out


BAND_CELLS: int | None = None  # fixed cells per band (tests); None: sized from the memory budget
CELL_BYTES = 128  # working memory per cell while a band is resampled (coordinates, indices, weights)


def band_rows(ncols: int, cells: int | None = None, cell_bytes: float = CELL_BYTES) -> int:
    """Rows per band when a whole grid is worked through row by row: ``cells`` (or :data:`BAND_CELLS`)
    cells per band, else as many as fit a quarter of the memory budget at ``cell_bytes`` per cell."""
    c = cells if cells is not None else BAND_CELLS
    if c:
        return max(1, int(c) // max(1, int(ncols)))
    return memory.rows_for(max(1, int(ncols)) * cell_bytes)


def resample_rows(grid: np.ndarray, src: GridSpec, dst: GridSpec, r0: int, r1: int) -> np.ndarray:
    """Bilinear resampling of ``grid`` onto rows ``r0:r1`` of ``dst`` (float32)."""
    xs = dst.x_left + (np.arange(dst.ncols) + 0.5) * dst.res
    ys = dst.y_top - (np.arange(r0, r1) + 0.5) * dst.res
    X, Y = np.meshgrid(xs, ys)
    return sample_bilinear(grid, src, X.ravel(), Y.ravel()).reshape(r1 - r0, dst.ncols).astype(np.float32)


def resample_bilinear(grid: np.ndarray, src: GridSpec, dst: GridSpec, out: np.ndarray | None = None) -> np.ndarray:
    """Bilinear resampling of ``grid`` onto the cell centres of ``dst``, in bands of rows so large
    grids need little memory; ``out`` (e.g. a memory-mapped grid) receives the result."""
    if out is None:
        out = memory.array((dst.nrows, dst.ncols), np.float32)
    step = band_rows(dst.ncols)
    for r0 in range(0, dst.nrows, step):
        r1 = min(dst.nrows, r0 + step)
        out[r0:r1] = resample_rows(grid, src, dst, r0, r1)
    return out
