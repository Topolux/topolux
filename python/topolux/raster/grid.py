"""Raster grid definition shared by DSM and orthomosaic."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass
class GridSpec:
    """North-up grid in the stored (offset) frame of a reconstruction."""

    x_left: float
    y_top: float
    res: float
    nrows: int
    ncols: int

    @classmethod
    def from_bounds(cls, xmin, ymin, xmax, ymax, res, max_cells: int = 2_000_000_000) -> "GridSpec":
        if res <= 0:
            raise ValueError("resolution must be positive")
        x_left = math.floor(xmin / res) * res
        y_top = math.ceil(ymax / res) * res
        ncols = max(1, int(math.ceil((xmax - x_left) / res)))
        nrows = max(1, int(math.ceil((y_top - ymin) / res)))
        if nrows * ncols > max_cells:
            raise ValueError(f"grid of {nrows} x {ncols} cells is too large; increase the resolution value")
        return cls(x_left, y_top, res, nrows, ncols)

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


def resample_nearest(grid: np.ndarray, src: GridSpec, dst: GridSpec) -> np.ndarray:
    """Nearest-neighbour resampling of ``grid`` onto ``dst``."""
    xs, ys = dst.cell_centers()
    cols = np.floor((xs - src.x_left) / src.res).astype(np.int64)
    rows = np.floor((src.y_top - ys) / src.res).astype(np.int64)
    okc = (cols >= 0) & (cols < src.ncols)
    okr = (rows >= 0) & (rows < src.nrows)
    out = np.full((dst.nrows, dst.ncols), np.nan, dtype=np.float32)
    sub = grid[np.ix_(rows[okr], cols[okc])]
    out[np.ix_(np.nonzero(okr)[0], np.nonzero(okc)[0])] = sub
    return out
