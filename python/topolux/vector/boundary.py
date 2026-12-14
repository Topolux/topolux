"""The processing-area polygon of a project (``[project] boundary``)."""

from __future__ import annotations

import logging

import numpy as np

from topolux import accel
from topolux.vector.model import polygon_rings
from topolux.vector.read import read_polygons, to_stored

log = logging.getLogger(__name__)


class Boundary:
    """Rings of the processing area in the reconstruction's stored frame (even-odd rule)."""

    def __init__(self, xy: np.ndarray, offsets: np.ndarray):
        self.xy, self.offsets = xy, offsets

    @classmethod
    def load(cls, path, frame) -> "Boundary":
        feats, crs = read_polygons(path)
        xy, offsets = polygon_rings(to_stored(feats, crs, frame))
        return cls(xy, offsets)

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        return (float(self.xy[:, 0].min()), float(self.xy[:, 1].min()),
                float(self.xy[:, 0].max()), float(self.xy[:, 1].max()))

    def contains(self, xyz: np.ndarray, chunk: int = 5_000_000) -> np.ndarray:
        """Boolean flag per point: inside the area."""
        xyz = np.asarray(xyz)
        out = np.zeros(len(xyz), bool)
        for i in range(0, len(xyz), chunk):
            out[i:i + chunk] = accel.points_in_polygon(xyz[i:i + chunk, :2], self.xy, self.offsets).astype(bool)
        return out

    def mask_grid(self, grid: np.ndarray, spec, rows_per_block: int = 2048) -> int:
        """Set the cells outside the area to NaN (in place, block by block); returns how many were cut."""
        cut = 0
        for r0 in range(0, spec.nrows, rows_per_block):
            r1 = min(spec.nrows, r0 + rows_per_block)
            inside = accel.polygon_mask(self.xy, self.offsets, spec.x_left, spec.y_top - r0 * spec.res, spec.res,
                                        r1 - r0, spec.ncols).astype(bool)
            block = grid[r0:r1]
            out = ~inside & np.isfinite(block)
            cut += int(out.sum())
            block[~inside] = np.nan
        return cut


def project_boundary(cfg, frame) -> Boundary | None:
    """The configured processing area, or None."""
    if cfg.project.boundary is None:
        return None
    path = cfg.resolve(cfg.project.boundary)
    b = Boundary.load(path, frame)
    log.info("processing area: %s", path.name)
    return b


def boundary_signature(cfg) -> list | None:
    from topolux.stages._util import file_signature

    if cfg.project.boundary is None:
        return None
    return file_signature(cfg.resolve(cfg.project.boundary))
