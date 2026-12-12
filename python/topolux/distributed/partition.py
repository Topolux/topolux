"""Partition of camera positions into submodels.

The area is cut recursively along its longer side at the median camera
position (a k-d tree) until each part has at most ``max_images`` cameras.
The parts (core boxes) tile the plane without gaps; each submodel takes the
cameras within ``overlap`` metres of its core box, so neighbouring submodels
share images and their products overlap.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

INF = 1e12


@dataclass
class Box:
    x0: float
    y0: float
    x1: float
    y1: float

    def contains(self, x, y) -> np.ndarray:
        x, y = np.asarray(x), np.asarray(y)
        return (x >= self.x0) & (x < self.x1) & (y >= self.y0) & (y < self.y1)

    def inside(self, x, y) -> np.ndarray:
        """Signed distance to the box border: positive inside, negative outside (Chebyshev outside)."""
        x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
        return np.minimum(np.minimum(x - self.x0, self.x1 - x), np.minimum(y - self.y0, self.y1 - y))

    def grow(self, d: float) -> Box:
        return Box(self.x0 - d, self.y0 - d, self.x1 + d, self.y1 + d)

    def to_list(self) -> list[float]:
        return [self.x0, self.y0, self.x1, self.y1]


def partition(xy: np.ndarray, max_images: int, overlap: float) -> list[tuple[Box, np.ndarray]]:
    """(core box, indices of the cameras of the submodel) for each submodel."""
    xy = np.asarray(xy, np.float64)
    if max_images < 3:
        raise ValueError("a submodel needs at least 3 images")
    leaves: list[tuple[Box, np.ndarray]] = []

    def cut(box: Box, idx: np.ndarray) -> None:
        if len(idx) <= max_images:
            leaves.append((box, idx))
            return
        p = xy[idx]
        axis = 0 if np.ptp(p[:, 0]) >= np.ptp(p[:, 1]) else 1
        order = idx[np.argsort(p[:, axis], kind="stable")]
        half = len(order) // 2
        v = 0.5 * (xy[order[half - 1], axis] + xy[order[half], axis])
        if axis == 0:
            cut(Box(box.x0, box.y0, v, box.y1), order[:half])
            cut(Box(v, box.y0, box.x1, box.y1), order[half:])
        else:
            cut(Box(box.x0, box.y0, box.x1, v), order[:half])
            cut(Box(box.x0, v, box.x1, box.y1), order[half:])

    cut(Box(-INF, -INF, INF, INF), np.arange(len(xy)))
    out = []
    for box, _ in leaves:
        members = np.nonzero(box.grow(overlap).contains(xy[:, 0], xy[:, 1]))[0]
        out.append((box, members))
    return out
