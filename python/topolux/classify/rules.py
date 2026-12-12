"""Rule-based point classification into ASPRS classes.

The rules use height above the terrain model, local shape (voxel
covariance features) and colour:

* noise: far below the terrain, or isolated;
* ground: within ``ground_threshold`` of the terrain;
* building: thin surfaces (roofs and walls) high enough above the ground,
  not green, forming a connected footprint of at least ``building_min_area``;
* vegetation: green or not a thin surface, split into low, medium and high by height;
* everything else stays unclassified (cars, fences, street furniture).

No training data is needed, so the result is predictable; a learned
classifier can be added later as a plugin with the same output.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from topolux.classify.features import voxel_features
from topolux.classify.labels import label

ASPRS = {1: "unclassified", 2: "ground", 3: "low vegetation", 4: "medium vegetation", 5: "high vegetation",
         6: "building", 7: "low noise"}


@dataclass
class ClassifyParams:
    voxel: float = 0.5  # m, neighbourhood of the shape features
    ground_threshold: float = 0.3  # m
    low_vegetation_max: float = 0.5  # m above ground
    medium_vegetation_max: float = 2.0
    building_min_height: float = 2.0
    building_min_area: float = 15.0  # m2
    linearity_max: float = 0.8
    scattering_max: float = 0.08
    green_min: float = 0.04  # excess green (2g - r - b) / (r + g + b)
    noise_below: float = 1.0  # m under the terrain
    min_neighbours: int = 4  # fewer points around a point make it noise


def excess_green(rgb: np.ndarray) -> np.ndarray:
    c = np.asarray(rgb, np.float64)
    s = c.sum(axis=1)
    return np.where(s > 0, (2 * c[:, 1] - c[:, 0] - c[:, 2]) / np.maximum(s, 1e-9), 0.0)


def classify_points(xyz: np.ndarray, rgb: np.ndarray | None, ground_z: np.ndarray,
                    params: ClassifyParams | None = None) -> np.ndarray:
    """ASPRS class codes (uint8) of the points; ``ground_z`` is the terrain height under each point."""
    p = params or ClassifyParams()
    xyz = np.asarray(xyz, np.float64)
    n = len(xyz)
    cls = np.ones(n, np.uint8)
    if n == 0:
        return cls
    hag = xyz[:, 2] - np.asarray(ground_z, np.float64)
    known = np.isfinite(hag)
    f = voxel_features(xyz, p.voxel, excess_green(rgb) if rgb is not None else None)
    # colour averaged over the neighbourhood: single pixels are too noisy
    green = f.mean_values >= p.green_min if rgb is not None else np.zeros(n, bool)
    noise = known & (hag < -p.noise_below) | (f.count < p.min_neighbours)
    ground = known & ~noise & (np.abs(hag) <= p.ground_threshold)
    above = known & ~noise & ~ground & (hag > 0)
    # thin surfaces (roofs, walls); thin lines such as wires are not buildings
    planar = (f.scattering <= p.scattering_max) & (f.linearity <= p.linearity_max)
    cand = above & planar & ~green & (hag >= p.building_min_height)
    building = np.zeros(n, bool)
    if cand.any():
        # footprint of candidate points; components smaller than the minimum area are not buildings
        cell = p.voxel
        x0, y0 = xyz[:, 0].min(), xyz[:, 1].min()
        ci = ((xyz[:, 0] - x0) / cell).astype(np.int64)
        ri = ((xyz[:, 1] - y0) / cell).astype(np.int64)
        grid = np.zeros((ri.max() + 1, ci.max() + 1), bool)
        grid[ri[cand], ci[cand]] = True
        lab, k = label(grid)
        area = np.bincount(lab.ravel(), minlength=k + 1) * cell * cell
        big = area >= p.building_min_area
        big[0] = False
        fp = big[lab]
        pad = np.pad(fp, 1)  # one cell more: roof edges and corners mix roof and wall points
        h, w = fp.shape
        fp = np.logical_or.reduce([pad[1 + dy:h + 1 + dy, 1 + dx:w + 1 + dx]
                                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
        # walls below the minimum height and the edges of roofs belong to the building they stand in
        building = above & ~green & fp[ri, ci] & (planar | (hag >= p.building_min_height))
    veg = above & ~building & (green | ~planar)
    cls[ground] = 2
    cls[veg & (hag < p.low_vegetation_max)] = 3
    cls[veg & (hag >= p.low_vegetation_max) & (hag < p.medium_vegetation_max)] = 4
    cls[veg & (hag >= p.medium_vegetation_max)] = 5
    cls[building] = 6
    cls[noise] = 7
    return cls
