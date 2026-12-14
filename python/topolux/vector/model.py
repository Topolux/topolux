"""Feature and layer containers."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

KINDS = ("Point", "LineString", "Polygon")


@dataclass
class Feature:
    """One geometry with its attributes.

    ``parts`` holds one ``(N, 2)`` or ``(N, 3)`` array for a point or a line,
    and the rings of a polygon (outer ring first, then holes; not repeated at
    the end).
    """

    kind: str
    parts: list[np.ndarray]
    props: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"unknown geometry type {self.kind!r}")
        self.parts = [np.atleast_2d(np.asarray(p, np.float64)) for p in self.parts]

    @property
    def has_z(self) -> bool:
        return all(p.shape[1] >= 3 for p in self.parts)

    def bounds(self) -> tuple[float, float, float, float]:
        xy = np.concatenate([p[:, :2] for p in self.parts])
        return float(xy[:, 0].min()), float(xy[:, 1].min()), float(xy[:, 0].max()), float(xy[:, 1].max())


@dataclass
class Layer:
    """Features of one kind in one coordinate system (``crs`` None = not stated in the file)."""

    name: str
    features: list[Feature] = field(default_factory=list)
    crs: str | None = None
    fields: dict[str, str] = field(default_factory=dict)  # name -> "REAL", "INTEGER" or "TEXT"


def close_ring(ring: np.ndarray) -> np.ndarray:
    """Drop the repeated closing vertex of a ring."""
    ring = np.asarray(ring, np.float64)
    if len(ring) > 1 and np.allclose(ring[0, :2], ring[-1, :2], rtol=0.0, atol=1e-9):
        ring = ring[:-1]
    return ring


def polygon_rings(features: list[Feature]) -> tuple[np.ndarray, np.ndarray]:
    """All rings of polygon features as ``(xy, ring_offsets)`` for the polygon kernels (even-odd rule)."""
    rings = [p[:, :2] for f in features if f.kind == "Polygon" for p in f.parts if len(p) >= 3]
    if not rings:
        return np.zeros((0, 2)), np.zeros(1, np.int64)
    offsets = np.concatenate([[0], np.cumsum([len(r) for r in rings])]).astype(np.int64)
    return np.ascontiguousarray(np.concatenate(rings)), offsets


def ring_area(ring: np.ndarray) -> float:
    """Signed planar area (shoelace); positive when counter-clockwise with y up."""
    x, y = ring[:, 0] - ring[0, 0], ring[:, 1] - ring[0, 1]  # local origin keeps map coordinates exact
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def polygon_area(f: Feature) -> float:
    """Planar area of a polygon: outer ring minus holes."""
    if f.kind != "Polygon" or not f.parts:
        return 0.0
    return abs(ring_area(f.parts[0])) - sum(abs(ring_area(h)) for h in f.parts[1:])
