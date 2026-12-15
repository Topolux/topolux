"""Viewpoints and rendering of a :class:`MeshIndex` for the 3D drawing view (no OpenGL needed)."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from topolux import accel


@dataclass
class Viewpoint:
    """Orbit camera: looks at ``target`` (absolute) from ``distance`` metres,
    ``yaw`` degrees clockwise from north and ``pitch`` degrees below the horizon."""

    target: np.ndarray = field(default_factory=lambda: np.zeros(3))
    distance: float = 50.0
    yaw: float = 0.0
    pitch: float = 45.0
    fov: float = 50.0  # vertical field of view (degrees)

    @classmethod
    def fit(cls, index, yaw: float = 0.0, pitch: float = 45.0, fov: float = 50.0) -> "Viewpoint":
        lo, hi = index.bounds
        r = 0.5 * float(np.linalg.norm(hi - lo)) or 10.0
        return cls(0.5 * (lo + hi), r / math.tan(math.radians(fov) / 2) * 1.1, yaw, pitch, fov)

    def forward(self) -> np.ndarray:
        y, p = math.radians(self.yaw), math.radians(self.pitch)
        return np.array([math.sin(y) * math.cos(p), math.cos(y) * math.cos(p), -math.sin(p)])

    @property
    def center(self) -> np.ndarray:
        return np.asarray(self.target, np.float64) - self.distance * self.forward()

    def rotation(self) -> np.ndarray:
        """World to camera rotation, rows: right, down, forward."""
        f = self.forward()
        right = np.cross(f, [0.0, 0.0, 1.0])
        if np.linalg.norm(right) < 1e-9:
            y = math.radians(self.yaw)
            right = np.array([math.cos(y), -math.sin(y), 0.0])
        right /= np.linalg.norm(right)
        down = np.cross(f, right)
        return np.stack([right, down, f])

    def focal(self, height: int) -> float:
        return 0.5 * height / math.tan(math.radians(self.fov) / 2)

    def ray(self, x: float, y: float, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Absolute origin and unit direction through the screen point (x, y) (pixels from the top left)."""
        f = self.focal(height)
        d = np.array([(x - width / 2) / f, (y - height / 2) / f, 1.0])
        d = self.rotation().T @ d
        return self.center, d / np.linalg.norm(d)

    def project(self, points, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
        """Screen positions (n, 2) and depths of absolute points; NaN behind the camera."""
        P = np.asarray(points, np.float64).reshape(-1, 3)
        c = (P - self.center) @ self.rotation().T
        f = self.focal(height)
        with np.errstate(divide="ignore", invalid="ignore"):
            xy = np.c_[f * c[:, 0] / c[:, 2] + width / 2, f * c[:, 1] / c[:, 2] + height / 2]
        xy[c[:, 2] <= 0] = np.nan
        return xy, c[:, 2]

    def orbit(self, dyaw: float, dpitch: float) -> None:
        self.yaw = (self.yaw + dyaw) % 360.0
        self.pitch = float(np.clip(self.pitch + dpitch, -10.0, 89.9))

    def pan(self, dx: float, dy: float, width: int, height: int) -> None:
        """Move the target by a screen drag of (dx, dy) pixels."""
        R = self.rotation()
        s = self.distance / self.focal(height)
        self.target = np.asarray(self.target, np.float64) - s * (dx * R[0] + dy * R[1])

    def zoom(self, factor: float, toward=None) -> None:
        """Distance times ``factor``; with ``toward`` (absolute point) the target moves to keep it in place."""
        factor = float(np.clip(factor, 0.05, 20.0))
        if toward is not None:
            t = np.asarray(self.target, np.float64)
            self.target = t + (1.0 - factor) * (np.asarray(toward, np.float64) - t)
        self.distance = max(self.distance * factor, 0.05)


def render_view(index, view: Viewpoint, width: int, height: int, background=(11, 17, 18), textured: bool = True):
    """RGB image, depth (along the view axis) and face id per pixel of a mesh from a viewpoint."""
    textured = textured and index.uv is not None and index.page is not None and len(index.pages) > 0
    pages = None
    if textured:
        pages = getattr(index, "_packed_pages", None)
        if pages is None or pages.source is not index.pages:
            pages = accel.PackedPages([index.pages[i] for i in range(len(index.pages))])
            pages.source = index.pages
            index._packed_pages = pages
    cam = view.center - index.offset
    near = max(0.01, 1e-4 * view.distance)
    return accel.render_mesh(index.vertices, index.faces, index.uv if textured else None,
                             index.page if textured else None, pages, index.colors, cam, view.rotation(),
                             view.focal(height), width / 2, height / 2, near, background, width, height)
