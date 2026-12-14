"""Small PNG previews of rasters for reports."""

from __future__ import annotations

import numpy as np
from PIL import Image

# colour ramp for heights: low (blue-green) to high (brown, white)
_RAMP = np.array([
    [0.00, 40, 90, 160], [0.20, 60, 150, 120], [0.45, 170, 200, 110],
    [0.70, 200, 160, 90], [0.88, 150, 110, 80], [1.00, 245, 245, 245],
])


def _step(shape, max_size: int) -> int:
    return max(1, int(np.ceil(max(shape[:2]) / max_size)))


def downsample(arr: np.ndarray, max_size: int = 1200) -> np.ndarray:
    k = _step(arr.shape, max_size)
    return arr[::k, ::k]


def colorize_heights(grid: np.ndarray, res: float, max_size: int = 1200) -> np.ndarray:
    """RGBA preview: colour ramp by height times a hillshade."""
    k = _step(grid.shape, max_size)
    g = grid[::k, ::k].astype(np.float64)
    valid = np.isfinite(g)
    rgba = np.zeros(g.shape + (4,), np.uint8)
    if not valid.any():
        return rgba
    lo, hi = np.percentile(g[valid], [2, 98])
    t = np.clip((g - lo) / max(hi - lo, 1e-9), 0, 1)
    t = np.where(valid, t, 0)
    rgb = np.stack([np.interp(t, _RAMP[:, 0], _RAMP[:, c]) for c in (1, 2, 3)], axis=-1)
    filled = np.where(valid, g, np.nanmedian(g[valid]))
    gy, gx = np.gradient(filled, res * k)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    az, alt = np.deg2rad(315), np.deg2rad(45)
    shade = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect)
    shade = 0.55 + 0.45 * np.clip(shade, 0, 1)
    rgba[..., :3] = np.clip(rgb * shade[..., None], 0, 255).astype(np.uint8)
    rgba[..., 3] = np.where(valid, 255, 0)
    return rgba


def save_png(path, rgba: np.ndarray) -> None:
    # ``optimize`` tries every PNG filter and takes several times longer for a few percent
    Image.fromarray(np.ascontiguousarray(rgba)).save(path)
