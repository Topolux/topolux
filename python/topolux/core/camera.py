"""Camera models, projection and undistortion.

Camera models follow the COLMAP naming and parameter order. Internally every
model is expanded to one 12-element vector

    fx, fy, cx, cy, k1, k2, p1, p2, k3, k4, k5, k6

which is the OpenCV rational Brown-Conrady model. Image coordinates use the
COLMAP convention: the origin is the top-left corner of the top-left pixel,
so pixel centers sit at (i + 0.5, j + 0.5).
"""

from __future__ import annotations

import numpy as np

# name -> parameter names, in COLMAP order
CAMERA_MODELS: dict[str, tuple[str, ...]] = {
    "SIMPLE_PINHOLE": ("f", "cx", "cy"),
    "PINHOLE": ("fx", "fy", "cx", "cy"),
    "SIMPLE_RADIAL": ("f", "cx", "cy", "k1"),
    "RADIAL": ("f", "cx", "cy", "k1", "k2"),
    "OPENCV": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"),
    "FULL_OPENCV": ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6"),
}

BROWN_NAMES = ("fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6")


def to_brown(model: str, params) -> np.ndarray:
    """Expand model parameters to the 12-element Brown vector."""
    names = CAMERA_MODELS.get(model)
    if names is None:
        raise ValueError(f"unsupported camera model {model!r}")
    params = np.asarray(params, dtype=np.float64)
    if params.shape != (len(names),):
        raise ValueError(f"{model} expects {len(names)} parameters, got {params.shape}")
    vals = dict(zip(names, params))
    if "f" in vals:
        vals["fx"] = vals["fy"] = vals.pop("f")
    return np.array([vals.get(n, 0.0) for n in BROWN_NAMES], dtype=np.float64)


def from_brown(model: str, brown) -> np.ndarray:
    """Collapse a Brown vector to the parameters of ``model``."""
    names = CAMERA_MODELS[model]
    vals = dict(zip(BROWN_NAMES, np.asarray(brown, dtype=np.float64)))
    vals["f"] = 0.5 * (vals["fx"] + vals["fy"])
    return np.array([vals[n] for n in names], dtype=np.float64)


def scale_brown(brown, scale: float) -> np.ndarray:
    """Intrinsics for an image resized by ``scale`` (distortion is unchanged)."""
    b = np.array(brown, dtype=np.float64)
    b[:4] *= scale
    return b


def distort(xn: np.ndarray, brown: np.ndarray) -> np.ndarray:
    """Apply lens distortion to normalized coordinates of shape (N, 2)."""
    k1, k2, p1, p2, k3, k4, k5, k6 = brown[4:12]
    x, y = xn[:, 0], xn[:, 1]
    r2 = x * x + y * y
    r4 = r2 * r2
    r6 = r4 * r2
    radial = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / (1.0 + k4 * r2 + k5 * r4 + k6 * r6)
    xy = x * y
    xd = x * radial + 2.0 * p1 * xy + p2 * (r2 + 2.0 * x * x)
    yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * xy
    return np.stack([xd, yd], axis=1)


def undistort_normalized(xd: np.ndarray, brown: np.ndarray, iterations: int = 20) -> np.ndarray:
    """Invert :func:`distort` by fixed-point iteration (N, 2)."""
    if not np.any(brown[4:12]):
        return xd.copy()
    x = xd.copy()
    for _ in range(iterations):
        err = distort(x, brown) - xd
        x = x - err
        if np.max(np.abs(err), initial=0.0) < 1e-12:
            break
    return x


def pixel_to_normalized(uv: np.ndarray, brown: np.ndarray) -> np.ndarray:
    """Pixel coordinates (N, 2) to undistorted normalized coordinates."""
    xd = np.empty_like(uv, dtype=np.float64)
    xd[:, 0] = (uv[:, 0] - brown[2]) / brown[0]
    xd[:, 1] = (uv[:, 1] - brown[3]) / brown[1]
    return undistort_normalized(xd, brown)


def project(points: np.ndarray, R: np.ndarray, t: np.ndarray, brown: np.ndarray):
    """Project world points (N, 3) with a world-to-camera pose.

    Returns pixel coordinates (N, 2) and depths (N,). Points behind the
    camera get NaN pixel coordinates.
    """
    pc = points @ R.T + t
    z = pc[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        xn = pc[:, :2] / z[:, None]
    xd = distort(xn, brown)
    uv = np.empty_like(xd)
    uv[:, 0] = brown[0] * xd[:, 0] + brown[2]
    uv[:, 1] = brown[1] * xd[:, 1] + brown[3]
    uv[z <= 0] = np.nan
    return uv, z
