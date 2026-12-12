"""Training views for Gaussian splatting: undistorted pinhole images and poses.

Splatting trainers expect pinhole cameras, so every image is resampled to
the pinhole camera with the same focal length and principal point (lens
distortion removed) at ``scale`` of its size.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from topolux.core.camera import distort
from topolux.core.model import Reconstruction


@dataclass
class View:
    name: str
    image: np.ndarray  # (h, w, 3) uint8
    K: np.ndarray  # (3, 3) pinhole intrinsics, pixel centres at (i, j)
    viewmat: np.ndarray  # (4, 4) world to camera
    mask: np.ndarray  # (h, w) bool, pixels that the source image covers


def undistort_maps(brown: np.ndarray, width: int, height: int, scale: float):
    """Source pixel coordinates (COLMAP convention) of each output pixel, and the output pinhole K."""
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    fx, fy, cx, cy = brown[0] * scale, brown[1] * scale, brown[2] * scale, brown[3] * scale
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    xn = np.stack([(u.ravel() - cx) / fx, (v.ravel() - cy) / fy], 1)
    xd = distort(xn, brown)
    su = (xd[:, 0] * brown[0] + brown[2]).reshape(h, w)
    sv = (xd[:, 1] * brown[1] + brown[3]).reshape(h, w)
    # gsplat and most trainers put pixel centres at integer coordinates
    K = np.array([[fx, 0, cx - 0.5], [0, fy, cy - 0.5], [0, 0, 1.0]])
    return su, sv, K


def remap(img: np.ndarray, su: np.ndarray, sv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bilinear sampling of ``img`` at COLMAP pixel coordinates; black outside. Also returns the inside mask."""
    h, w = img.shape[:2]
    x, y = su - 0.5, sv - 0.5
    x0, y0 = np.floor(x).astype(np.int64), np.floor(y).astype(np.int64)
    fx, fy = (x - x0)[..., None], (y - y0)[..., None]
    inside = (x0 >= 0) & (y0 >= 0) & (x0 < w - 1) & (y0 < h - 1)
    x0c, y0c = np.clip(x0, 0, w - 2), np.clip(y0, 0, h - 2)
    f = img.astype(np.float32)
    out = (f[y0c, x0c] * (1 - fx) * (1 - fy) + f[y0c, x0c + 1] * fx * (1 - fy)
           + f[y0c + 1, x0c] * (1 - fx) * fy + f[y0c + 1, x0c + 1] * fx * fy)
    out[~inside] = 0
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), inside


def iter_views(recon: Reconstruction, image_root: Path, scale: float = 0.5, ids=None):
    """Undistorted training views, one at a time (images are decoded lazily)."""
    maps: dict[int, tuple] = {}
    for iid in ids if ids is not None else recon.registered_ids:
        rec = recon.images[iid]
        cam = recon.cameras[rec.camera_id]
        if rec.camera_id not in maps:
            maps[rec.camera_id] = undistort_maps(cam.brown, cam.width, cam.height, scale)
        su, sv, K = maps[rec.camera_id]
        with Image.open(Path(image_root) / rec.name) as im:
            img = np.asarray(im.convert("RGB"))
        if img.shape[1] != cam.width or img.shape[0] != cam.height:
            raise ValueError(f"{rec.name}: image size differs from its camera")
        pose = recon.poses[iid]
        vm = np.eye(4)
        vm[:3, :3], vm[:3, 3] = pose.R, pose.t
        img_u, mask = remap(img, su, sv)
        yield View(rec.name, img_u, K, vm, mask)


def scene_scale(recon: Reconstruction) -> float:
    """Radius of the camera centres around their mean (1.1 x the largest distance)."""
    c = recon.centers()
    if len(c) < 2:
        return 1.0
    return float(1.1 * np.linalg.norm(c - c.mean(axis=0), axis=1).max())
