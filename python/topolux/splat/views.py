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


AUTO_LONG_SIDE = 1600  # long side of the training images in pixels when image_scale is 0 (automatic)
MIN_LONG_SIDE = 800  # the memory budget lowers the scale down to this, then the number of images
BYTES_PER_PIXEL = 4  # RGB and the coverage mask, uint8 and bool


@dataclass
class ViewPlan:
    ids: list[int]  # images to train on, spread over the block
    scale: float  # of the image size
    size: tuple[int, int]  # (width, height) of the largest training image
    total: int  # registered images
    nbytes: int  # memory the views take
    reason: str  # what decided the scale and the count

    def describe(self) -> str:
        return (f"training on {len(self.ids)} of {self.total} images at {self.size[0]} x {self.size[1]} px "
                f"(scale {self.scale:.3g}, {self.nbytes / 2**30:.1f} GB): {self.reason}")


def _spread(ids: list[int], n: int) -> list[int]:
    if n >= len(ids):
        return list(ids)
    return [ids[i] for i in np.linspace(0, len(ids) - 1, max(n, 1)).round().astype(int)]


def plan_views(recon: Reconstruction, scale: float = 0.0, max_images: int = 0, budget: int = 0,
               ids=None) -> ViewPlan:
    """Pick the scale and the images so the views fit ``budget`` bytes.

    ``scale`` 0 trains at a long side of :data:`AUTO_LONG_SIDE` px. When the
    views do not fit, the scale is lowered first, down to a long side of
    :data:`MIN_LONG_SIDE` px, then images are left out evenly over the block.
    """
    ids = list(ids if ids is not None else recon.registered_ids)
    total = len(ids)
    if max_images and len(ids) > max_images:
        ids = _spread(ids, max_images)
    w = max((recon.cameras[recon.images[i].camera_id].width for i in ids), default=1)
    h = max((recon.cameras[recon.images[i].camera_id].height for i in ids), default=1)
    long = max(w, h, 1)
    if scale and scale > 0:
        s, reason = min(float(scale), 1.0), "splat.image_scale"
    else:
        s, reason = min(1.0, AUTO_LONG_SIDE / long), f"automatic, long side about {AUTO_LONG_SIDE} px"

    def nbytes(sc: float, n: int) -> int:
        return int(n * round(w * sc) * round(h * sc) * BYTES_PER_PIXEL)

    if budget > 0 and ids and nbytes(s, len(ids)) > budget:
        floor = min(s, MIN_LONG_SIDE / long)
        fit = s * (budget / nbytes(s, len(ids))) ** 0.5
        if fit >= floor:
            s = fit
            reason = f"scale lowered to fit the memory budget of {budget / 2**30:.1f} GB"
        else:
            s = floor
            n = max(int(budget // max(nbytes(s, 1), 1)), 1)
            ids = _spread(ids, n)
            reason = f"scale and image count lowered to fit the memory budget of {budget / 2**30:.1f} GB"
    size = (max(1, round(w * s)), max(1, round(h * s)))
    return ViewPlan(ids, s, size, total, nbytes(s, len(ids)), reason)


class ViewSet:
    """The training views of a plan, decoded one at a time each time they are read."""

    def __init__(self, recon: Reconstruction, image_root: Path, plan: ViewPlan):
        self.recon, self.image_root, self.plan = recon, image_root, plan

    def __len__(self) -> int:
        return len(self.plan.ids)

    def __iter__(self):
        return iter_views(self.recon, self.image_root, self.plan.scale, self.plan.ids)

    def __getitem__(self, k: int) -> View:
        return next(iter_views(self.recon, self.image_root, self.plan.scale, [self.plan.ids[k]]))


def scene_scale(recon: Reconstruction) -> float:
    """Radius of the camera centres around their mean (1.1 x the largest distance)."""
    c = recon.centers()
    if len(c) < 2:
        return 1.0
    return float(1.1 * np.linalg.norm(c - c.mean(axis=0), axis=1).max())
