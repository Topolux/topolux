"""Orthomosaic from oriented images and a DSM.

Each grid cell takes its colour from the image that sees it closest to the
image centre. Images are decoded in background threads while the previous
one is projected, so decoding and projection overlap.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from topolux import accel
from topolux.core.camera import pixel_to_normalized, scale_brown
from topolux.core.model import Reconstruction
from topolux.raster.grid import GridSpec, resample_nearest

log = logging.getLogger(__name__)


@dataclass
class OrthoResult:
    rgba: np.ndarray  # (rows, cols, 4) uint8
    spec: GridSpec
    used: dict[int, int]  # image id -> cells taken from it


def load_image(path: Path, scale: float) -> tuple[np.ndarray, float, float]:
    """Decode an image at about ``scale``; returns (array, sx, sy) actual scales."""
    with Image.open(path) as im:
        w, h = im.size
        if scale < 1.0:
            im.draft("RGB", (max(1, int(w * scale)), max(1, int(h * scale))))
            target = (max(1, round(w * scale)), max(1, round(h * scale)))
            if im.size != target:
                im = im.convert("RGB").resize(target, Image.BILINEAR)
        arr = np.asarray(im.convert("RGB"))
    return arr, arr.shape[1] / w, arr.shape[0] / h


def footprint(recon: Reconstruction, image_id: int, z_min: float, z_max: float, steps: int = 8):
    """XY bounds of the image border rays between the heights ``z_min`` and ``z_max``."""
    pose = recon.poses[image_id]
    cam = recon.cameras[recon.images[image_id].camera_id]
    w, h = cam.width, cam.height
    s = np.linspace(0, 1, steps)
    border = np.concatenate([
        np.stack([s * w, np.zeros_like(s)], 1), np.stack([s * w, np.full_like(s, h)], 1),
        np.stack([np.zeros_like(s), s * h], 1), np.stack([np.full_like(s, w), s * h], 1),
    ])
    xn = pixel_to_normalized(border, cam.brown)
    rays = np.concatenate([xn, np.ones((len(xn), 1))], 1) @ pose.R  # camera to world
    c = pose.center
    pts = []
    for z in (z_min, z_max):
        down = rays[:, 2]
        ok = np.abs(down) > 1e-9
        lam = (z - c[2]) / np.where(ok, down, 1)
        ok &= lam > 0
        pts.append(c + lam[ok, None] * rays[ok])
    pts = np.concatenate(pts)
    if len(pts) == 0:
        return None
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def _buffer_scale(cell_heights: np.ndarray, center_z: float, focal: float, res: float) -> float:
    """Depth-buffer pixel size so that one buffer pixel holds about one DSM cell.

    A buffer finer than the projected cell leaves gaps that let hidden cells
    look visible; the roof level (90th percentile height) gives the largest
    projected cells, which keeps the test conservative.
    """
    finite = cell_heights[np.isfinite(cell_heights)]
    if len(finite) == 0:
        return 1.0
    depth = center_z - float(np.percentile(finite, 90))
    if depth <= 1e-6:
        return 1.0
    return max(1.0, 1.5 * res * focal / depth)


def build_ortho(recon: Reconstruction, dsm: np.ndarray, dsm_spec: GridSpec, resolution: float | None = None,
                image_root: Path | None = None, image_scale: float = 0.5, edge_margin: float = 0.02,
                prefetch: int = 4, loader=load_image, visibility: bool = True, blend: float = 0.05,
                occlusion_tol: float = 1.0) -> OrthoResult:
    """Build a (true) orthomosaic.

    With ``visibility`` each image keeps a depth buffer of the DSM, so cells
    that a building hides from it are left to other images (true ortho).
    ``blend`` > 0 mixes images whose view of a cell is almost as good as the
    best one, which hides seams; ``blend`` <= 0 gives hard seams.
    """
    same = not resolution or abs(resolution - dsm_spec.res) < 1e-12
    spec = dsm_spec if same else dsm_spec.with_resolution(resolution)
    height = dsm if spec is dsm_spec else resample_nearest(dsm, dsm_spec, spec)
    height = np.ascontiguousarray(height, dtype=np.float32)
    finite = height[np.isfinite(height)]
    if len(finite) == 0:
        raise ValueError("DSM has no valid cells")
    z_min, z_max = float(finite.min()), float(finite.max())
    best = np.full((spec.nrows, spec.ncols), np.inf, dtype=np.float32)
    wsum = np.zeros((spec.nrows, spec.ncols), dtype=np.float32)
    acc = np.zeros((spec.nrows, spec.ncols, 3), dtype=np.float32)
    used: dict[int, int] = {}
    ids = []
    for i in recon.registered_ids:
        fp = footprint(recon, i, z_min, z_max)
        if fp is None:
            continue
        win = spec.window(*fp)
        if win[1] > win[0] and win[3] > win[2]:
            ids.append((i, win))

    def path_of(i):
        rec = recon.images[i]
        p = Path(rec.path) if rec.path else Path(rec.name)
        return p if p.is_absolute() or image_root is None else Path(image_root) / p

    with ThreadPoolExecutor(max_workers=max(1, prefetch)) as ex:
        futures = [ex.submit(loader, path_of(i), image_scale) for i, _ in ids]
        for (i, (r0, r1, c0, c1)), fut in zip(ids, futures):
            try:
                img, sx, sy = fut.result()
            except OSError as exc:
                log.warning("skipping %s: %s", recon.images[i].name, exc)
                continue
            cam = recon.cameras[recon.images[i].camera_id]
            brown = cam.brown.copy()
            brown[[0, 2]] *= sx
            brown[[1, 3]] *= sy
            pose = recon.poses[i]
            h = np.ascontiguousarray(height[r0:r1, c0:c1])
            bs = _buffer_scale(h, float(pose.center[2]), 0.5 * (brown[0] + brown[1]), spec.res)
            b = np.ascontiguousarray(best[r0:r1, c0:c1])
            ws = np.ascontiguousarray(wsum[r0:r1, c0:c1])
            ac = np.ascontiguousarray(acc[r0:r1, c0:c1])
            n = accel.ortho_accumulate(
                h, spec.x_left + c0 * spec.res, spec.y_top - r0 * spec.res, spec.res,
                brown, pose.R, pose.t, img, b, ws, ac, edge_margin=edge_margin, blend=blend,
                visibility=visibility, buffer_scale=bs, occlusion_tol=occlusion_tol,
            )
            if n:
                best[r0:r1, c0:c1] = b
                wsum[r0:r1, c0:c1] = ws
                acc[r0:r1, c0:c1] = ac
                used[i] = n
    covered = wsum > 0
    rgb = np.zeros((spec.nrows, spec.ncols, 3), dtype=np.uint8)
    rgb[covered] = np.clip(acc[covered] / wsum[covered, None] + 0.5, 0, 255).astype(np.uint8)
    alpha = np.where(covered, 255, 0).astype(np.uint8)
    rgba = np.concatenate([rgb, alpha[:, :, None]], axis=2)
    log.info("orthomosaic %d x %d from %d images", spec.nrows, spec.ncols, len(used))
    return OrthoResult(rgba, spec, used)


__all__ = ["OrthoResult", "build_ortho", "footprint", "load_image", "scale_brown"]
