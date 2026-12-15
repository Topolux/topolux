"""Orthomosaic from oriented images and a DSM.

Each cell is coloured from the images that see it best (closest to their image
centre), with a depth-buffer visibility test against the DSM and soft seams.
Images are decoded in background threads while others are projected, and large
mosaics are made tile by tile.
"""

from __future__ import annotations

import logging
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from topolux import accel
from topolux.core import memory
from topolux.core.camera import pixel_to_normalized, scale_brown
from topolux.core.events import report_progress
from topolux.core.model import Reconstruction
from topolux.raster import tiles
from topolux.raster.grid import GridSpec
from topolux.raster.tiles import resample_window

log = logging.getLogger(__name__)
# working bytes per output cell of one tile besides its bands: heights, best view angle, view masks
ORTHO_BYTES_PER_CELL = 48
# extra bytes per cell when the source map is kept or areas are given to chosen photos
SOURCE_BYTES_PER_CELL = 40


@dataclass
class OrthoResult:
    rgba: np.ndarray | None  # (rows, cols, 4) uint8; None when tiles went to a sink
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


def occlusion_halo(recon: Reconstruction, ids, relief: float, res: float, cap: int) -> int:
    """Cells around a tile whose surface can hide cells in it from some image.

    A surface ``relief`` metres above the lowest ground hides ground up to
    ``relief * tan(view angle)`` away; the widest view angle of the images
    bounds that distance.
    """
    tan = 0.0
    for i in ids:
        cam = recon.cameras[recon.images[i].camera_id]
        f = min(cam.brown[0], cam.brown[1])
        if f > 0:
            tan = max(tan, 0.5 * float(np.hypot(cam.width, cam.height)) / f)
    return int(min(cap, np.ceil(relief * tan / res) + 2))


def build_ortho(recon: Reconstruction, dsm: np.ndarray, dsm_spec: GridSpec, resolution: float | None = None,
                image_root: Path | None = None, image_scale: float = 0.5, edge_margin: float = 0.02,
                prefetch: int = 4, loader=load_image, visibility: bool = True, blend: float = 0.05,
                occlusion_tol: float = 1.0, tile: int | None = None, sink=None,
                cache_images: int = 16, bands: int = 3, floating: bool = False, forced=None, label_sink=None,
                todo=None, skip=None) -> OrthoResult:
    """Build a (true) orthomosaic.

    With ``visibility`` each image keeps a depth buffer of the DSM, so cells
    that a building hides from it are left to other images (true ortho).
    ``blend`` > 0 mixes images whose view of a cell is almost as good as the
    best one, which hides seams; ``blend`` <= 0 gives hard seams.

    With ``tile`` the mosaic is made tile by tile (``dsm`` may be memory
    mapped); each finished tile goes to ``sink(window, rgba)`` and the result
    holds no full-size array. Decoded images are kept in a small cache so
    neighbouring tiles reuse them.

    With ``floating`` the loader returns float32 images of ``bands`` channels
    (NaN = no data) and the result is float32 with NaN where no image covers a
    cell, for example reflectance; otherwise RGBA uint8.

    Photo sources (seamline editing):

    * ``label_sink(window, ids)`` gets for each tile an int32 array of the
      image id whose view of each cell is best (-1 where none sees it).
    * ``forced(x_left, y_top, res, nrows, ncols)`` returns an int32 grid of
      image ids (-1 = free) for a window in model coordinates, or None. A cell
      given to an image is coloured from that image alone, without blending;
      where that image does not see the cell the usual choice stays.
    * ``todo(window)`` returning False skips a tile, and ``skip(window)`` is
      called for it instead (for example to copy it from an earlier result).
    """
    same = not resolution or abs(resolution - dsm_spec.res) < 1e-12
    spec = dsm_spec if same else dsm_spec.with_resolution(resolution)
    z_min, z_max = _height_range(dsm)
    extra = SOURCE_BYTES_PER_CELL if (forced is not None or label_sink is not None) else 0
    t = tiles.budget_tile(tile, ORTHO_BYTES_PER_CELL + extra + 4 * bands)
    ids = []
    for i in recon.registered_ids:
        fp = footprint(recon, i, z_min, z_max)
        if fp is None:
            continue
        win = spec.window(*fp)
        if win[1] > win[0] and win[3] > win[2]:
            ids.append((i, win))
    halo = 0
    if visibility and t < max(spec.nrows, spec.ncols):
        halo = occlusion_halo(recon, [i for i, _ in ids], z_max - z_min, spec.res, cap=t // 2)
    if sink is not None:
        full = None
    elif floating:
        full = memory.array((spec.nrows, spec.ncols, bands), np.float32, fill=np.nan)
    else:
        full = memory.array((spec.nrows, spec.ncols, 4), np.uint8)
    used: dict[int, int] = {}

    def path_of(i):
        rec = recon.images[i]
        p = Path(rec.path) if rec.path else Path(rec.name)
        return p if p.is_absolute() or image_root is None else Path(image_root) / p

    cache: OrderedDict = OrderedDict()
    with ThreadPoolExecutor(max_workers=max(1, prefetch)) as ex:

        def fetch(i):
            if i in cache:
                cache.move_to_end(i)
                return cache[i]
            fut = ex.submit(loader, path_of(i), image_scale)
            cache[i] = fut
            return fut

        wins = list(tiles.windows(spec.nrows, spec.ncols, t, halo))
        for k_tile, w in enumerate(wins):
            if todo is not None and not todo(w):
                if skip is not None:
                    skip(w)
                report_progress((k_tile + 1) / len(wins), "")
                continue
            hs = w.spec(spec)
            if same:
                height = np.ascontiguousarray(dsm[w.halo], dtype=np.float32)
            else:
                height = resample_window(dsm, dsm_spec, hs)
            best = np.full((hs.nrows, hs.ncols), np.inf, dtype=np.float32)
            wsum = np.zeros((hs.nrows, hs.ncols), dtype=np.float32)
            acc = np.zeros((hs.nrows, hs.ncols, bands if floating else 3), dtype=np.float32)
            labels = np.full((hs.nrows, hs.ncols), -1, np.int32) if label_sink is not None else None
            fmap = forced(hs.x_left, hs.y_top, spec.res, hs.nrows, hs.ncols) if forced is not None else None
            if fmap is not None and not (fmap >= 0).any():
                fmap = None
            if fmap is not None:
                fbest = np.full_like(best, np.inf)
                fwsum = np.zeros_like(wsum)
                facc = np.zeros_like(acc)
            jobs = []
            for i, (r0, r1, c0, c1) in ids:
                r0, r1, c0, c1 = max(r0, w.hr0), min(r1, w.hr1), max(c0, w.hc0), min(c1, w.hc1)
                core = r0 < w.r1 and r1 > w.r0 and c0 < w.c1 and c1 > w.c0
                if r1 > r0 and c1 > c0 and core:
                    jobs.append((i, (r0 - w.hr0, r1 - w.hr0, c0 - w.hc0, c1 - w.hc0)))
            pending = deque()
            queue = iter(jobs)
            for item in queue:
                pending.append((item, fetch(item[0])))
                if len(pending) >= max(1, prefetch):
                    break
            done_in_tile = 0
            while pending:
                report_progress((k_tile + done_in_tile / max(len(jobs), 1)) / len(wins), "")
                done_in_tile += 1
                (i, (r0, r1, c0, c1)), fut = pending.popleft()
                nxt = next(queue, None)
                if nxt is not None:
                    pending.append((nxt, fetch(nxt[0])))
                try:
                    img, sx, sy = fut.result()
                except OSError as exc:
                    log.warning("skipping %s: %s", recon.images[i].name, exc)
                    cache.pop(i, None)
                    continue
                cam = recon.cameras[recon.images[i].camera_id]
                brown = cam.brown.copy()
                brown[[0, 2]] *= sx
                brown[[1, 3]] *= sy
                pose = recon.poses[i]
                h = np.ascontiguousarray(height[r0:r1, c0:c1])
                bs = _buffer_scale(h, float(pose.center[2]), 0.5 * (brown[0] + brown[1]), spec.res)
                x0, y0 = hs.x_left + c0 * spec.res, hs.y_top - r0 * spec.res
                b = np.ascontiguousarray(best[r0:r1, c0:c1])
                before = b.copy() if labels is not None else None
                ws = np.ascontiguousarray(wsum[r0:r1, c0:c1])
                ac = np.ascontiguousarray(acc[r0:r1, c0:c1])
                kw = dict(edge_margin=edge_margin, visibility=visibility, buffer_scale=bs, occlusion_tol=occlusion_tol,
                          motion=pose.motion, readout=pose.readout)
                n = accel.ortho_accumulate(h, x0, y0, spec.res, brown, pose.R, pose.t, img, b, ws, ac, blend=blend,
                                           **kw)
                if n:
                    best[r0:r1, c0:c1] = b
                    wsum[r0:r1, c0:c1] = ws
                    acc[r0:r1, c0:c1] = ac
                    used[i] = used.get(i, 0) + n
                    if labels is not None:
                        lab = labels[r0:r1, c0:c1]
                        lab[b < before] = i
                if fmap is not None:
                    mine = fmap[r0:r1, c0:c1] == i
                    if mine.any():
                        fb = np.ascontiguousarray(fbest[r0:r1, c0:c1])
                        fb[~mine] = -np.inf  # other cells are closed to this image
                        fw = np.ascontiguousarray(fwsum[r0:r1, c0:c1])
                        fa = np.ascontiguousarray(facc[r0:r1, c0:c1])
                        if accel.ortho_accumulate(h, x0, y0, spec.res, brown, pose.R, pose.t, img, fb, fw, fa,
                                                  blend=0.0, **kw):
                            fbest[r0:r1, c0:c1][mine] = fb[mine]
                            fwsum[r0:r1, c0:c1] = fw
                            facc[r0:r1, c0:c1] = fa
                while len(cache) > max(cache_images, prefetch):
                    cache.popitem(last=False)
            if fmap is not None:
                take = (fmap >= 0) & (fwsum > 0)
                wsum[take] = fwsum[take]
                acc[take] = facc[take]
                if labels is not None:
                    labels[take] = fmap[take]
            rgba = _finish_float(wsum[w.inner], acc[w.inner]) if floating else _finish(wsum[w.inner], acc[w.inner])
            if labels is not None:
                label_sink(w, labels[w.inner])
            if sink is not None:
                sink(w, rgba)
            else:
                full[w.core] = rgba
    log.info("orthomosaic %d x %d from %d images", spec.nrows, spec.ncols, len(used))
    return OrthoResult(full, spec, used)


def _height_range(dsm: np.ndarray, rows_per_block: int = 4096) -> tuple[float, float]:
    lo, hi = np.inf, -np.inf
    for r in range(0, dsm.shape[0], rows_per_block):
        blk = np.asarray(dsm[r : r + rows_per_block], dtype=np.float32)
        blk = blk[np.isfinite(blk)]
        if len(blk):
            lo, hi = min(lo, float(blk.min())), max(hi, float(blk.max()))
    if not np.isfinite(lo):
        raise ValueError("DSM has no valid cells")
    return lo, hi


def _finish(wsum: np.ndarray, acc: np.ndarray) -> np.ndarray:
    covered = wsum > 0
    rgba = np.zeros(wsum.shape + (4,), dtype=np.uint8)
    rgba[covered, :3] = np.clip(acc[covered] / wsum[covered, None] + 0.5, 0, 255).astype(np.uint8)
    rgba[covered, 3] = 255
    return rgba


def _finish_float(wsum: np.ndarray, acc: np.ndarray) -> np.ndarray:
    out = np.full(acc.shape, np.nan, np.float32)
    covered = wsum > 0
    out[covered] = acc[covered] / wsum[covered, None]
    return out


__all__ = ["OrthoResult", "build_ortho", "footprint", "load_image", "scale_brown"]
