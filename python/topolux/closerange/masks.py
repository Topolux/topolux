"""Object masks: parts of the images to ignore (background, turntable, people, sky).

A mask is a PNG named ``<image name>.png`` (COLMAP's convention, e.g.
``IMG_1.JPG.png``, also for a HEIC or RAW original) or ``<image stem>.png`` in the mask folder, mirroring the
sub folders of the images. Black (0) marks pixels to ignore. Masks are used
for feature extraction (no tie points on the background) and to remove
dense points that fall on masked pixels in most images that see them.
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

import numpy as np

from topolux.core.camera import project

log = logging.getLogger(__name__)


def find_mask(mask_dir: Path, name: str) -> Path | None:
    mask_dir = Path(mask_dir)
    rel = Path(name)
    for cand in (mask_dir / f"{rel.as_posix()}.png", mask_dir / rel.with_suffix(".png")):
        if cand.is_file():
            return cand
    # a JPEG copy of a HEIC or RAW photo: the mask may carry the original name (IMG_1.HEIC.png)
    folder = (mask_dir / rel).parent
    if folder.is_dir():
        stem = rel.stem.lower()
        for cand in sorted(folder.glob("*.png")):
            parts = cand.name.lower().rsplit(".", 2)
            if len(parts) == 3 and parts[0] == stem:
                return cand
    return None


def prepare_colmap_masks(mask_dir: Path, names, out: Path) -> tuple[Path, int]:
    """Copy masks to ``out`` as ``<image name>.png``, the names COLMAP looks for; returns (out, count)."""
    out = Path(out)
    if out.exists():
        shutil.rmtree(out)
    n = 0
    for name in names:
        src = find_mask(mask_dir, name)
        if src is None:
            continue
        dst = out / f"{name}.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        n += 1
    out.mkdir(parents=True, exist_ok=True)
    return out, n


def load_mask(path: Path, size: tuple[int, int] | None = None) -> np.ndarray:
    """Boolean keep-array (True = use the pixel), resized to ``size`` (width, height) if given."""
    from PIL import Image

    with Image.open(path) as im:
        m = im.convert("L")
        if size is not None and m.size != tuple(size):
            m = m.resize(tuple(size), Image.NEAREST)
        return np.asarray(m) > 0


def filter_points(xyz: np.ndarray, recon, mask_dir: Path, min_fraction: float = 0.5,
                  chunk: int = 2_000_000) -> np.ndarray:
    """Keep-flags of points: False where most images with a mask that see the point mask it out.

    ``xyz`` is in the stored frame of ``recon``. Points no masked image sees are kept.
    """
    xyz = np.asarray(xyz, np.float64)
    seen = np.zeros(len(xyz), np.int32)
    masked = np.zeros(len(xyz), np.int32)
    used = 0
    for iid in recon.registered_ids:
        im = recon.images[iid]
        mp = find_mask(mask_dir, im.name)
        if mp is None:
            continue
        cam = recon.cameras[im.camera_id]
        keep = load_mask(mp, (cam.width, cam.height))
        p = recon.poses[iid]
        used += 1
        for s in range(0, len(xyz), chunk):
            uv, depth = project(xyz[s:s + chunk], p.R, p.t, cam.brown)
            ok = np.isfinite(uv).all(1) & (depth > 0)
            u = np.floor(uv[:, 0]).astype(np.int64, copy=False)
            v = np.floor(uv[:, 1]).astype(np.int64, copy=False)
            ok &= (u >= 0) & (v >= 0) & (u < cam.width) & (v < cam.height)
            idx = np.nonzero(ok)[0]
            seen[s + idx] += 1
            masked[s + idx] += ~keep[v[idx], u[idx]]
    if not used:
        log.warning("no mask matched a registered image in %s", mask_dir)
    return ~((seen > 0) & (masked > min_fraction * seen))
