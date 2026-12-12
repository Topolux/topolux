"""Pick the reference band for Structure from Motion and write 8-bit copies of it.

Band images are often 12 or 16 bit; SfM engines read 8-bit images best, so
the reference band is stretched to 8 bits with one mapping for all images.
The copies keep the original relative names.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from topolux.msi.bands import Capture, group_captures, pick_reference
from topolux.msi.radiometry import read_raw


def panel_keys(captures: dict[str, Capture], panel_files) -> set[str]:
    panel = {Path(p).resolve() for p in panel_files}
    return {k for k, c in captures.items() if any(Path(f).resolve() in panel for f in c.files.values())}


def select(paths, root: Path, reference: str = "auto", panel_files=()):
    """(captures without panel captures, reference band, reference image paths)."""
    caps = group_captures(paths, root)
    if not caps:
        raise ValueError("no multispectral band images found (no band name in XMP or file names)")
    for k in panel_keys(caps, panel_files):
        caps.pop(k)
    ref = pick_reference(caps, reference)
    refs = [c.files[ref] for c in caps.values() if ref in c.files]
    return caps, ref, sorted(refs)


def stretch_limits(files, sample: int = 24) -> tuple[float, float]:
    files = list(files)
    pick = [files[i] for i in np.linspace(0, len(files) - 1, min(sample, len(files))).astype(int)]
    vals = []
    for f in pick:
        dn, _ = read_raw(f)
        vals.append(dn[::4, ::4].ravel())
    v = np.concatenate(vals)
    lo, hi = np.percentile(v, [0.1, 99.9])
    return float(lo), float(max(hi, lo + 1.0))


def write_8bit(files, root: Path, out_dir: Path, limits: tuple[float, float] | None = None) -> Path:
    """8-bit copies of ``files`` under ``out_dir`` with the same relative names."""
    lo, hi = limits or stretch_limits(files)
    for f in files:
        dst = out_dir / Path(f).relative_to(root)
        if dst.exists() and dst.stat().st_mtime >= Path(f).stat().st_mtime:
            continue
        dn, _ = read_raw(f)
        g = np.clip((dn - lo) / (hi - lo), 0, 1)
        img = (np.sqrt(g) * 255 + 0.5).astype(np.uint8)  # sqrt brightens shadows for feature detection
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(img).save(dst)
    return out_dir
