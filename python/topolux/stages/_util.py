"""Helpers shared by stages."""

from __future__ import annotations

import json
from pathlib import Path


def file_signature(*paths) -> list:
    """Name, size and modification time of files (None for missing ones)."""
    out = []
    for p in paths:
        if p is None:
            continue
        p = Path(p)
        try:
            st = p.stat()
            out.append([str(p), st.st_size, int(st.st_mtime_ns)])
        except FileNotFoundError:
            out.append([str(p), None, None])
    return out


def write_json(path: Path, data) -> Path:
    path = Path(path)
    path.write_text(json.dumps(data, indent=1, default=_default))
    return path


def read_json(path: Path):
    return json.loads(Path(path).read_text())


def _default(o):
    import numpy as np

    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def match_name(name: str, index: dict[str, str]) -> str | None:
    """Find ``name`` among image names by full path, file name or stem (case-insensitive)."""
    key = name.replace("\\", "/").lower()
    for k in (key, key.rsplit("/", 1)[-1], key.rsplit("/", 1)[-1].rsplit(".", 1)[0]):
        if k in index:
            return index[k]
    return None


def name_index(names) -> dict[str, str]:
    """Lookup table for :func:`match_name`; ambiguous short keys are dropped."""
    idx: dict[str, str] = {}
    clash: set[str] = set()
    for n in names:
        full = n.replace("\\", "/").lower()
        base = full.rsplit("/", 1)[-1]
        stem = base.rsplit(".", 1)[0]
        for k in {full, base, stem}:
            if k in idx and idx[k] != n:
                clash.add(k)
            idx[k] = n
    for k in clash:
        idx.pop(k, None)
    return idx


def image_root(cfg) -> Path:
    """Folder the image names of the reconstruction refer to.

    Multispectral projects run SfM on 8-bit copies of the reference band,
    thermal projects on 8-bit temperature images, projects with HEIC/HEIF or
    RAW photos on JPEG copies; the import stage writes them.
    """
    if cfg.multispectral.enabled or cfg.thermal.enabled:
        return cfg.workdir / "import" / "sfm_images"
    conv = cfg.workdir / "import" / "sfm_images"
    if (conv / ".converted").is_file():  # HEIC/HEIF or RAW images converted by the import stage
        return conv
    return cfg.image_dir
