"""The same photo in two folders: find second copies by their picture data.

A drone keeps its photos in one folder and an app or a processing tool often
writes them again into another one (for example DJI's ``images`` and
``output`` folders), sometimes with more metadata. Byte by byte the files
differ, but the compressed picture is the same. For a JPEG the key is a hash of
the start of its entropy-coded data (after the first SOS marker), which an EXIF
or XMP edit does not touch; for other formats a hash of the file.

Of each set of copies the one with a GPS position is kept, then the one with
more metadata (the larger header), then the one in the earlier folder.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

SCAN_BYTES = 1 << 20  # picture data hashed per photo
_cache: dict[tuple[str, int, int], tuple[str, int]] = {}


@dataclass
class Copy:
    skipped: Path
    kept: Path


def _jpeg_scan_start(fh) -> int | None:
    """Offset of the first byte after the SOS header of a JPEG, or None."""
    if fh.read(2) != b"\xff\xd8":
        return None
    while True:
        b = fh.read(1)
        while b and b != b"\xff":
            b = fh.read(1)
        while b == b"\xff":
            b = fh.read(1)
        if not b:
            return None
        marker = b[0]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:
            continue
        size = fh.read(2)
        if len(size) < 2:
            return None
        n = int.from_bytes(size, "big")
        if marker == 0xDA:
            return fh.tell() + n - 2
        fh.seek(n - 2, 1)


def picture_key(path: str | Path) -> tuple[str, int]:
    """(hash of the picture data, size of what comes before it) for ``path``."""
    path = Path(path)
    st = path.stat()
    ck = (str(path), st.st_size, st.st_mtime_ns)
    hit = _cache.get(ck)
    if hit is not None:
        return hit
    with open(path, "rb") as fh:
        start = _jpeg_scan_start(fh) if path.suffix.lower() in (".jpg", ".jpeg") else None
        if start is None:
            fh.seek(0)
            data, head = fh.read(), 0
            key = hashlib.blake2b(data, digest_size=16).hexdigest() + f":{len(data)}"
        else:
            fh.seek(start)
            data, head = fh.read(SCAN_BYTES), start
            key = "jpeg:" + hashlib.blake2b(data, digest_size=16).hexdigest()
    _cache[ck] = (key, head)
    return key, head


def _has_gps(path: Path) -> bool:
    try:
        from topolux.io.exif import read_image_meta

        return bool(read_image_meta(path).has_gps)
    except Exception:  # noqa: BLE001 - an unreadable header counts as no position
        return False


def find_copies(paths: list[Path], threads: int = 8) -> tuple[list[Path], list[Copy]]:
    """Photos without their second copies, and the copies left out (with the photo kept for each).

    Only photos in different folders are compared: the order of ``paths`` is kept.
    """
    paths = [Path(p) for p in paths]
    if len({p.parent for p in paths}) < 2:
        return paths, []
    from concurrent.futures import ThreadPoolExecutor

    def key(p):
        try:
            return picture_key(p)
        except OSError:
            return None

    with ThreadPoolExecutor(max_workers=max(1, min(threads, 16))) as ex:
        keys = list(ex.map(key, paths))
    groups: dict[str, list[int]] = {}
    for i, k in enumerate(keys):
        if k is not None:
            groups.setdefault(k[0], []).append(i)
    drop: dict[int, int] = {}
    for members in groups.values():
        if len(members) < 2 or len({paths[i].parent for i in members}) < 2:
            continue
        best = max(members, key=lambda i: (_has_gps(paths[i]), keys[i][1], -i))
        for i in members:
            if i != best:
                drop[i] = best
    copies = [Copy(paths[i], paths[j]) for i, j in sorted(drop.items())]
    if copies:
        log.info("%d photos are second copies of photos in another folder and are left out, e.g. %s",
                 len(copies), copies[0].skipped)
    return [p for i, p in enumerate(paths) if i not in drop], copies
