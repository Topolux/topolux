"""Small file helpers shared by the stages and stores."""

from __future__ import annotations

import os
import time
from pathlib import Path

REPLACE_WAITS = (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8)  # s between tries, about 2 s in all


def replace_file(src, dst) -> Path:
    """Move ``src`` over ``dst`` in one step, as :func:`os.replace`.

    On Windows a file that was just written can be held open for a moment by
    another program (a virus scanner, a search indexer, a viewer), and the
    replace then fails with "Access is denied". It is tried again a few times
    before the error is raised.
    """
    for wait in (*REPLACE_WAITS, None):
        try:
            os.replace(src, dst)
            return Path(dst)
        except PermissionError:
            if wait is None:
                raise
            time.sleep(wait)
    return Path(dst)  # not reached


def disk_bytes(path) -> int:
    """Bytes of the files in ``path`` (a file or a folder with everything below it); 0 when missing."""
    p = Path(path)
    if p.is_file():
        return p.stat().st_size
    total = 0
    for root, _dirs, files in os.walk(p):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f), follow_symlinks=False).st_size
            except OSError:  # removed meanwhile
                pass
    return total


def format_bytes(n: float) -> str:
    """``n`` bytes as kB, MB or GB."""
    for unit, size in (("GB", 2**30), ("MB", 2**20), ("kB", 2**10)):
        if n >= size:
            return f"{n / size:.1f} {unit}"
    return f"{int(n)} B"


def disk_use(workdir, top: int = 0) -> list[tuple[str, int]]:
    """(folder, bytes) of the folders in ``workdir``, largest first; with ``top``, only that many."""
    d = Path(workdir)
    if not d.is_dir():
        return []
    rows = sorted(((c.name, disk_bytes(c)) for c in d.iterdir() if c.is_dir()), key=lambda r: -r[1])
    return rows[:top] if top else rows
