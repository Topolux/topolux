"""Folders that Topolux writes, kept out of every search for input photos and videos.

A project's output folder (``project.workdir``) can sit inside its photo
folder, and so can the output folders of other projects. Their undistorted
copies, ortho tiles and texture pages must never come back as input photos.
Each output folder holds a small marker file; a folder with a run record
(``manifest.json``) counts too, for folders written before the marker.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Iterator
from pathlib import Path

MARK = ".topolux-output"
_RECORD = "manifest.json"
_TEXT = "Output folder of a Topolux project. Topolux does not read photos or videos from it.\n"


def mark_output(folder: Path) -> None:
    """Write the marker into ``folder`` (made when missing); errors are ignored."""
    folder = Path(folder)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        p = folder / MARK
        if not p.exists():
            p.write_text(_TEXT, encoding="utf-8")
    except OSError:
        pass


def is_output_dir(folder: Path) -> bool:
    """True for a folder that Topolux writes results into (its own project's or another's)."""
    folder = Path(folder)
    if (folder / MARK).is_file():
        return True
    rec = folder / _RECORD
    if not rec.is_file():
        return False
    try:  # a run record of Topolux, not some other program's manifest
        return '"stages"' in rec.read_text(encoding="utf-8", errors="replace")[:4096]
    except OSError:
        return False


def _same(a: Path, b: Path) -> bool:
    try:
        return os.path.samefile(a, b)
    except OSError:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def skipped(folder: Path, skip: Iterable[Path] = ()) -> bool:
    """True when ``folder`` is an output folder or one of ``skip``."""
    folder = Path(folder)
    return is_output_dir(folder) or any(_same(folder, s) for s in skip if Path(s).exists())


def walk_files(root: Path, recursive: bool = False, skip: Iterable[Path] = ()) -> Iterator[Path]:
    """Files in ``root`` (and its sub folders with ``recursive``), without the files of output
    folders and of the folders in ``skip``. Output folders are not entered at all."""
    root = Path(root)
    skip = [Path(s) for s in skip]
    if not root.is_dir():  # the folder asked for is read even when it is marked; only its sub folders are left out
        return
    if not recursive:
        for p in sorted(root.iterdir()):
            if p.is_file():
                yield p
        return
    for dirpath, dirnames, filenames in os.walk(root):
        here = Path(dirpath)
        dirnames[:] = sorted(d for d in dirnames if not skipped(here / d, skip))
        for f in sorted(filenames):
            yield here / f


def sub_dirs(root: Path, skip: Iterable[Path] = ()) -> list[Path]:
    """Sub folders of ``root`` that are not output folders or in ``skip``."""
    root = Path(root)
    skip = [Path(s) for s in skip]
    if not root.is_dir():
        return []
    return sorted(d for d in root.iterdir() if d.is_dir() and not skipped(d, skip))
