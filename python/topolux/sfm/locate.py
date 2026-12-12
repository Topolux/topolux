"""Find a COLMAP program on this computer.

Topolux looks in this order and uses the first COLMAP it finds:

1. ``sfm.colmap`` from the project, when it is set to a path or another name;
2. ``colmap`` on the ``PATH``;
3. the copy that Topolux downloaded itself (``topolux setup colmap``),
   kept in the Topolux data folder;
4. usual install folders (for example ``C:\\COLMAP`` on Windows).

When none is found, SfM runs through pycolmap, the Python build of COLMAP
that installs with Topolux (see :func:`topolux.sfm.colmap.colmap_runner`).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

WINDOWS = sys.platform == "win32"


@dataclass(frozen=True)
class ColmapLocation:
    path: str
    source: str  # "config", "path", "topolux" (downloaded by Topolux) or "folder" (a usual install folder)

    def describe(self) -> str:
        return {"config": "set in the project", "path": "on the PATH", "topolux": "downloaded by Topolux",
                "folder": "found in an install folder"}.get(self.source, self.source)


def data_dir() -> Path:
    """Topolux's per-user data folder (``TOPOLUX_HOME`` overrides it)."""
    env = os.environ.get("TOPOLUX_HOME")
    if env:
        return Path(env)
    if WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Topolux"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "Topolux"
    base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "topolux"


def colmap_home() -> Path:
    """Folder that holds the COLMAP builds that Topolux downloads."""
    return data_dir() / "colmap"


def installed_record() -> dict | None:
    """The record that :func:`topolux.sfm.install.install_colmap` wrote, if its program still exists."""
    f = colmap_home() / "installed.json"
    try:
        rec = json.loads(f.read_text())
    except (OSError, ValueError):
        return None
    exe = rec.get("exe")
    return rec if exe and Path(exe).is_file() else None


def exe_in(folder: Path) -> Path | None:
    """The COLMAP program inside an unpacked COLMAP folder, or None."""
    names = ("bin/colmap.exe", "colmap.exe", "COLMAP.bat") if WINDOWS else ("bin/colmap", "colmap")
    for root in (folder, *_subdirs(folder)):
        for n in names:
            p = root / n
            if p.is_file():
                return p
    return None


def _subdirs(folder: Path) -> list[Path]:
    try:
        return sorted(d for d in folder.iterdir() if d.is_dir())
    except OSError:
        return []


def usual_folders() -> list[Path]:
    home = Path.home()
    if WINDOWS:
        out = [Path(os.environ.get("SystemDrive", "C:") + "\\") / "COLMAP"]
        for var in ("ProgramFiles", "ProgramW6432", "LOCALAPPDATA"):
            v = os.environ.get(var)
            if v:
                out.append(Path(v) / "COLMAP")
        out += [home / "COLMAP", home / "Downloads" / "colmap-x64-windows-cuda",
                home / "Downloads" / "colmap-x64-windows-nocuda"]
        return out
    return [home / ".local", Path("/snap"), Path("/opt/colmap"), Path("/usr/local"),
            Path("/opt/homebrew"), home / "COLMAP"]


def _which(name: str) -> str | None:
    found = shutil.which(name)
    if found:
        return found
    if WINDOWS:
        return shutil.which(name + ".bat")
    return None


def find_colmap(configured: str | None = "colmap") -> ColmapLocation | None:
    """The COLMAP program to use, or None when this computer has none."""
    configured = (configured or "").strip()
    if configured and configured != "colmap":
        p = Path(configured).expanduser()
        if p.is_dir():
            inside = exe_in(p)
            if inside:
                return ColmapLocation(str(inside), "config")
        elif p.is_file():
            return ColmapLocation(str(p), "config")
        found = _which(configured)
        if found:
            return ColmapLocation(found, "config")
        log.warning("sfm.colmap = %r was not found; looking for COLMAP elsewhere", configured)
    found = _which("colmap")
    if found:
        return ColmapLocation(found, "path")
    rec = installed_record()
    if rec:
        return ColmapLocation(rec["exe"], "topolux")
    for folder in usual_folders():
        if WINDOWS:
            inside = exe_in(folder) if folder.is_dir() else None
        else:
            inside = folder / "bin" / "colmap"
            inside = inside if inside.is_file() else None
        if inside:
            return ColmapLocation(str(inside), "folder")
    return None


def pycolmap_version() -> str | None:
    """Version of the installed pycolmap, or None."""
    try:
        import pycolmap
    except Exception:  # noqa: BLE001 - a broken install counts as missing
        return None
    return str(getattr(pycolmap, "__version__", "unknown"))
