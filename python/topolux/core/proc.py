"""Start helper programs (COLMAP, nvidia-smi, GNSS solvers) without a console window.

On Windows a console program started from the desktop window opens a console
window of its own, which flashes up for every step. Every subprocess in
Topolux goes through :func:`run` or :func:`popen`, which start it hidden on
Windows and change nothing elsewhere.
"""

from __future__ import annotations

import subprocess
import sys
from typing import Any

CREATE_NO_WINDOW = 0x08000000  # subprocess.CREATE_NO_WINDOW, defined only on Windows
SW_HIDE = 0


def hidden_window(platform: str | None = None) -> dict[str, Any]:
    """Keyword arguments for :mod:`subprocess` that keep a console window from opening."""
    if (platform or sys.platform) != "win32":
        return {}
    kw: dict[str, Any] = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", CREATE_NO_WINDOW)}
    startupinfo = getattr(subprocess, "STARTUPINFO", None)
    if startupinfo is not None:
        si = startupinfo()
        si.dwFlags |= getattr(subprocess, "STARTF_USESHOWWINDOW", 1)
        si.wShowWindow = SW_HIDE
        kw["startupinfo"] = si
    return kw


def _merge(kw: dict[str, Any]) -> dict[str, Any]:
    hidden = hidden_window()
    if "creationflags" in hidden and "creationflags" in kw:
        kw = {**kw, "creationflags": kw["creationflags"] | hidden.pop("creationflags")}
    return {**hidden, **kw}


def run(args, **kw) -> subprocess.CompletedProcess:
    """:func:`subprocess.run` without a console window on Windows."""
    return subprocess.run(args, **_merge(kw))


def popen(args, **kw) -> subprocess.Popen:
    """:class:`subprocess.Popen` without a console window on Windows."""
    return subprocess.Popen(args, **_merge(kw))
