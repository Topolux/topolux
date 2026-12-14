"""Run an external GNSS program as a separate process.

Solvers under copyleft licenses (PRIDE PPP-AR is GPL-3.0) are never linked
into Topolux; they run through this helper, which logs their output and
stops them when the pipeline run is cancelled.
"""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

from topolux.core import proc as procs
from topolux.core.events import report_progress

RunFn = Callable[[list[str], Path], int]


class GnssError(RuntimeError):
    pass


def find_executable(exe: str, hint: str) -> str:
    path = shutil.which(exe) or (exe if Path(exe).exists() else None)
    if path is None:
        raise GnssError(f"{exe!r} not found; {hint}")
    return path


def run_process(args: Sequence[str], cwd: Path, log_path: Path | None = None,
                env: dict[str, str] | None = None) -> int:
    """Run ``args`` in ``cwd``; output goes to ``log_path``. Returns the exit code."""
    cwd.mkdir(parents=True, exist_ok=True)
    log_fh = open(log_path, "a") if log_path else subprocess.DEVNULL
    try:
        if log_path:
            log_fh.write("\n$ " + " ".join(map(str, args)) + "\n")
            log_fh.flush()
        proc = procs.popen(list(map(str, args)), cwd=cwd, stdout=log_fh, stderr=subprocess.STDOUT,
                            env=env)
        try:
            while True:
                try:
                    return proc.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    report_progress(None)  # raises Cancelled after a cancel request
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    finally:
        if log_path:
            log_fh.close()
