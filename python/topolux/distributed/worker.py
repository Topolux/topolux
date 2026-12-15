"""Run submodels: each one claimed by one worker, so several machines can share the work.

A worker claims a submodel by creating its ``.lock`` folder (an atomic
operation, also on network file systems), runs the project and leaves
``done.json`` or ``failed.json``. Start ``topolux worker`` on as many
machines as share the project folder, or :func:`run_submodels` for local
processes.
"""

from __future__ import annotations

import json
import logging
import multiprocessing
import os
import shutil
import socket
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from topolux.stages._util import read_json, write_json

log = logging.getLogger(__name__)


def _dirs(split_dir: Path) -> list[Path]:
    meta = read_json(Path(split_dir) / "split.json")
    return [Path(e["dir"]) for e in meta["submodels"]]


def status(split_dir) -> dict[str, dict]:
    out = {}
    for d in _dirs(split_dir):
        if (d / "done.json").exists():
            out[d.name] = {"state": "done", **read_json(d / "done.json")}
        elif (d / ".lock").exists():
            info = d / ".lock" / "owner.json"
            out[d.name] = {"state": "running", **(read_json(info) if info.exists() else {})}
        elif (d / "failed.json").exists():
            out[d.name] = {"state": "failed", **read_json(d / "failed.json")}
        else:
            out[d.name] = {"state": "pending"}
    return out


def _claim(d: Path, retry_failed: bool) -> bool:
    if (d / "done.json").exists() or ((d / "failed.json").exists() and not retry_failed):
        return False
    try:
        (d / ".lock").mkdir()
    except FileExistsError:
        return False
    write_json(d / ".lock" / "owner.json", {"host": socket.gethostname(), "pid": os.getpid(), "since": time.time()})
    return True


def run_one(d: Path, threads: int = 0, on_event=None, cancel=None, force=()):
    """Run the submodel in ``d`` and leave ``done.json`` (or ``failed.json`` and re-raise); returns the context."""
    from topolux.api import Project
    from topolux.core.events import Cancelled

    t0 = time.time()
    try:
        project = Project(d / "topolux.toml")
        if threads:
            project.config.compute.threads = threads
        log.info("submodel %s: running", d.name)
        ctx = project.run(force=force, on_event=on_event, cancel=cancel)
    except Cancelled:
        raise
    except Exception as exc:
        log.error("submodel %s failed: %s", d.name, exc)
        write_json(d / "failed.json", {"host": socket.gethostname(), "error": str(exc),
                                       "trace": traceback.format_exc()[-4000:]})
        raise
    summary = {k: ctx.metrics.get(k, {}) for k in ("adjust", "dsm", "ortho") if k in ctx.metrics}
    write_json(d / "done.json", {"host": socket.gethostname(), "seconds": time.time() - t0,
                                 "metrics": json.loads(json.dumps(summary, default=str))})
    (d / "failed.json").unlink(missing_ok=True)
    return ctx


def work(split_dir, threads: int = 0, retry_failed: bool = False, unlock: bool = False) -> list[str]:
    """Process unclaimed submodels until none is left; returns the names this worker finished."""
    dirs = _dirs(split_dir)
    if unlock:
        for d in dirs:
            shutil.rmtree(d / ".lock", ignore_errors=True)
    finished = []
    for d in dirs:
        if not _claim(d, retry_failed):
            continue
        try:
            run_one(d, threads)
            finished.append(d.name)
        except Exception:  # noqa: BLE001 - logged and written to failed.json; the worker goes on
            pass
        finally:
            shutil.rmtree(d / ".lock", ignore_errors=True)
    return finished


def run_submodels(split_dir, workers: int = 1, threads: int = 0, retry_failed: bool = False) -> dict[str, dict]:
    """Run every submodel with ``workers`` local processes; returns :func:`status`."""
    if workers <= 1:
        work(split_dir, threads, retry_failed)
    else:
        per = threads or max(1, (os.cpu_count() or 1) // workers)
        # spawn, not fork: a forked child of a process that has used OpenMP can hang
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:
            for f in [ex.submit(work, str(split_dir), per, retry_failed) for _ in range(workers)]:
                f.result()
    return status(split_dir)
