"""Progress events and cooperative cancellation.

The pipeline reports what it does as :class:`Event` objects to a callback,
so the CLI, the GUI and other front ends show progress the same way. Stages
call ``ctx.progress(fraction, message)`` inside their loops; that call also
raises :class:`Cancelled` once a cancel was requested, so a stage stops at
the next safe point and leaves no half-written outputs registered.
"""

from __future__ import annotations

import contextvars
import json
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

KINDS = ("run_start", "stage_start", "stage_skip", "stage_progress", "stage_done", "stage_error", "run_done",
         "cancelled", "log")


class Cancelled(Exception):
    """Raised inside a run after :meth:`CancelToken.cancel`."""


@dataclass
class Event:
    kind: str
    stage: str | None = None
    fraction: float | None = None  # 0..1 within the stage, or within the run for run events
    message: str = ""
    time: float = field(default_factory=time.time)
    data: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(asdict(self), default=str)


class CancelToken:
    def __init__(self):
        self._flag = threading.Event()

    def cancel(self) -> None:
        self._flag.set()

    @property
    def cancelled(self) -> bool:
        return self._flag.is_set()

    def check(self) -> None:
        if self._flag.is_set():
            raise Cancelled("run cancelled")


EventSink = Callable[[Event], None]


class EventLog:
    """Appends events as JSON lines, e.g. to ``<workdir>/events.jsonl``."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()

    def __call__(self, ev: Event) -> None:
        if ev.kind == "stage_progress":
            return  # too many; the file keeps the milestones
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(ev.to_json() + "\n")


def fanout(*sinks: EventSink | None) -> EventSink:
    live = [s for s in sinks if s is not None]

    def emit(ev: Event) -> None:
        for s in live:
            s(ev)

    return emit


_progress: contextvars.ContextVar[Callable[..., None] | None] = contextvars.ContextVar("topolux_progress",
                                                                                     default=None)


def report_progress(fraction: float | None = None, message: str = "") -> None:
    """Progress from code that has no pipeline context (engines, raster builders).

    Calls the running stage's ``ctx.progress`` when there is one and does
    nothing otherwise; raises :class:`Cancelled` after a cancel request.
    """
    hook = _progress.get()
    if hook is not None:
        hook(fraction, message)


def progress_hook():
    """The hook :func:`report_progress` calls now (None outside a running stage)."""
    return _progress.get()


def set_progress_hook(hook):
    """Install ``hook`` for :func:`report_progress`; returns a token for :func:`reset_progress_hook`."""
    return _progress.set(hook)


def reset_progress_hook(token) -> None:
    _progress.reset(token)
