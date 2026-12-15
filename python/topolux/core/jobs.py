"""Run a project in a background thread with progress and cancel.

Used by the desktop GUI and handy in notebooks::

    job = Job(project).start()
    for ev in job.events():        # blocks until the run ends
        print(ev.kind, ev.stage, ev.fraction)
    job.result()                   # Context, or raises the run's error
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Iterator

from topolux.core.events import Cancelled, CancelToken, Event, EventLog, fanout

log = logging.getLogger(__name__)

STATES = ("ready", "running", "done", "failed", "cancelled")


class Job:
    def __init__(self, project, targets=None, force=(), until: str | None = None, on_event=None,
                 event_log: bool = True, pause: bool = True):
        self.project = project
        self.targets, self.force, self.until = targets, force, until
        self.pause = pause
        self.cancel_token = CancelToken()
        self.state = "ready"
        self.error: BaseException | None = None
        self.stage_fraction: dict[str, float] = {}
        self.current_stage: str | None = None
        self._ctx = None
        self._queue: queue.Queue[Event | None] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._on_event = on_event
        self._log = EventLog(project.config.workdir / "events.jsonl") if event_log else None

    # -- control ----------------------------------------------------------
    def start(self) -> Job:
        if self._thread is not None:
            raise RuntimeError("job already started")
        self.state = "running"
        self._thread = threading.Thread(target=self._main, name="topolux-job", daemon=True)
        self._thread.start()
        return self

    def cancel(self) -> None:
        """Ask the run to stop; it stops at the next progress point of the running stage."""
        self.cancel_token.cancel()

    def wait(self, timeout: float | None = None) -> bool:
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    @property
    def running(self) -> bool:
        return self.state == "running"

    def result(self):
        self.wait()
        if self.error is not None:
            raise self.error
        return self._ctx

    # -- events -----------------------------------------------------------
    def events(self, timeout: float | None = None) -> Iterator[Event]:
        """Yield events until the run ends (``timeout`` per event, None = wait)."""
        while True:
            try:
                ev = self._queue.get(timeout=timeout)
            except queue.Empty:
                return
            if ev is None:
                return
            yield ev

    def poll(self) -> list[Event]:
        """Events that arrived since the last call, without waiting."""
        out = []
        while True:
            try:
                ev = self._queue.get_nowait()
            except queue.Empty:
                return out
            if ev is not None:
                out.append(ev)

    def _record(self, ev: Event) -> None:
        if ev.stage is not None:
            if ev.kind == "stage_start":  # fraction of start/skip/done events is the run's, not the stage's
                self.current_stage = ev.stage
                self.stage_fraction[ev.stage] = 0.0
            elif ev.kind == "stage_progress":
                self.current_stage = ev.stage
                if ev.fraction is not None:
                    self.stage_fraction[ev.stage] = ev.fraction
            elif ev.kind in ("stage_done", "stage_skip"):
                self.stage_fraction[ev.stage] = 1.0
        self._queue.put(ev)

    def _main(self) -> None:
        sink = fanout(self._record, self._log, self._on_event)
        try:
            self._ctx = self.project.run(self.targets, self.force, self.until, on_event=sink,
                                         cancel=self.cancel_token, pause=self.pause)
            self.state = "done"
        except Cancelled as exc:
            self.error = exc
            self.state = "cancelled"
        except BaseException as exc:  # noqa: BLE001 - reported to the caller through result()
            log.exception("run failed")
            self.error = exc
            self.state = "failed"
        finally:
            self._queue.put(None)
