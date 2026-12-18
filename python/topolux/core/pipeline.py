"""Stage graph with caching and resume.

A stage declares the artifacts it needs and the artifacts it produces.
The pipeline orders stages by these declarations, so a new stage plugs in
without touching the others.

Each run of a stage gets a fingerprint: a hash of the stage name and
version, the configuration sections the stage reads, and the fingerprints
of its inputs. When the fingerprint matches the last successful run and the
outputs still exist, the stage is skipped. Editing the DSM resolution thus
reruns only DSM, ortho and report, not SfM.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import shutil
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Protocol, runtime_checkable

from topolux.core import memory
from topolux.core.config import Config
from topolux.core.events import (
    Cancelled,
    CancelToken,
    Event,
    EventSink,
    reset_progress_hook,
    set_progress_hook,
)
from topolux.core.files import disk_bytes, format_bytes, replace_file
from topolux.core.outputs import mark_output
from topolux.core.registry import STAGES

log = logging.getLogger("topolux")

MANIFEST = "manifest.json"


@runtime_checkable
class Stage(Protocol):
    name: str
    version: str
    requires: tuple[str, ...]
    provides: tuple[str, ...]
    config_sections: tuple[str, ...]

    def enabled(self, cfg: Config) -> bool: ...

    def run(self, ctx: "Context") -> dict[str, Path]: ...


class BaseStage:
    """Convenience base class; subclasses set the class attributes."""

    name = "base"
    version = "1"
    requires: tuple[str, ...] = ()
    provides: tuple[str, ...] = ()
    optional_requires: tuple[str, ...] = ()
    config_sections: tuple[str, ...] = ()
    # folders in the stage's folder that hold working files only (no artifact points into them); they
    # are removed once the stage is done unless [compute] keep_work, and kept after a failure or a
    # cancel, so that a rerun resumes from them
    scratch: tuple[str, ...] = ()

    def enabled(self, cfg: Config) -> bool:
        return True

    def input_signature(self, cfg: Config):
        """Extra data that invalidates the cache, e.g. sizes and times of input files."""
        return None

    def check(self, cfg: Config) -> list[str]:
        """Problems with the stage's input files, found before a run starts (a missing or unreadable
        file); a run with any stops at once instead of failing after hours of work. Must be quick."""
        return []

    def run(self, ctx: "Context") -> dict[str, Path]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class Context:
    config: Config
    workdir: Path
    artifacts: dict[str, Path] = field(default_factory=dict)
    metrics: dict[str, dict] = field(default_factory=dict)
    on_event: EventSink | None = None
    cancel: CancelToken | None = None
    stage: str | None = None  # stage now running
    _last_progress: float = 0.0

    def emit(self, kind: str, stage: str | None = None, fraction: float | None = None, message: str = "",
             **data) -> None:
        if self.on_event is not None:
            self.on_event(Event(kind, stage, fraction, message, data=data))

    def progress(self, fraction: float | None = None, message: str = "") -> None:
        """Report progress of the running stage and stop here if the run was cancelled.

        Calls are cheap; events are sent at most ten times a second unless
        the message changes or the stage finishes.
        """
        if self.cancel is not None:
            self.cancel.check()
        if self.on_event is None:
            return
        now = time.monotonic()
        if fraction is not None and fraction < 1.0 and not message and now - self._last_progress < 0.1:
            return
        self._last_progress = now
        f = None if fraction is None else min(max(float(fraction), 0.0), 1.0)
        self.emit("stage_progress", self.stage, f, message)

    def check_cancelled(self) -> None:
        if self.cancel is not None:
            self.cancel.check()

    @property
    def threads(self) -> int:
        return self.config.compute.threads or os.cpu_count() or 1

    def stage_dir(self, stage: str) -> Path:
        d = self.workdir / stage
        d.mkdir(parents=True, exist_ok=True)
        mark_output(self.workdir)
        return d

    def artifact(self, name: str) -> Path:
        try:
            return self.artifacts[name]
        except KeyError:
            raise RuntimeError(f"artifact {name!r} is not available; run the stage that provides it") from None

    def has(self, name: str) -> bool:
        return name in self.artifacts and Path(self.artifacts[name]).exists()


class PipelineError(RuntimeError):
    pass


class InputError(PipelineError):
    """Input files that a run cannot use, found before it starts; ``problems`` lists them."""

    def __init__(self, problems: list[str]):
        self.problems = list(problems)
        lines = "\n".join(f"- {p}" for p in self.problems)
        super().__init__(f"the run cannot start, {len(self.problems)} input problem(s):\n{lines}")


def _stage_obj(name_or_cls):
    obj = STAGES.get(name_or_cls) if isinstance(name_or_cls, str) else name_or_cls
    return obj() if isinstance(obj, type) else obj


class Pipeline:
    def __init__(self, config: Config, stages: list | None = None):
        from topolux import stages as _builtin  # noqa: F401  (registers built-in stages)

        self.config = config
        self.workdir = config.workdir
        names = stages if stages is not None else STAGES.names()
        self.stages = {s.name: s for s in (_stage_obj(n) for n in names)}
        self._producer = {}
        for s in self.stages.values():
            for a in s.provides:
                if a in self._producer:
                    raise PipelineError(f"artifact {a!r} provided by both {self._producer[a]} and {s.name}")
                self._producer[a] = s.name
        self.order = self._toposort()

    # -- graph -----------------------------------------------------------
    def _deps(self, stage) -> list[str]:
        deps = []
        for a in tuple(stage.requires) + tuple(getattr(stage, "optional_requires", ())):
            p = self._producer.get(a)
            if p is None:
                if a in stage.requires:
                    raise PipelineError(f"stage {stage.name} needs {a!r}, which no stage provides")
                continue
            deps.append(p)
        return deps

    def _toposort(self) -> list[str]:
        order, state = [], {}

        def visit(n):
            if state.get(n) == 1:
                raise PipelineError(f"dependency cycle at stage {n}")
            if state.get(n) == 2:
                return
            state[n] = 1
            for d in sorted(self._deps(self.stages[n])):
                visit(d)
            state[n] = 2
            order.append(n)

        for n in sorted(self.stages):
            visit(n)
        return order

    def upstream(self, names) -> list[str]:
        need = set()

        def add(n):
            if n in need:
                return
            need.add(n)
            for d in self._deps(self.stages[n]):
                add(d)

        for n in names:
            if n not in self.stages:
                raise PipelineError(f"unknown stage {n!r}; stages: {', '.join(self.order)}")
            add(n)
        return [n for n in self.order if n in need]

    def _drop_scratch(self, stage) -> None:
        """Remove the working files of a finished stage (``stage.scratch``) unless ``[compute] keep_work``."""
        if getattr(self.config.compute, "keep_work", False):
            return
        for name in getattr(stage, "scratch", ()):
            d = self.workdir / stage.name / name
            if not d.is_dir():
                continue
            size = disk_bytes(d)
            shutil.rmtree(d, ignore_errors=True)
            log.info("[%s] working files removed (%s)", stage.name, format_bytes(size))

    # -- manifest --------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.workdir / MANIFEST

    def load_manifest(self) -> dict:
        try:
            return json.loads(self.manifest_path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return {"stages": {}}

    def _save_manifest(self, m: dict) -> None:
        mark_output(self.workdir)
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=1))
        replace_file(tmp, self.manifest_path)

    def fingerprint(self, stage, input_fps: dict[str, str]) -> str:
        payload = {
            "stage": stage.name,
            "version": stage.version,
            "config": {s: self.config.section(s) for s in stage.config_sections},
            "inputs": input_fps,
            "enabled": stage.enabled(self.config),
        }
        extra = getattr(stage, "input_signature", None)
        if extra is not None:
            payload["extra"] = extra(self.config)
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]

    def current(self, name: str) -> dict[str, Path] | None:
        """The artifacts of stage ``name`` when it and every stage before it are done and up to date
        (a run would skip them all), else None; runs nothing."""
        done = self.load_manifest()["stages"]
        fps: dict[str, str] = {}
        for n in self.upstream([name]):
            stage = self.stages[n]
            if not stage.enabled(self.config):
                if n == name:
                    return None
                continue
            reqs = tuple(stage.requires) + tuple(getattr(stage, "optional_requires", ()))
            fp = self.fingerprint(stage, {a: fps[a] for a in reqs if a in fps})
            prev = done.get(n)
            if not prev or prev.get("fingerprint") != fp or not all(
                    Path(q).exists() for q in prev.get("artifacts", {}).values()):
                return None
            for a in prev.get("artifacts", {}):
                fps[a] = fp
        return {a: Path(v) for a, v in done[name].get("artifacts", {}).items()}

    # -- run -------------------------------------------------------------
    def check_inputs(self, names=None) -> list[str]:
        """Problems with the input files of the enabled stages in ``names`` (default: all), each as
        ``"stage: message"``; checked at the start of every run, before any stage runs."""
        out = []
        for n in names if names is not None else self.order:
            stage = self.stages[n]
            if not stage.enabled(self.config):
                continue
            check = getattr(stage, "check", None)
            try:
                found = check(self.config) if check is not None else []
            except Exception as exc:  # noqa: BLE001 - a failing check is itself a problem to show
                found = [str(exc)]
            out += [f"{n}: {p}" for p in found or ()]
        return out

    def status(self) -> list[dict]:
        m = self.load_manifest()["stages"]
        return [
            {"stage": n, "done": n in m, "seconds": m.get(n, {}).get("seconds"),
             "enabled": self.stages[n].enabled(self.config)}
            for n in self.order
        ]

    def run(self, targets=None, force=(), until: str | None = None, on_event: EventSink | None = None,
            cancel: CancelToken | None = None) -> Context:
        """Run ``targets`` (default: all) and what they depend on.

        ``on_event`` gets :class:`~topolux.core.events.Event` objects;
        ``cancel`` stops the run at the next progress point with
        :class:`~topolux.core.events.Cancelled`.
        """
        if until:
            targets = [until]
        names = self.upstream(targets) if targets else list(self.order)
        problems = self.check_inputs(names)
        if problems:
            raise InputError(problems)
        force = set(force or ())
        if "all" in force:
            force = set(names)
        manifest = self.load_manifest()
        ctx = Context(self.config, self.workdir, on_event=on_event, cancel=cancel)
        fps: dict[str, str] = {}  # artifact -> fingerprint
        ctx.emit("run_start", None, 0.0, "", stages=names)
        try:
            self._run_stages(ctx, names, force, manifest, fps)
        except Cancelled as exc:
            ctx.emit("cancelled", getattr(exc, "stage", None), None, "run cancelled")
            raise
        manifest["timings"] = {k: v.get("seconds") for k, v in manifest["stages"].items()}
        self._save_manifest(manifest)
        ctx.emit("run_done", None, 1.0, "", artifacts={k: str(v) for k, v in ctx.artifacts.items()})
        return ctx

    def _run_stages(self, ctx: Context, names, force, manifest, fps) -> None:
        """Run ``names`` in dependency order.

        Stages whose inputs are ready run side by side, up to
        ``compute.parallel_stages`` at once (for example mesh, orthomosaic and
        ground filter after the DSM). The decisions to skip or run, the
        manifest and the artifacts are all handled here, in the calling
        thread; worker threads only run :meth:`Stage.run`.
        """
        done = manifest["stages"]
        total = len(names)
        workers = max(1, int(getattr(self.config.compute, "parallel_stages", 1) or 1))
        deps = {n: [d for d in self._deps(self.stages[n]) if d in names] for n in names}
        left = list(names)  # not started, in order
        finished: set[str] = set()
        running: dict = {}  # future -> (name, fingerprint, start time)
        errors: list[BaseException] = []

        def ready(n):
            return all(d in finished for d in deps[n])

        def record(n, arts, fp):
            ctx.artifacts.update(arts)
            for a in arts:
                fps[a] = fp
            finished.add(n)

        def start_ready(ex):
            """Settle every ready stage that needs no work and start the others; True if any moved."""
            moved = False
            for n in list(left):
                if errors or len(running) >= workers:
                    break
                if not ready(n):
                    continue
                left.remove(n)
                moved = True
                stage = self.stages[n]
                reqs = tuple(stage.requires) + tuple(getattr(stage, "optional_requires", ()))
                input_fps = {a: fps[a] for a in reqs if a in fps}
                fp = self.fingerprint(stage, input_fps)
                prev = done.get(n)
                outputs_ok = prev is not None and all(Path(q).exists() for q in prev.get("artifacts", {}).values())
                k = len(finished)
                if not stage.enabled(self.config):
                    log.info("[%s] disabled", n)
                    done.pop(n, None)
                    ctx.emit("stage_skip", n, k / total, "disabled")
                    record(n, {}, fp)
                    continue
                if n not in force and prev and prev.get("fingerprint") == fp and outputs_ok:
                    log.info("[%s] up to date, skipped", n)
                    self._drop_scratch(stage)
                    ctx.metrics[n] = prev.get("metrics", {})
                    ctx.emit("stage_skip", n, k / total, "up to date")
                    record(n, {a: Path(v) for a, v in prev["artifacts"].items()}, fp)
                    continue
                try:
                    ctx.check_cancelled()
                except Cancelled as exc:
                    exc.stage = n
                    errors.append(exc)
                    break
                log.info("[%s] running", n)
                ctx.emit("stage_start", n, k / total)
                sub = replace(ctx, stage=n, _last_progress=0.0)
                share = memory.config_budget(self.config) // workers  # stages side by side share the budget
                running[ex.submit(self._run_one, stage, sub, share)] = (n, fp, time.perf_counter())
            return moved

        def collect(fut):
            n, fp, t0 = running.pop(fut)
            stage = self.stages[n]
            try:
                arts = fut.result() or {}
            except Cancelled as exc:
                done.pop(n, None)
                self._save_manifest(manifest)
                exc.stage = n
                errors.append(exc)
                return
            except Exception as exc:  # noqa: BLE001 - re-raised after the running stages stop
                done.pop(n, None)
                self._save_manifest(manifest)
                ctx.emit("stage_error", n, None, str(exc), error=type(exc).__name__)
                errors.append(exc)
                return
            dt = time.perf_counter() - t0
            missing = set(stage.provides) - set(arts)
            if missing:
                errors.append(PipelineError(f"stage {n} did not produce {sorted(missing)}"))
                return
            done[n] = {
                "fingerprint": fp,
                "artifacts": {k: str(v) for k, v in arts.items()},
                "seconds": round(dt, 3),
                "metrics": ctx.metrics.get(n, {}),
                "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            self._save_manifest(manifest)
            log.info("[%s] done in %.2f s", n, dt)
            self._drop_scratch(stage)
            record(n, arts, fp)
            ctx.emit("stage_done", n, len(finished) / total, f"{dt:.1f} s", seconds=dt,
                     metrics=ctx.metrics.get(n, {}))

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage") as ex:
            while True:
                while start_ready(ex):
                    pass
                if not running:
                    break
                finished_now, _ = wait(list(running), return_when=FIRST_COMPLETED)
                for fut in finished_now:
                    collect(fut)
        if errors:
            raise errors[0]

    @staticmethod
    def _run_one(stage, ctx: Context, budget: int | None = None) -> dict:
        """Run one stage in a worker thread, with its progress reports going to ``ctx``.

        The stage gets ``budget`` bytes (its share of ``[compute] max_memory_gb`` while other stages run
        beside it) and runs again in smaller pieces when it still runs out of memory
        (:func:`topolux.core.memory.retry_smaller`).
        """
        hook = set_progress_hook(ctx.progress)
        try:
            return memory.retry_smaller(lambda: stage.run(ctx), f"The {stage.name} step", budget)
        except memory.OutOfMemory as exc:
            raise PipelineError(str(exc)) from exc
        finally:
            reset_progress_hook(hook)
            memory.release()
