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
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from topolux.core.config import Config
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

    def enabled(self, cfg: Config) -> bool:
        return True

    def input_signature(self, cfg: Config):
        """Extra data that invalidates the cache, e.g. sizes and times of input files."""
        return None

    def run(self, ctx: "Context") -> dict[str, Path]:  # pragma: no cover - interface
        raise NotImplementedError


@dataclass
class Context:
    config: Config
    workdir: Path
    artifacts: dict[str, Path] = field(default_factory=dict)
    metrics: dict[str, dict] = field(default_factory=dict)

    @property
    def threads(self) -> int:
        return self.config.compute.threads or os.cpu_count() or 1

    def stage_dir(self, stage: str) -> Path:
        d = self.workdir / stage
        d.mkdir(parents=True, exist_ok=True)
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
        self.workdir.mkdir(parents=True, exist_ok=True)
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(m, indent=1))
        tmp.replace(self.manifest_path)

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

    # -- run -------------------------------------------------------------
    def status(self) -> list[dict]:
        m = self.load_manifest()["stages"]
        return [
            {"stage": n, "done": n in m, "seconds": m.get(n, {}).get("seconds"),
             "enabled": self.stages[n].enabled(self.config)}
            for n in self.order
        ]

    def run(self, targets=None, force=(), until: str | None = None) -> Context:
        """Run ``targets`` (default: all) and what they depend on."""
        if until:
            targets = [until]
        names = self.upstream(targets) if targets else list(self.order)
        force = set(force or ())
        if "all" in force:
            force = set(names)
        manifest = self.load_manifest()
        done = manifest["stages"]
        ctx = Context(self.config, self.workdir)
        fps: dict[str, str] = {}  # artifact -> fingerprint
        for n in names:
            stage = self.stages[n]
            reqs = tuple(stage.requires) + tuple(getattr(stage, "optional_requires", ()))
            input_fps = {a: fps[a] for a in reqs if a in fps}
            fp = self.fingerprint(stage, input_fps)
            prev = done.get(n)
            outputs_ok = prev is not None and all(Path(p).exists() for p in prev.get("artifacts", {}).values())
            if not stage.enabled(self.config):
                log.info("[%s] disabled", n)
                done.pop(n, None)
                continue
            if n not in force and prev and prev.get("fingerprint") == fp and outputs_ok:
                log.info("[%s] up to date, skipped", n)
                arts = {k: Path(v) for k, v in prev["artifacts"].items()}
                ctx.metrics[n] = prev.get("metrics", {})
            else:
                log.info("[%s] running", n)
                t0 = time.perf_counter()
                arts = stage.run(ctx) or {}
                dt = time.perf_counter() - t0
                missing = set(stage.provides) - set(arts)
                if missing:
                    raise PipelineError(f"stage {n} did not produce {sorted(missing)}")
                done[n] = {
                    "fingerprint": fp,
                    "artifacts": {k: str(v) for k, v in arts.items()},
                    "seconds": round(dt, 3),
                    "metrics": ctx.metrics.get(n, {}),
                    "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                self._save_manifest(manifest)
                log.info("[%s] done in %.2f s", n, dt)
            ctx.artifacts.update(arts)
            for a in arts:
                fps[a] = fp
        manifest["timings"] = {k: v.get("seconds") for k, v in done.items()}
        self._save_manifest(manifest)
        return ctx
