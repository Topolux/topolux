"""Process a block that does not fit in memory in parts, as one run.

With ``[compute] split = "auto"`` a run first estimates the peak memory of
the whole block from the number and size of the photos
(:func:`topolux.core.memory.estimate_peak`). When that is more than the
memory budget (``[compute] max_memory_gb``, 75 % of the RAM by default),
the run splits the block into overlapping submodels that each fit, runs
them one after another and merges their products. The progress shows three
steps: ``split``, ``submodels`` and ``merge``.

A block that fits runs as before, in one piece: splitting never replaces a
block that could be processed whole.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from pathlib import Path

from topolux.core import memory
from topolux.core.events import Cancelled, Event
from topolux.stages._util import read_json, write_json

log = logging.getLogger(__name__)

STEPS = ("split", "submodels", "merge")
MIN_PART = 50  # fewer photos per part than this align poorly; the budget is then exceeded with a warning
# merged products: key in merge() metrics -> artifact name of a one-piece run
ARTIFACTS = {"dsm": "dsm", "dtm": "dtm", "orthomosaic": "ortho", "cloud": "dense_las"}


@dataclass
class PartPlan:
    images: int
    width: int
    height: int
    estimate: int  # bytes, whole block
    budget: int  # bytes
    per_part: int  # photos per submodel; 0 = run in one piece
    reason: str

    def to_dict(self) -> dict:
        gb = memory.GB
        return {"images": self.images, "image_size": [self.width, self.height],
                "estimate_gb": round(self.estimate / gb, 2), "budget_gb": round(self.budget / gb, 2),
                "per_part": self.per_part, "reason": self.reason}


def _image_size(paths) -> tuple[int, int]:
    from topolux.io.exif import read_image_meta

    for p in paths[:3]:
        try:
            m = read_image_meta(p)
        except Exception:  # noqa: BLE001 - an unreadable photo is reported by the import step
            continue
        if m.width and m.height:
            return m.width, m.height
    return 0, 0


def plan(cfg) -> PartPlan:
    """Decide whether the project runs in one piece or in parts, and how many photos go in each part."""
    from topolux.stages.importer import project_images

    c = cfg.compute
    paths = project_images(cfg)
    n = len(paths)
    w, h = _image_size(paths) if n else (0, 0)
    est = memory.estimate_peak(n, w, h, cfg.dense, cfg.sfm.max_num_features)
    bud = memory.config_budget(cfg)
    if c.split == "off":
        return PartPlan(n, w, h, est, bud, 0, "split is off")
    if c.images_per_submodel:
        if n > c.images_per_submodel:
            return PartPlan(n, w, h, est, bud, c.images_per_submodel, "compute.images_per_submodel")
        return PartPlan(n, w, h, est, bud, 0, "the block has no more photos than compute.images_per_submodel")
    if est <= bud:
        return PartPlan(n, w, h, est, bud, 0, "fits in memory")
    each = memory.per_image_bytes(w, h, cfg.dense, cfg.sfm.max_num_features)
    per = int((bud - memory.BASE_BYTES) / each) if bud > memory.BASE_BYTES else 0
    if per < MIN_PART:
        log.warning("the memory limit of %.1f GB allows only %d photos per part; using %d",
                    bud / memory.GB, max(per, 0), MIN_PART)
        per = MIN_PART
    if per >= n:
        return PartPlan(n, w, h, est, bud, 0, "fits in memory")
    return PartPlan(n, w, h, est, bud, per, "needs more memory than allowed")


class _Relay:
    """Passes the events of an inner run on as progress of one of the three outer steps."""

    def __init__(self, sink, step: str, lo: float = 0.0, hi: float = 1.0, part: int = 0, parts: int = 0):
        self.sink, self.step, self.lo, self.hi = sink, step, lo, hi
        self.part, self.parts = part, parts
        self.base = 0.0  # fraction of the inner run reached by finished stages
        self.titles: dict[str, str] = {}

    def __call__(self, ev: Event) -> None:
        if self.sink is None:
            return
        if ev.kind in ("stage_start", "stage_skip", "stage_done") and ev.fraction is not None:
            self.base = max(self.base, float(ev.fraction))
        if ev.kind not in ("stage_start", "stage_progress", "stage_done", "stage_skip"):
            return
        name = ev.stage or ""
        inner = ev.message if ev.kind == "stage_progress" else ""
        prefix = f"part {self.part} of {self.parts}: " if self.parts else ""
        text = f"{prefix}{name}" + (f": {inner}" if inner else "")
        f = self.lo + (self.hi - self.lo) * min(self.base, 1.0)
        data = {"part_stage": name, "part_message": inner}
        if self.parts:
            data.update(part=self.part, parts=self.parts)
        self.sink(Event("stage_progress", self.step, f, text, data=data))


def _emit(sink, kind: str, stage: str | None = None, fraction: float | None = None, message: str = "",
          **data) -> None:
    if sink is not None:
        sink(Event(kind, stage, fraction, message, data=data))


def run_in_parts(project, part_plan: PartPlan, on_event=None, cancel=None, force=()):
    """Split, run every submodel and merge; returns a :class:`~topolux.core.pipeline.Context`
    whose artifacts are the merged products."""
    import time

    from topolux.core.pipeline import Context
    from topolux.distributed.merge import merge
    from topolux.distributed.split import split
    from topolux.distributed.worker import _dirs, run_one

    cfg = project.config
    workdir = cfg.workdir
    ctx = Context(cfg, workdir, on_event=on_event, cancel=cancel)
    _emit(on_event, "run_start", None, 0.0, "", stages=list(STEPS), parts=part_plan.to_dict())
    timings: dict[str, float] = {}
    step = None
    try:
        step = "split"
        t0 = time.perf_counter()
        _emit(on_event, "stage_start", step, 0.0)
        overlap = cfg.compute.submodel_overlap
        split_dir = split(project, part_plan.per_part, overlap, reuse=True,
                          on_event=_Relay(on_event, step, 0.0, 0.9), cancel=cancel)
        dirs = _dirs(split_dir)
        timings[step] = time.perf_counter() - t0
        _emit(on_event, "stage_done", step, 1 / 3, f"{len(dirs)} parts", seconds=timings[step], parts=len(dirs))

        step = "submodels"
        t0 = time.perf_counter()
        _emit(on_event, "stage_start", step, 1 / 3)
        for k, d in enumerate(dirs):
            if cancel is not None:
                cancel.check()
            relay = _Relay(on_event, step, k / len(dirs), (k + 1) / len(dirs), k + 1, len(dirs))
            if (d / "done.json").exists() and not force:
                relay.base = 1.0
                relay(Event("stage_done", "done", 1.0))
                continue
            run_one(d, cfg.compute.threads, on_event=relay, cancel=cancel, force=force)
        timings[step] = time.perf_counter() - t0
        _emit(on_event, "stage_done", step, 2 / 3, f"{len(dirs)} parts", seconds=timings[step])

        step = "merge"
        t0 = time.perf_counter()
        _emit(on_event, "stage_start", step, 2 / 3)
        metrics = merge(split_dir, threads=max(1, cfg.compute.threads or 4), config=cfg)
        timings[step] = time.perf_counter() - t0
        _emit(on_event, "stage_done", step, 1.0, f"{timings[step]:.1f} s", seconds=timings[step])
    except Cancelled as exc:
        _emit(on_event, "cancelled", step, None, "run cancelled")
        exc.stage = step  # type: ignore[attr-defined]
        raise
    except Exception as exc:
        _emit(on_event, "stage_error", step, None, str(exc), error=type(exc).__name__)
        raise
    merged = split_dir.parent / "merged"
    for key, name in ARTIFACTS.items():
        if key in metrics and Path(metrics[key]["path"]).exists():
            ctx.artifacts[name] = Path(metrics[key]["path"])
    cloud = metrics.get("cloud", {})
    if cloud.get("copc"):
        ctx.artifacts["dense_copc"] = Path(cloud["copc"])
    ctx.metrics["parts"] = {**part_plan.to_dict(), "submodels": len(dirs), "seconds": timings}
    ctx.metrics["merge"] = metrics
    write_json(merged / "parts.json", ctx.metrics["parts"])
    _emit(on_event, "run_done", None, 1.0, "", artifacts={k: str(v) for k, v in ctx.artifacts.items()})
    return ctx


def parts_status(cfg) -> list[dict]:
    """The three steps of a run in parts, as :meth:`topolux.core.pipeline.Pipeline.status` lists stages."""
    split_dir = cfg.workdir / "submodels"
    parts = last_parts(cfg) or {}
    secs = parts.get("seconds", {})
    split_done = (split_dir / "split.json").exists()
    subs_done = False
    if split_done:
        try:
            meta = read_json(split_dir / "split.json")
            subs_done = all((Path(e["dir"]) / "done.json").exists() for e in meta["submodels"])
        except (OSError, KeyError, ValueError):
            split_done = False
    merged = cfg.workdir / "merged" / "parts.json"
    merge_done = subs_done and merged.exists()
    done = {"split": split_done, "submodels": subs_done, "merge": merge_done}
    return [{"stage": s, "done": done[s], "seconds": secs.get(s) if done[s] else None, "enabled": True}
            for s in STEPS]


def merged_outputs(cfg) -> dict[str, Path]:
    """Products of the last run in parts that still exist, by artifact name."""
    merged = cfg.workdir / "merged"
    if not (merged / "parts.json").exists():
        return {}
    files = {"dsm": "dsm.tif", "dtm": "dtm.tif", "ortho": "orthomosaic.tif", "dense_las": "cloud.las",
             "dense_copc": "cloud.copc.laz"}
    return {k: merged / f for k, f in files.items() if (merged / f).exists()}


def last_parts(cfg) -> dict | None:
    """What the last run in parts recorded (``merged/parts.json``), or None."""
    p = cfg.workdir / "merged" / "parts.json"
    return read_json(p) if p.exists() else None


def parts_count(n_images: int, per_part: int) -> int:
    """About how many submodels a block of ``n_images`` gives with ``per_part`` photos each."""
    return max(1, math.ceil(n_images / per_part)) if per_part else 1
