"""Process a block that does not fit in memory in parts, as one run.

With ``[compute] split = "auto"`` a run first estimates the peak memory of
the whole block from the number and size of the photos
(:func:`topolux.core.memory.estimate_peak`). When that is more than the
memory budget (``[compute] max_memory_gb``, 75 % of the RAM by default),
the run splits the block into overlapping submodels that each fit, runs
them one after another and merges their products.

The whole block is aligned, georeferenced and adjusted first, as one block and
on all control and check points together (``orient``); the submodels take
their orientation from it and start at the dense cloud. The dense cloud is
what usually needs the memory; when even the alignment of the whole block
does not fit, the SfM step aligns it in overlapping parts and joins them into
one model before the georeferencing (:mod:`topolux.sfm.parts`), so the
adjustment and the accuracy still cover the whole block. After the merge, one
quality report of the project is written in the usual place (``report``).

The progress shows the steps ``orient``, ``split``, ``submodels``, ``merge``
and ``report``.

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

STEPS = ("orient", "split", "submodels", "merge", "report")
WHOLE_ONLY = ("orient", "report")  # steps of a run whose whole block is oriented in one piece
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
    alignment: int = 0  # bytes, alignment of the whole block at once
    # the whole block is aligned (at once, or in parts joined into one model) and adjusted as one block
    # before the split; always so since the alignment itself is done in parts when it does not fit
    orient_whole: bool = False

    def to_dict(self) -> dict:
        gb = memory.GB
        return {"images": self.images, "image_size": [self.width, self.height],
                "estimate_gb": round(self.estimate / gb, 2), "budget_gb": round(self.budget / gb, 2),
                "alignment_gb": round(self.alignment / gb, 2), "per_part": self.per_part, "reason": self.reason,
                "orient_whole": self.orient_whole}

    @property
    def steps(self) -> tuple[str, ...]:
        return STEPS if self.orient_whole else tuple(s for s in STEPS if s not in WHOLE_ONLY)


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
    """Decide whether the project runs in one piece or in parts and how many photos go in each part."""
    out = _plan(cfg)
    if out.per_part:
        out.alignment = memory.alignment_peak(out.images, out.width, out.height, cfg.sfm.max_num_features,
                                              cfg.sfm.max_image_size)
        out.orient_whole = True
    return out


def _plan(cfg) -> PartPlan:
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
    """Orient the whole block, split, run every submodel, merge and write the project report;
    returns a :class:`~topolux.core.pipeline.Context` whose artifacts are the merged products."""
    import time

    from topolux.core.pipeline import Context
    from topolux.distributed.merge import merge
    from topolux.distributed.split import split
    from topolux.distributed.worker import _dirs, run_one

    cfg = project.config
    workdir = cfg.workdir
    ctx = Context(cfg, workdir, on_event=on_event, cancel=cancel)
    steps = part_plan.steps
    _emit(on_event, "run_start", None, 0.0, "", stages=list(steps), parts=part_plan.to_dict())
    timings: dict[str, float] = {}
    step = None
    whole = None  # context of the whole block, oriented as one block
    report = None

    def span(name: str) -> tuple[float, float]:
        k = steps.index(name)
        return k / len(steps), (k + 1) / len(steps)

    def begin(name: str) -> float:
        _emit(on_event, "stage_start", name, span(name)[0])
        return time.perf_counter()

    def finish(name: str, t0: float, message: str = "", **data) -> None:
        timings[name] = time.perf_counter() - t0
        _emit(on_event, "stage_done", name, span(name)[1], message or f"{timings[name]:.1f} s",
              seconds=timings[name], **data)

    try:
        step = "orient"
        t0 = begin(step)
        per = cfg.sfm.images_per_part
        if (per and part_plan.images > per) or (not per and part_plan.alignment > part_plan.budget):
            log.info("the whole block of %d photos is aligned in overlapping parts joined into one model "
                     "(at once it would need about %.1f GB, %.1f GB allowed), then georeferenced and adjusted "
                     "as one block; the parts start at the dense cloud", part_plan.images,
                     part_plan.alignment / memory.GB, part_plan.budget / memory.GB)
        else:
            log.info("the whole block of %d photos is aligned, georeferenced and adjusted in one piece "
                     "(about %.1f GB); the parts start at the dense cloud",
                     part_plan.images, part_plan.alignment / memory.GB)
        whole = project.pipeline.run(until="adjust", force=force, on_event=_Relay(on_event, step, *span(step)),
                                     cancel=cancel)
        oriented = whole.artifacts.get("oriented")
        finish(step, t0)

        step = "split"
        t0 = begin(step)
        overlap = cfg.compute.submodel_overlap
        lo, hi = span(step)
        split_dir = split(project, part_plan.per_part, overlap, reuse=True, oriented=oriented,
                          on_event=_Relay(on_event, step, lo, lo + 0.9 * (hi - lo)), cancel=cancel)
        dirs = _dirs(split_dir)
        finish(step, t0, f"{len(dirs)} parts", parts=len(dirs))

        step = "submodels"
        t0 = begin(step)
        lo, hi = span(step)
        for k, d in enumerate(dirs):
            if cancel is not None:
                cancel.check()
            relay = _Relay(on_event, step, lo + (hi - lo) * k / len(dirs), lo + (hi - lo) * (k + 1) / len(dirs),
                           k + 1, len(dirs))
            if (d / "done.json").exists() and not force:
                relay.base = 1.0
                relay(Event("stage_done", "done", 1.0))
                continue
            run_one(d, cfg.compute.threads, on_event=relay, cancel=cancel, force=force)
        finish(step, t0, f"{len(dirs)} parts")

        step = "merge"
        t0 = begin(step)
        metrics = merge(split_dir, threads=max(1, cfg.compute.threads or 4), config=cfg)
        finish(step, t0)

        step = "report"
        t0 = begin(step)
        if cfg.report.enabled:
            report = _project_report(whole, metrics, part_plan, len(dirs))
        finish(step, t0)
    except Cancelled as exc:
        _emit(on_event, "cancelled", step, None, "run cancelled")
        exc.stage = step  # type: ignore[attr-defined]
        raise
    except Exception as exc:
        _emit(on_event, "stage_error", step, None, str(exc), error=type(exc).__name__)
        raise
    merged = split_dir.parent / "merged"
    ctx.artifacts.update(whole.artifacts)
    ctx.metrics.update(whole.metrics)
    ctx.artifacts.update(_merged_artifacts(metrics))
    if report is not None:
        ctx.artifacts["report"] = report
    ctx.metrics["parts"] = {**part_plan.to_dict(), "submodels": len(dirs), "seconds": timings,
                            "report": str(report) if report is not None else None}
    ctx.metrics["merge"] = metrics
    write_json(merged / "parts.json", ctx.metrics["parts"])
    _emit(on_event, "run_done", None, 1.0, "", artifacts={k: str(v) for k, v in ctx.artifacts.items()})
    return ctx


def _merged_artifacts(metrics: dict) -> dict[str, Path]:
    out = {name: Path(metrics[key]["path"]) for key, name in ARTIFACTS.items()
           if key in metrics and Path(metrics[key]["path"]).exists()}
    cloud = metrics.get("cloud", {})
    if cloud.get("copc"):
        out["dense_copc"] = Path(cloud["copc"])
    if cloud.get("laz"):
        out["dense_laz"] = Path(cloud["laz"])
    mesh = metrics.get("mesh") or {}
    if mesh.get("path") and Path(mesh["path"]).exists():
        out["mesh"] = Path(mesh["path"])
        if mesh.get("ply") and Path(mesh["ply"]).exists():
            out["mesh_ply"] = Path(mesh["ply"])
    tiles = metrics.get("tiles3d") or {}
    if tiles.get("path") and Path(tiles["path"]).exists():
        out["tiles3d"] = Path(tiles["path"])
    return out


def _project_report(whole, merge_metrics: dict, part_plan: PartPlan, parts: int) -> Path:
    """The quality report of the project, in its usual place: the orientation and the accuracy of the whole
    block with the merged products."""
    from topolux.report.build import write_report

    whole.artifacts.update(_merged_artifacts(merge_metrics))
    whole.metrics["parts"] = {**part_plan.to_dict(), "submodels": parts}
    whole.metrics["merge"] = merge_metrics
    path = write_report(whole, whole.stage_dir("report"))
    log.info("project report written to %s", path)
    return path


def parts_status(cfg, part_plan: PartPlan | None = None) -> list[dict]:
    """The steps of a run in parts, as :meth:`topolux.core.pipeline.Pipeline.status` lists stages."""
    split_dir = cfg.workdir / "submodels"
    parts = last_parts(cfg) or {}
    secs = parts.get("seconds", {})
    steps = (part_plan or plan(cfg)).steps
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
    report = parts.get("report")
    done = {"orient": bool(parts.get("orient_whole")) and "orient" in secs, "split": split_done,
            "submodels": subs_done, "merge": merge_done,
            "report": merge_done and bool(report) and Path(report).exists()}
    return [{"stage": s, "done": done[s], "seconds": secs.get(s) if done[s] else None, "enabled": True}
            for s in steps]


def merged_outputs(cfg) -> dict[str, Path]:
    """Products of the last run in parts that still exist, by artifact name (with the project report)."""
    merged = cfg.workdir / "merged"
    parts = last_parts(cfg)
    if parts is None:
        return {}
    files = {"dsm": "dsm.tif", "dtm": "dtm.tif", "ortho": "orthomosaic.tif", "dense_las": "cloud.las",
             "dense_copc": "cloud.copc.laz", "dense_laz": "cloud.laz", "mesh": "mesh/mesh.obj",
             "mesh_ply": "mesh/mesh.ply", "tiles3d": "tiles3d/tiles3d.json"}
    if not (merged / files["mesh"]).exists():
        _join_late(cfg)
    out = {k: merged / f for k, f in files.items() if (merged / f).exists()}
    if parts.get("report") and Path(parts["report"]).exists():
        out["report"] = Path(parts["report"])
    return out


def _join_late(cfg) -> None:
    """Join the parts' meshes of a run in parts merged by a release that left them in the parts
    (once; a later run in parts joins them itself)."""
    from topolux.distributed.merge import _workdir
    from topolux.distributed.meshjoin import MESH_DIR, join_meshes, part_meshes
    from topolux.distributed.partition import Box

    split_dir = cfg.workdir / "submodels"
    try:
        meta = read_json(split_dir / "split.json")
        dirs = [(Path(e["dir"]), Box(*e["core"])) for e in meta["submodels"]]
        if not dirs or not all((d / "done.json").exists() for d, _ in dirs):
            return
        parts = part_meshes([(_workdir(d), box) for d, box in dirs])
    except (OSError, KeyError, ValueError, TypeError):
        return
    if not parts:
        return
    log.info("joining the meshes of %d parts into the project's mesh", len(parts))
    try:
        join_meshes(parts, cfg.workdir / "merged" / MESH_DIR, meta.get("crs"))
    except Exception as exc:  # noqa: BLE001 - the project still opens without its mesh
        log.warning("the meshes of the parts could not be joined: %s", exc)


def last_parts(cfg) -> dict | None:
    """What the last run in parts recorded (``merged/parts.json``), or None."""
    p = cfg.workdir / "merged" / "parts.json"
    return read_json(p) if p.exists() else None


def parts_count(n_images: int, per_part: int) -> int:
    """About how many submodels a block of ``n_images`` gives with ``per_part`` photos each."""
    return max(1, math.ceil(n_images / per_part)) if per_part else 1
