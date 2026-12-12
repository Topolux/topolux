"""Time the dense presets on a few images of a project.

``topolux bench-dense`` runs COLMAP PatchMatch with each preset on the
images nearest the middle of the block, after the project has been run up
to the orientation, and scales the time per depth map to the whole block.
It writes into ``<workdir>/bench`` and leaves the project's own results alone.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

from topolux.core.config import DenseSection

log = logging.getLogger(__name__)

PROVIDES = ("oriented", "accuracy_final", "sfm_info")


def bench_dense(project, presets=("fast", "balanced", "quality"), views: int = 6, runner=None,
                gpus=None) -> list[dict]:
    """One row per preset: image size, depth maps, measured and estimated minutes, points."""
    import topolux.dense.engines  # noqa: F401
    from topolux.dense.engines import ColmapDense
    from topolux.stages.dense import build_input

    pipe = project.pipeline
    targets = [n for n in pipe.order if set(pipe.stages[n].provides) & set(PROVIDES)]
    ctx = project.run(targets)
    cfg = project.config
    rows = []
    for preset in presets:
        work = Path(cfg.workdir) / "bench" / f"dense-{preset}"
        work.mkdir(parents=True, exist_ok=True)
        inp, _ = build_input(cfg, ctx.artifacts, work, ctx.threads, {"limit": views})
        if inp.engine_model is None:
            raise RuntimeError("bench-dense needs a COLMAP sparse model; run SfM with COLMAP first")
        dense = DenseSection(preset=preset, workers=cfg.dense.workers, reuse=False)
        t0 = time.perf_counter()
        res = ColmapDense(runner=runner, colmap=cfg.sfm.colmap, gpus=gpus).run(inp, dense)
        info = res.info
        pm = float(info.get("patch_match_s", 0.0))
        done = max(1, int(info["depth_maps"]))
        full = int(info["depth_maps_planned"])
        rows.append({
            "preset": preset, "image_size": info["image_size"], "depth_maps": full, "images": info["images"],
            "timed_maps": done, "patch_match_s": pm, "seconds_per_map": pm / done,
            "estimated_min": pm / done * full / 60.0, "points": info["points"], "points_per_map": info["points"] / done,
            "gpu_jobs": info["gpu_jobs"], "total_s": round(time.perf_counter() - t0, 1),
        })
        log.info("bench %s: %.1f s per depth map, about %.1f min for %d depth maps", preset, pm / done,
                 rows[-1]["estimated_min"], full)
    return rows


def format_rows(rows: list[dict]) -> str:
    head = f"{'preset':9s} {'size':>5s} {'maps':>9s} {'s/map':>6s} {'est. min':>8s} {'points/map':>10s}  GPU jobs"
    lines = [head]
    for r in rows:
        lines.append(f"{r['preset']:9s} {r['image_size']:5d} {r['depth_maps']:4d}/{r['images']:<4d} "
                     f"{r['seconds_per_map']:6.1f} {r['estimated_min']:8.1f} {r['points_per_map']:10.0f}  "
                     f"{r['gpu_jobs']}")
    return "\n".join(lines)
