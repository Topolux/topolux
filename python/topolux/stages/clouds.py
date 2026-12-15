"""Clouds stage: COPC and LAZ copies of the LAS point clouds (``[cloud] formats``).

Runs after the dense, ground filter and classification steps, so changing the formats
never repeats those steps.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.pointcloud import read_las, write_cloud_formats
from topolux.stages._util import write_json

log = logging.getLogger(__name__)

SOURCES = ("dense_las", "ground_las", "classified_las")


@STAGES.register("clouds")
class CloudsStage(BaseStage):
    name = "clouds"
    version = "1"
    requires = ("oriented",)
    optional_requires = SOURCES
    provides = ("clouds",)
    config_sections = ("cloud",)

    def enabled(self, cfg) -> bool:
        return bool(cfg.cloud.formats)

    def run(self, ctx):
        c = ctx.config.cloud
        recon = Reconstruction.load(ctx.artifact("oriented"))
        out = ctx.stage_dir(self.name)
        written: dict[str, Path] = {}
        summary = {}
        todo = [s for s in SOURCES if ctx.has(s)]
        for i, src in enumerate(todo):
            las = Path(ctx.artifact(src))
            ctx.progress(i / max(len(todo), 1), f"writing {', '.join(c.formats)} for {las.name}")
            xyz, rgb, cls = read_las(las, with_classification=True)
            off = np.floor(xyz.min(axis=0)) if len(xyz) else np.zeros(3)
            name = src.removesuffix("_las")
            files = write_cloud_formats(out / f"{name}.las", xyz - off, rgb, off, cls, recon.frame.crs, c.formats,
                                        c.max_points_per_node)
            for fmt, path in files.items():
                written[f"{name}_{fmt}"] = path
            summary[name] = {"points": int(len(xyz)), **{fmt: p.name for fmt, p in files.items()}}
        index = write_json(out / "clouds.json", summary)
        ctx.metrics[self.name] = {k: v["points"] for k, v in summary.items()}
        log.info("point clouds written as %s: %s", ", ".join(c.formats), ", ".join(summary) or "none")
        return {"clouds": index, **written}
