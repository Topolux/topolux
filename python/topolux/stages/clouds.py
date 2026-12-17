"""Clouds stage: COPC and LAZ copies of the LAS point clouds (``[cloud] formats``).

Runs after the dense, ground filter and classification steps, so changing the formats
never repeats those steps. By default only the most complete cloud is written
(``[cloud] export``): the classified cloud holds every point of the dense cloud with its
class, so further copies would only take disk space.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux.core import memory
from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.pointcloud import las_info, read_las, write_cloud_formats
from topolux.stages._util import write_json

log = logging.getLogger(__name__)


def las_block() -> int:
    """Points per block when copying a LAS file: about 120 bytes of work each."""
    return memory.count_for(120, minimum=100_000)

SOURCES = ("dense_las", "ground_las", "classified_las")


@STAGES.register("clouds")
class CloudsStage(BaseStage):
    name = "clouds"
    version = "2"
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
        if c.export == "final":
            todo = todo[-1:]
        for i, src in enumerate(todo):
            las = Path(ctx.artifact(src))
            ctx.progress(i / max(len(todo), 1), f"writing {', '.join(c.formats)} for {las.name}")
            name = src.removesuffix("_las")
            n = int(las_info(las)["points"])
            formats = list(c.formats)
            if "copc" in formats and not memory.fits(n * memory.COPC_BYTES_PER_POINT, 0.75):
                # one COPC file sorts every point in memory; the LAZ copy is written block by block
                log.warning("%s: %d points need about %.1f GB for one COPC file, more than the memory budget "
                            "allows; writing LAZ instead", las.name, n, n * memory.COPC_BYTES_PER_POINT / memory.GB)
                formats = [f for f in formats if f != "copc"]
                if "laz" not in formats:
                    formats.append("laz")
            files = {}
            if "laz" in formats and "copc" not in formats:
                from topolux.io.laz import las_to_laz

                laz = out / f"{name}.laz"
                las_to_laz(las, laz, recon.frame.crs, block=las_block())
                files["laz"] = laz
            else:
                xyz, rgb, cls = read_las(las, with_classification=True)
                off = np.floor(xyz.min(axis=0)) if len(xyz) else np.zeros(3)
                files = write_cloud_formats(out / f"{name}.las", xyz - off, rgb, off, cls, recon.frame.crs,
                                            formats, c.max_points_per_node)
                del xyz, rgb, cls
            for fmt, path in files.items():
                written[f"{name}_{fmt}"] = path
            summary[name] = {"points": n, **{fmt: p.name for fmt, p in files.items()}}
            log.info("%s: written as %s", las.name, ", ".join(p.name for p in files.values()) or "nothing")
        keep = {p.resolve() for p in written.values()}
        for old in [*out.glob("*.laz")]:  # files of an earlier run with other settings
            if old.resolve() not in keep:
                old.unlink(missing_ok=True)
        index = write_json(out / "clouds.json", summary)
        ctx.metrics[self.name] = {k: v["points"] for k, v in summary.items()}
        return {"clouds": index, **written}
