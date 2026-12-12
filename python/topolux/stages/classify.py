"""Classification stage: ASPRS classes for the dense point cloud."""

from __future__ import annotations

import logging

import numpy as np

from topolux.classify import ASPRS, ClassifyParams, classify_points
from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.pointcloud import read_ply, write_las
from topolux.raster import tiles
from topolux.raster.dtm import _fill
from topolux.raster.grid import sample_bilinear
from topolux.raster.preview import save_png
from topolux.stages._util import write_json

log = logging.getLogger(__name__)

# preview colours of the classes
COLOURS = {1: (170, 170, 170), 2: (166, 118, 60), 3: (180, 230, 120), 4: (90, 180, 70), 5: (20, 110, 40),
           6: (220, 60, 50), 7: (255, 0, 255)}


@STAGES.register("classify")
class ClassifyStage(BaseStage):
    name = "classify"
    version = "1"
    requires = ("oriented", "dtm_grid")
    optional_requires = ("dense_cloud",)
    provides = ("classified_las",)
    config_sections = ("classify",)

    def enabled(self, cfg) -> bool:
        return cfg.classify.enabled and cfg.dtm.enabled and cfg.dsm.enabled

    def run(self, ctx):
        c = ctx.config.classify
        recon = Reconstruction.load(ctx.artifact("oriented"))
        if ctx.has("dense_cloud"):
            xyz, rgb, _ = read_ply(ctx.artifact("dense_cloud"))
            xyz = np.asarray(xyz, np.float64)
        else:
            xyz, rgb = recon.points, recon.colors
        dtm, spec = tiles.open_grid(ctx.artifact("dtm_grid"))
        ground_z = sample_bilinear(_fill(np.asarray(dtm, np.float32)), spec, xyz[:, 0], xyz[:, 1])
        params = ClassifyParams(**c.model_dump(exclude={"enabled"}))
        ctx.progress(0.1, "classifying points")
        cls = classify_points(xyz, rgb if c.green_min < 1 else None, ground_z, params)
        out = ctx.stage_dir(self.name)
        off = recon.frame.offset
        las = out / "cloud_classified.las"
        write_las(las, xyz, rgb, offset=np.asarray(off), classification=cls)
        # top class per cell for a preview
        r = np.floor((spec.y_top - xyz[:, 1]) / spec.res).astype(np.int64)
        col = np.floor((xyz[:, 0] - spec.x_left) / spec.res).astype(np.int64)
        ok = (r >= 0) & (r < spec.nrows) & (col >= 0) & (col < spec.ncols)
        order = np.argsort(xyz[ok, 2])
        img = np.zeros((spec.nrows, spec.ncols, 4), np.uint8)
        lut = np.zeros((256, 4), np.uint8)
        for k, rgb_ in COLOURS.items():
            lut[k] = (*rgb_, 255)
        img[r[ok][order], col[ok][order]] = lut[cls[ok][order]]  # highest point last wins
        save_png(out / "classes_preview.png", img)
        counts = np.bincount(cls, minlength=8)
        metrics = {"points": int(len(xyz)),
                   "classes": {ASPRS[k]: int(counts[k]) for k in ASPRS if counts[k]},
                   "fractions": {ASPRS[k]: float(counts[k] / max(len(xyz), 1)) for k in ASPRS if counts[k]}}
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        log.info("classified %d points: %s", len(xyz), ", ".join(f"{v} {k}" for k, v in metrics["classes"].items()))
        return {"classified_las": las}
