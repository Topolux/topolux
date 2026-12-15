"""Classification stage: ASPRS classes for the dense point cloud."""

from __future__ import annotations

import logging

import numpy as np

from topolux.classify import ASPRS, ClassifyParams
from topolux.classify.rules import classify_cloud
from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.cloudsource import PointSource
from topolux.io.pointcloud import LasWriter
from topolux.raster import tiles
from topolux.raster.dtm import _fill
from topolux.raster.grid import sample_bilinear
from topolux.raster.preview import save_png
from topolux.stages._util import write_json

log = logging.getLogger(__name__)
PREVIEW_SIZE = 2048  # pixels on the longer side of the class preview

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
            # read piece by piece: a dense cloud can be larger than the memory budget
            points = PointSource.open(ctx.artifact("dense_cloud"))
        else:
            points = PointSource.from_arrays(recon.points, recon.colors)
        dtm, spec = tiles.open_grid(ctx.artifact("dtm_grid"))
        terrain = _fill(np.asarray(dtm, np.float32))
        params = ClassifyParams(**c.model_dump(exclude={"enabled"}))
        ctx.progress(0.1, "classifying points")
        out = ctx.stage_dir(self.name)
        off = recon.frame.offset
        las = out / "cloud_classified.las"
        # preview: the highest point of every cell of a coarse grid shows its class
        k = max(1, -(-max(spec.nrows, spec.ncols) // PREVIEW_SIZE))
        ph, pw = -(-spec.nrows // k), -(-spec.ncols // k)
        top = np.full((ph, pw), -np.inf, np.float32)
        img = np.zeros((ph, pw, 4), np.uint8)
        lut = np.zeros((256, 4), np.uint8)
        for code, rgb_ in COLOURS.items():
            lut[code] = (*rgb_, 255)
        counts = np.zeros(256, np.int64)

        def emit(xyz, rgb, cls):
            w.write(xyz, rgb, classification=cls)
            counts[:] += np.bincount(cls, minlength=256)
            r = np.floor((spec.y_top - xyz[:, 1]) / (spec.res * k)).astype(np.int64)
            col = np.floor((xyz[:, 0] - spec.x_left) / (spec.res * k)).astype(np.int64)
            ok = (r >= 0) & (r < ph) & (col >= 0) & (col < pw)
            r, col, z, cls = r[ok], col[ok], xyz[ok, 2].astype(np.float32), cls[ok]
            order = np.argsort(z, kind="stable")
            r, col, z, cls = r[order], col[order], z[order], cls[order]
            higher = z > top[r, col]
            top[r[higher], col[higher]] = z[higher]  # highest point last wins
            img[r[higher], col[higher]] = lut[cls[higher]]

        with LasWriter(las, offset=np.asarray(off)) as w:
            classify_cloud(points, lambda xyz: sample_bilinear(terrain, spec, xyz[:, 0], xyz[:, 1]), params,
                           emit, workdir=out, use_colour=c.green_min < 1)
        save_png(out / "classes_preview.png", img)
        n = int(counts.sum())
        metrics = {"points": n,
                   "classes": {ASPRS[q]: int(counts[q]) for q in ASPRS if counts[q]},
                   "fractions": {ASPRS[q]: float(counts[q] / max(n, 1)) for q in ASPRS if counts[q]}}
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        log.info("classified %d points: %s", n, ", ".join(f"{v} {q}" for q, v in metrics["classes"].items()))
        return {"classified_las": las}
