"""Orthomosaic stage."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.raster import tiles
from topolux.raster.geotiff import GeoInfo, GeoTiffWriter
from topolux.raster.ortho import build_ortho
from topolux.raster.preview import save_png
from topolux.stages._util import image_root

log = logging.getLogger(__name__)


@STAGES.register("ortho")
class OrthoStage(BaseStage):
    name = "ortho"
    version = "3"
    requires = ("oriented", "dsm_grid")
    provides = ("ortho",)
    config_sections = ("ortho",)

    def enabled(self, cfg) -> bool:
        return cfg.ortho.enabled and cfg.dsm.enabled

    def run(self, ctx):
        cfg = ctx.config
        recon = Reconstruction.load(ctx.artifact("oriented"))
        grid, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        o = cfg.ortho
        off = recon.frame.offset
        tif = ctx.stage_dir(self.name) / "orthomosaic.tif"
        same = not o.resolution or abs(o.resolution - spec.res) < 1e-12
        ospec = spec if same else spec.with_resolution(o.resolution)
        geo = GeoInfo(ospec.x_left + off[0], ospec.y_top + off[1], ospec.res, recon.frame.crs)
        preview = tiles.Subsampler(ospec.nrows, ospec.ncols, bands=4, dtype=np.uint8, fill=0)
        covered = 0
        with GeoTiffWriter(tif, ospec.nrows, ospec.ncols, 4, np.uint8, geo, threads=ctx.threads) as writer:

            def sink(w, rgba):
                nonlocal covered
                writer.write(w.r0, w.c0, rgba)
                preview.add(w.r0, w.c0, rgba)
                covered += int((rgba[:, :, 3] > 0).sum())

            res = build_ortho(recon, grid, spec, o.resolution, image_root(cfg), o.image_scale, o.edge_margin,
                              prefetch=min(ctx.threads, 8), visibility=o.true_ortho, blend=o.blend,
                              occlusion_tol=o.occlusion_tol, tile=cfg.compute.tile_size, sink=sink)
        save_png(tif.parent / "orthomosaic_preview.png", preview.array)
        s = res.spec
        ctx.metrics[self.name] = {"resolution_m": s.res, "rows": s.nrows, "cols": s.ncols,
                                  "images_used": len(res.used), "coverage": covered / max(s.nrows * s.ncols, 1)}
        return {"ortho": tif}
