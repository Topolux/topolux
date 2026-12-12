"""Orthomosaic stage."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.raster.geotiff import GeoInfo, write_geotiff
from topolux.raster.grid import GridSpec
from topolux.raster.ortho import build_ortho
from topolux.raster.preview import downsample, save_png

log = logging.getLogger(__name__)


def load_grid(path):
    z = np.load(path)
    g = z["grid"]
    return g, GridSpec(float(z["x_left"]), float(z["y_top"]), float(z["res"]), g.shape[0], g.shape[1])


@STAGES.register("ortho")
class OrthoStage(BaseStage):
    name = "ortho"
    version = "2"
    requires = ("oriented", "dsm_grid")
    provides = ("ortho",)
    config_sections = ("ortho",)

    def enabled(self, cfg) -> bool:
        return cfg.ortho.enabled and cfg.dsm.enabled

    def run(self, ctx):
        cfg = ctx.config
        recon = Reconstruction.load(ctx.artifact("oriented"))
        grid, spec = load_grid(ctx.artifact("dsm_grid"))
        o = cfg.ortho
        res = build_ortho(recon, grid, spec, o.resolution, cfg.image_dir, o.image_scale, o.edge_margin,
                          prefetch=min(ctx.threads, 8), visibility=o.true_ortho, blend=o.blend,
                          occlusion_tol=o.occlusion_tol)
        off = recon.frame.offset
        tif = ctx.stage_dir(self.name) / "orthomosaic.tif"
        s = res.spec
        write_geotiff(tif, res.rgba, GeoInfo(s.x_left + off[0], s.y_top + off[1], s.res, recon.frame.crs),
                      threads=ctx.threads)
        save_png(tif.parent / "orthomosaic_preview.png", downsample(res.rgba))
        ctx.metrics[self.name] = {"resolution_m": s.res, "rows": s.nrows, "cols": s.ncols,
                                  "images_used": len(res.used),
                                  "coverage": float((res.rgba[:, :, 3] > 0).mean())}
        return {"ortho": tif}
