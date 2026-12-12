"""DTM stage: ground classification and terrain model."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.pointcloud import read_ply, write_las
from topolux.raster.dtm import SmrfParams, build_dtm
from topolux.raster.geotiff import GeoInfo, write_geotiff
from topolux.raster.grid import GridSpec
from topolux.raster.preview import colorize_heights, save_png

log = logging.getLogger(__name__)


@STAGES.register("dtm")
class DtmStage(BaseStage):
    name = "dtm"
    version = "1"
    requires = ("oriented", "dsm_grid")
    optional_requires = ("dense_cloud",)
    provides = ("dtm", "dtm_grid", "ground_las")
    config_sections = ("dtm",)

    def enabled(self, cfg) -> bool:
        return cfg.dtm.enabled and cfg.dsm.enabled

    def run(self, ctx):
        c = ctx.config.dtm
        recon = Reconstruction.load(ctx.artifact("oriented"))
        if ctx.has("dense_cloud"):
            xyz, rgb, _ = read_ply(ctx.artifact("dense_cloud"))
            xyz = np.asarray(xyz, np.float64)
        else:
            xyz, rgb = recon.points, recon.colors
        g = np.load(ctx.artifact("dsm_grid"))
        spec = GridSpec(float(g["x_left"]), float(g["y_top"]), float(g["res"]), *g["grid"].shape)
        coverage = np.isfinite(g["grid"])
        params = SmrfParams(c.cell, c.slope, c.window, c.elevation_threshold, c.elevation_scaling)
        dtm, res = build_dtm(xyz, spec, params, coverage)
        out = ctx.stage_dir(self.name)
        off = recon.frame.offset
        grid_path = out / "dtm_grid.npz"
        np.savez(grid_path, grid=dtm, x_left=spec.x_left, y_top=spec.y_top, res=spec.res)
        tif = out / "dtm.tif"
        absolute = np.where(np.isnan(dtm), np.float32(-9999), dtm + np.float32(off[2])).astype(np.float32)
        write_geotiff(tif, absolute, GeoInfo(spec.x_left + off[0], spec.y_top + off[1], spec.res,
                                             recon.frame.crs, -9999.0), threads=ctx.threads)
        save_png(out / "dtm_preview.png", colorize_heights(dtm, spec.res))
        las = out / "cloud_classified.las"
        write_las(las, xyz, rgb, offset=np.asarray(off), classification=np.where(res.ground, 2, 1))
        dsm = g["grid"]
        height = dsm - dtm
        ctx.metrics[self.name] = {
            "points": int(len(xyz)), "ground_points": int(res.ground.sum()),
            "ground_fraction": float(res.ground.mean()) if len(xyz) else 0.0,
            "object_cells": int(res.object_cells.sum()), "filter_cell_m": res.spec.res,
            "max_object_height_m": float(np.nanmax(height)) if np.isfinite(height).any() else None,
        }
        log.info("DTM: %.0f %% ground points", 100 * ctx.metrics[self.name]["ground_fraction"])
        return {"dtm": tif, "dtm_grid": grid_path, "ground_las": las}
