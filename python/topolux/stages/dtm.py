"""DTM stage: ground classification and terrain model."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.pointcloud import read_ply, write_las
from topolux.raster import tiles
from topolux.raster.dtm import SmrfParams, build_dtm
from topolux.raster.geotiff import GeoInfo
from topolux.raster.preview import colorize_heights, save_png

log = logging.getLogger(__name__)


@STAGES.register("dtm")
class DtmStage(BaseStage):
    name = "dtm"
    version = "2"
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
        dsm, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        coverage = np.isfinite(dsm)
        params = SmrfParams(c.cell, c.slope, c.window, c.elevation_threshold, c.elevation_scaling)
        dtm, res = build_dtm(xyz, spec, params, coverage)
        out = ctx.stage_dir(self.name)
        off = recon.frame.offset
        grid_path = tiles.save_grid(out / "dtm_grid.npy", dtm, spec)
        tif = out / "dtm.tif"
        tiles.write_height_geotiff(tif, dtm, GeoInfo(spec.x_left + off[0], spec.y_top + off[1], spec.res,
                                                     recon.frame.crs, -9999.0), off[2], threads=ctx.threads)
        save_png(out / "dtm_preview.png", colorize_heights(dtm, spec.res))
        las = out / "cloud_classified.las"
        write_las(las, xyz, rgb, offset=np.asarray(off), classification=np.where(res.ground, 2, 1))
        height = np.asarray(dsm, np.float32) - dtm
        ctx.metrics[self.name] = {
            "points": int(len(xyz)), "ground_points": int(res.ground.sum()),
            "ground_fraction": float(res.ground.mean()) if len(xyz) else 0.0,
            "object_cells": int(res.object_cells.sum()), "filter_cell_m": res.spec.res,
            "max_object_height_m": float(np.nanmax(height)) if np.isfinite(height).any() else None,
        }
        log.info("DTM: %.0f %% ground points", 100 * ctx.metrics[self.name]["ground_fraction"])
        return {"dtm": tif, "dtm_grid": grid_path, "ground_las": las}
