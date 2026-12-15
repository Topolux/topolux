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
from topolux.raster.grid import band_rows
from topolux.raster.preview import colorize_heights, save_png

log = logging.getLogger(__name__)


def max_height(dsm, dtm) -> float | None:
    """Highest object above the terrain (DSM minus DTM), band by band."""
    best = None
    step = band_rows(dsm.shape[1])
    for r0 in range(0, dsm.shape[0], step):
        h = np.asarray(dsm[r0:r0 + step], np.float32) - np.asarray(dtm[r0:r0 + step], np.float32)
        ok = np.isfinite(h)
        if ok.any():
            m = float(h[ok].max())
            best = m if best is None else max(best, m)
    return best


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
        params = SmrfParams(c.cell, c.slope, c.window, c.elevation_threshold, c.elevation_scaling)
        out = ctx.stage_dir(self.name)
        grid_path = out / "dtm_grid.npy"
        # filled band by band into a grid on disk: a fine DSM grid can have hundreds of millions of cells
        dtm, res = build_dtm(xyz, spec, params, coverage=dsm, out=tiles.create_grid(grid_path, spec))
        dtm.flush()
        off = recon.frame.offset
        tif = out / "dtm.tif"
        tiles.write_height_geotiff(tif, dtm, GeoInfo(spec.x_left + off[0], spec.y_top + off[1], spec.res,
                                                     recon.frame.crs, -9999.0), off[2], threads=ctx.threads)
        save_png(out / "dtm_preview.png", colorize_heights(dtm, spec.res))
        las = out / "cloud_classified.las"
        write_las(las, xyz, rgb, offset=np.asarray(off), classification=np.where(res.ground, 2, 1))
        top = max_height(dsm, dtm)
        ctx.metrics[self.name] = {
            "points": int(len(xyz)), "ground_points": int(res.ground.sum()),
            "ground_fraction": float(res.ground.mean()) if len(xyz) else 0.0,
            "object_cells": int(res.object_cells.sum()), "filter_cell_m": res.spec.res,
            "max_object_height_m": top,
        }
        log.info("DTM: %.0f %% ground points", 100 * ctx.metrics[self.name]["ground_fraction"])
        return {"dtm": tif, "dtm_grid": grid_path, "ground_las": las}
