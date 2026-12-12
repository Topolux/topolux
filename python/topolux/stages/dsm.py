"""DSM stage: gridded surface heights as a GeoTIFF."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.pointcloud import read_ply
from topolux.raster.dsm import build_dsm, default_resolution
from topolux.raster.geotiff import GeoInfo, write_geotiff
from topolux.raster.preview import colorize_heights, save_png

log = logging.getLogger(__name__)


@STAGES.register("dsm")
class DsmStage(BaseStage):
    name = "dsm"
    version = "1"
    requires = ("oriented",)
    optional_requires = ("dense_cloud",)
    provides = ("dsm", "dsm_grid")
    config_sections = ("dsm",)

    def enabled(self, cfg) -> bool:
        return cfg.dsm.enabled

    def run(self, ctx):
        cfg = ctx.config.dsm
        recon = Reconstruction.load(ctx.artifact("oriented"))
        source = "sparse"
        xyz = recon.points
        if cfg.source == "dense" and ctx.has("dense_cloud"):
            xyz, _, _ = read_ply(ctx.artifact("dense_cloud"))
            xyz = np.asarray(xyz, np.float64)
            source = "dense"
        res, gsd = default_resolution(recon, xyz)
        if cfg.resolution:
            res = cfg.resolution
        dsm = build_dsm(xyz, res, cfg.reducer, cfg.fill_iterations, gsd=gsd)
        out = ctx.stage_dir(self.name)
        off = recon.frame.offset
        spec = dsm.spec
        grid_path = out / "dsm_grid.npz"
        np.savez(grid_path, grid=dsm.grid, count=dsm.count, x_left=spec.x_left, y_top=spec.y_top, res=spec.res)
        tif = out / "dsm.tif"
        absolute = np.where(np.isnan(dsm.grid), np.float32(-9999), dsm.grid + np.float32(off[2])).astype(np.float32)
        write_geotiff(tif, absolute, GeoInfo(spec.x_left + off[0], spec.y_top + off[1], spec.res,
                                             recon.frame.crs, -9999.0), threads=ctx.threads)
        save_png(out / "dsm_preview.png", colorize_heights(dsm.grid, spec.res))
        valid = np.isfinite(dsm.grid)
        ctx.metrics[self.name] = {
            "source": source, "resolution_m": spec.res, "gsd_m": gsd, "rows": spec.nrows, "cols": spec.ncols,
            "valid_fraction": float(valid.mean()), "filled_cells": dsm.filled,
            "area_m2": float(valid.sum() * spec.res**2) if recon.frame.is_georeferenced else None,
            "z_min": float(np.nanmin(dsm.grid) + off[2]) if valid.any() else None,
            "z_max": float(np.nanmax(dsm.grid) + off[2]) if valid.any() else None,
        }
        return {"dsm": tif, "dsm_grid": grid_path}
