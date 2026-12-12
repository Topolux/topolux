"""DSM stage: gridded surface heights as a GeoTIFF."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.pointcloud import read_ply
from topolux.raster import tiles
from topolux.raster.dsm import build_dsm, default_resolution
from topolux.raster.geotiff import GeoInfo
from topolux.raster.preview import colorize_heights, save_png

log = logging.getLogger(__name__)


@STAGES.register("dsm")
class DsmStage(BaseStage):
    name = "dsm"
    version = "2"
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
        out = ctx.stage_dir(self.name)
        grid_path = out / "dsm_grid.npy"
        tile = ctx.config.compute.tile_size
        dsm = build_dsm(xyz, res, cfg.reducer, cfg.fill_iterations, gsd=gsd, tile=tile,
                        out=lambda spec: tiles.create_grid(grid_path, spec))
        off = recon.frame.offset
        spec = dsm.spec
        dsm.grid.flush()
        tif = out / "dsm.tif"
        tiles.write_height_geotiff(tif, dsm.grid, GeoInfo(spec.x_left + off[0], spec.y_top + off[1], spec.res,
                                                          recon.frame.crs, -9999.0), off[2], threads=ctx.threads)
        save_png(out / "dsm_preview.png", colorize_heights(dsm.grid, spec.res))
        st = tiles.grid_stats(dsm.grid)
        ctx.metrics[self.name] = {
            "source": source, "resolution_m": spec.res, "gsd_m": gsd, "rows": spec.nrows, "cols": spec.ncols,
            "valid_fraction": st["valid"] / st["cells"], "filled_cells": dsm.filled,
            "area_m2": float(st["valid"] * spec.res**2) if recon.frame.is_georeferenced else None,
            "z_min": st["min"] + off[2] if st["valid"] else None,
            "z_max": st["max"] + off[2] if st["valid"] else None,
        }
        return {"dsm": tif, "dsm_grid": grid_path}
