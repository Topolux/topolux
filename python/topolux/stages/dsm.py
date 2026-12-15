"""DSM stage: gridded surface heights as a GeoTIFF."""

from __future__ import annotations

import logging

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.cloudsource import PointSource
from topolux.raster import tiles
from topolux.raster.dsm import build_dsm, default_resolution, robust_bounds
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

    def input_signature(self, cfg):
        from topolux.vector.boundary import boundary_signature

        return boundary_signature(cfg)

    def run(self, ctx):
        from topolux.vector.boundary import project_boundary

        cfg = ctx.config.dsm
        recon = Reconstruction.load(ctx.artifact("oriented"))
        source = "sparse"
        points = PointSource.from_arrays(recon.points)
        if cfg.source == "dense" and ctx.has("dense_cloud"):
            # read piece by piece: a dense cloud can be larger than the memory budget
            points = PointSource.open(ctx.artifact("dense_cloud"))
            source = "dense"
        area = project_boundary(ctx.config, recon.frame)
        keep = area.contains if area is not None else None
        bounds = None
        if area is not None:
            sample = points.sample()
            if not area.contains(sample).any():
                raise ValueError("no points inside the processing area ([project] boundary)")
            # the area's box, cut to where the points are
            a, b = area.bounds, robust_bounds(sample, keep=keep)
            bounds = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
        res, gsd = default_resolution(recon, points)
        if cfg.resolution:
            res = cfg.resolution
        out = ctx.stage_dir(self.name)
        grid_path = out / "dsm_grid.npy"
        tile = ctx.config.compute.tile_size
        dsm = build_dsm(points, res, cfg.reducer, cfg.fill_iterations, bounds=bounds, gsd=gsd, tile=tile,
                        out=lambda spec: tiles.create_grid(grid_path, spec), keep=keep, workdir=out)
        off = recon.frame.offset
        spec = dsm.spec
        if area is not None:
            area.mask_grid(dsm.grid, spec)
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
