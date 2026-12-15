"""DSM stage: gridded surface heights as a GeoTIFF."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.io.cloudsource import PointSource
from topolux.raster import tiles
from topolux.raster.area import dense_bounds, photo_area
from topolux.raster.dsm import build_dsm, default_resolution, robust_bounds
from topolux.raster.geotiff import GeoInfo
from topolux.raster.preview import colorize_heights, save_png

log = logging.getLogger(__name__)


def _cut(a, b):
    """Intersection of two (xmin, ymin, xmax, ymax) boxes; ``b`` when they do not overlap."""
    c = (max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3]))
    return c if c[0] < c[2] and c[1] < c[3] else b


def choose_area(cfg, recon, points):
    """The area the surface model covers: ``(area, bounds, info)``.

    ``area`` (a :class:`~topolux.vector.boundary.Boundary` or None) masks the grid and keeps the
    points inside it; ``bounds`` are the grid's box; ``info`` goes into the stage metrics.
    """
    from topolux.vector.boundary import project_boundary

    sample = np.asarray(points.sample(), np.float64)
    sample = sample[np.isfinite(sample).all(axis=1)]
    if len(sample) == 0:
        raise ValueError("no points to grid")
    info: dict = {}
    area = project_boundary(cfg, recon.frame)
    if area is not None:
        info["area"] = "boundary"
        inside = area.contains(sample)
        if not inside.any():
            raise ValueError("no points inside the processing area ([project] boundary)")
    else:
        area, inside = None, None
        if cfg.dsm.area == "photos":
            found = photo_area(recon)
            if found is not None:
                area, summary = found
                inside = area.contains(sample)
                if inside.any():
                    info.update(area="photos", area_widen_m=summary["widen"])
                else:  # cameras and points do not line up (e.g. a scaled local frame): use the points
                    area, inside = None, None
        if area is None:
            info["area"] = "points"
    keep = area.contains if area is not None else None
    kept = sample[inside] if inside is not None else sample
    if area is None:  # every point but the outermost few
        bounds = robust_bounds(kept)
    else:  # where the points inside the area are dense, without the scattered ones at its edges
        bounds = _cut(area.bounds, dense_bounds(kept, robust_bounds(kept)))
    xy = sample[:, :2]
    out = ~((xy[:, 0] >= bounds[0]) & (xy[:, 0] <= bounds[2]) & (xy[:, 1] >= bounds[1]) & (xy[:, 1] <= bounds[3]))
    if inside is not None:
        out |= ~inside
    info["points_outside_fraction"] = float(out.mean())
    if info["points_outside_fraction"] > 0.01:
        log.info("%.1f%% of the points lie outside the surface model's area (%s)",
                 100 * info["points_outside_fraction"], info["area"])
    return area, keep, bounds, info


@STAGES.register("dsm")
class DsmStage(BaseStage):
    name = "dsm"
    version = "3"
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
        cfg = ctx.config.dsm
        recon = Reconstruction.load(ctx.artifact("oriented"))
        source = "sparse"
        points = PointSource.from_arrays(recon.points)
        if cfg.source == "dense" and ctx.has("dense_cloud"):
            # read piece by piece: a dense cloud can be larger than the memory budget
            points = PointSource.open(ctx.artifact("dense_cloud"))
            source = "dense"
        area, keep, bounds, info = choose_area(ctx.config, recon, points)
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
            **info,
            "requested_resolution_m": dsm.asked_res,
        }
        return {"dsm": tif, "dsm_grid": grid_path}
