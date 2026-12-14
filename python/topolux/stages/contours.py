"""Contours stage: contour lines from the terrain model as GeoPackage and DXF."""

from __future__ import annotations

import logging

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.raster import tiles
from topolux.raster.contours import ContourParams, build_contours, draw_lines
from topolux.raster.preview import _step, colorize_heights, save_png
from topolux.stages._util import write_json
from topolux.vector import write_dxf, write_gpkg

log = logging.getLogger(__name__)


@STAGES.register("contours")
class ContoursStage(BaseStage):
    name = "contours"
    version = "1"
    requires = ("oriented",)
    optional_requires = ("dtm_grid", "dsm_grid")
    provides = ("contours", "contours_dxf")
    config_sections = ("contours",)

    def enabled(self, cfg) -> bool:
        return cfg.contours.enabled and cfg.dsm.enabled

    def run(self, ctx):
        c = ctx.config.contours
        source = "dtm" if c.source == "dtm" and ctx.has("dtm_grid") else "dsm"
        if not ctx.has(f"{source}_grid"):
            raise RuntimeError("contour lines need a DSM or DTM; enable [dsm]")
        recon = Reconstruction.load(ctx.artifact("oriented"))
        grid, spec = tiles.open_grid(ctx.artifact(f"{source}_grid"))
        off = recon.frame.offset
        params = ContourParams(c.interval, c.major_every, c.resolution, c.smooth, c.min_length)
        layer, info = build_contours(grid, spec, params, z_offset=off[2], xy_offset=(off[0], off[1]),
                                     crs=recon.frame.crs)
        out = ctx.stage_dir(self.name)
        gpkg = write_gpkg(out / "contours.gpkg", layer)
        dxf = write_dxf(out / "contours.dxf", layer,
                        layer_of=lambda f: "CONTOUR_MAJOR" if f.props["type"] == "major" else "CONTOUR_MINOR")
        rgba = colorize_heights(grid, spec.res)
        save_png(out / "contours_preview.png",
                 draw_lines(rgba, layer, spec, _step(grid.shape, 1200), (off[0], off[1])))
        info["source"] = source
        write_json(out / "contours.json", info)
        ctx.metrics[self.name] = info
        log.info("contours: %d lines every %g m from the %s", info["lines"], info.get("interval_m", 0),
                 source.upper())
        return {"contours": gpkg, "contours_dxf": dxf}
