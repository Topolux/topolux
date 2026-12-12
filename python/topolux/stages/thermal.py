"""Thermal stage: temperature map from radiometric thermal images.

Runs for ``[thermal] enabled = true``. SfM oriented 8-bit copies of the
temperature images (written by the import stage); this stage converts each
image to degrees Celsius again and renders them with the true-ortho kernel
on the surface model into one float band.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import STAGES
from topolux.msi.align import block_mean
from topolux.raster import tiles
from topolux.raster.geotiff import GeoInfo, GeoTiffWriter
from topolux.raster.ortho import build_ortho
from topolux.raster.preview import save_png
from topolux.stages._util import write_json
from topolux.thermal import images as thi

log = logging.getLogger(__name__)


@STAGES.register("thermal")
class ThermalStage(BaseStage):
    name = "thermal"
    version = "1"
    requires = ("oriented", "dsm_grid")
    provides = ("temperature",)
    config_sections = ("thermal", "ortho")

    def enabled(self, cfg) -> bool:
        return cfg.thermal.enabled and cfg.dsm.enabled

    def run(self, ctx):
        cfg = ctx.config
        th = cfg.thermal
        root = cfg.image_dir
        opt = thi.ThermalOptions.from_config(th)
        recon = Reconstruction.load(ctx.artifact("oriented"))
        ids = {rec.name: i for i, rec in recon.images.items()}
        used_info: dict = {}

        def loader(path, scale):
            name = _rel(path, cfg)
            if name not in ids:
                raise OSError(f"{name} is not in the reconstruction")
            t, info = thi.read_temperature(root / name, opt)
            used_info.setdefault("first", info)
            arr = block_mean(t[:, :, None], max(1, int(round(1.0 / scale))))
            cam = recon.cameras[recon.images[ids[name]].camera_id]
            return arr, arr.shape[1] / cam.width, arr.shape[0] / cam.height

        grid, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        res_m = th.resolution or cfg.ortho.resolution
        same = not res_m or abs(res_m - spec.res) < 1e-12
        ospec = spec if same else spec.with_resolution(res_m)
        off = recon.frame.offset
        out = ctx.stage_dir(self.name)
        geo = GeoInfo(ospec.x_left + off[0], ospec.y_top + off[1], ospec.res, recon.frame.crs, nodata=float("nan"))
        tif = out / "temperature.tif"
        writer = GeoTiffWriter(tif, ospec.nrows, ospec.ncols, 1, np.float32, geo, threads=ctx.threads)
        preview = tiles.Subsampler(ospec.nrows, ospec.ncols)
        st = [np.inf, -np.inf, 0.0, 0]

        def sink(w, t):
            writer.write(w.r0, w.c0, t)
            preview.add(w.r0, w.c0, t[:, :, 0])
            v = t[np.isfinite(t)]
            if len(v):
                st[0], st[1] = min(st[0], float(v.min())), max(st[1], float(v.max()))
                st[2] += float(v.sum())
                st[3] += len(v)

        try:
            res = build_ortho(recon, grid, spec, res_m, root, th.image_scale, cfg.ortho.edge_margin,
                              prefetch=min(ctx.threads, 4), loader=loader, visibility=cfg.ortho.true_ortho,
                              blend=cfg.ortho.blend, occlusion_tol=cfg.ortho.occlusion_tol,
                              tile=cfg.compute.tile_size, sink=sink, bands=1, floating=True, cache_images=16)
        except BaseException:
            writer.abort()
            raise
        writer.close()
        if not st[3]:
            raise PipelineError("the temperature map is empty; no image covered the surface model")
        p = preview.array
        lo, hi = th.preview_range or tuple(float(x) for x in np.nanpercentile(p, [2, 98]))
        save_png(out / "temperature_preview.png", thi.colourize(p, lo, hi))
        s_ = res.spec
        metrics = {
            "images_used": len(res.used), "resolution_m": s_.res, "min_c": st[0], "max_c": st[1],
            "mean_c": st[2] / st[3], "coverage": st[3] / max(s_.nrows * s_.ncols, 1),
            "preview_range_c": [lo, hi], "conversion": used_info.get("first", {}),
        }
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        log.info("temperature map: %.1f to %.1f C, mean %.1f C", st[0], st[1], metrics["mean_c"])
        return {"temperature": tif}


def _rel(path, cfg) -> str:
    p = Path(path)
    if not p.is_absolute():
        return p.as_posix()
    for base in (cfg.workdir / "import" / "sfm_images", cfg.image_dir):
        try:
            return p.relative_to(base).as_posix()
        except ValueError:
            pass
    return p.as_posix()
