"""Splat stage: 3D Gaussian Splatting model of the scene.

Starts from the dense cloud (or the sparse points), trains on undistorted
pinhole versions of the images with a trainer plugin and writes the result
in the PLY layout that Gaussian splatting viewers read.
"""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import SPLAT_BACKENDS, STAGES
from topolux.io.cloudsource import PointSource, load_thinned
from topolux.splat import engines  # noqa: F401  (registers the built-in trainers)
from topolux.splat.engines import SplatError, TrainOptions, warn_if_large
from topolux.splat.gaussians import init_from_points, write_ply
from topolux.splat.views import iter_views, scene_scale
from topolux.stages._util import image_root, write_json

log = logging.getLogger(__name__)


@STAGES.register("splat")
class SplatStage(BaseStage):
    name = "splat"
    version = "1"
    requires = ("oriented",)
    optional_requires = ("dense_cloud",)
    provides = ("splat_ply",)
    config_sections = ("splat",)

    def enabled(self, cfg) -> bool:
        return cfg.splat.enabled

    def run(self, ctx):
        cfg = ctx.config
        c = cfg.splat
        recon = Reconstruction.load(ctx.artifact("oriented"))
        if ctx.has("dense_cloud"):
            # only the starting Gaussians are needed: an even selection, read piece by piece
            xyz, rgb = load_thinned(PointSource.open(ctx.artifact("dense_cloud")), 200, "Gaussian splats",
                                    max_points=c.max_points)
            source = "dense"
        else:
            xyz, rgb = recon.points, recon.colors
            source = "sparse"
        if len(xyz) == 0:
            raise PipelineError("no points to start the Gaussian splats from")
        init = init_from_points(np.asarray(xyz, np.float64), np.asarray(rgb), c.sh_degree, c.max_points, seed=c.seed)
        ids = recon.registered_ids
        if c.max_images and len(ids) > c.max_images:
            ids = [ids[i] for i in np.linspace(0, len(ids) - 1, c.max_images).astype(int)]
        ctx.progress(0.02, f"undistorting {len(ids)} images")
        views = list(iter_views(recon, image_root(cfg), c.image_scale, ids))
        warn_if_large(views)
        backend = SPLAT_BACKENDS.get(c.backend)()
        opt = TrainOptions(iterations=c.iterations, sh_degree=c.sh_degree, ssim_weight=c.ssim_weight,
                           densify=c.densify, device=c.device, seed=c.seed, scene_scale=scene_scale(recon))
        try:
            g = backend.train(views, init, opt, lambda f, msg: ctx.progress(0.05 + 0.93 * f, msg))
        except SplatError as exc:
            raise PipelineError(str(exc)) from exc
        out = ctx.stage_dir(self.name)
        ply = write_ply(out / "splats.ply", g)
        off = recon.frame.offset
        # viewers work in the stored frame; this file says how to get true coordinates
        write_json(out / "frame.json", {"crs": recon.frame.crs, "offset": list(map(float, off)),
                                        "note": "true coordinates = PLY coordinates + offset"})
        metrics = {"backend": c.backend, "initial_points": len(init), "init_source": source,
                   "gaussians": len(g), "views": len(views), "iterations": c.iterations,
                   "image_size": list(views[0].image.shape[1::-1]) if views else None}
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        return {"splat_ply": ply}
