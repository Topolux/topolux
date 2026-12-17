"""Splat stage: 3D Gaussian Splatting model of the scene.

Starts from the dense cloud (or the sparse points), trains on undistorted
pinhole versions of the images with a trainer plugin and writes the result
in the PLY layout that Gaussian splatting viewers read.
"""

from __future__ import annotations

import logging

import numpy as np

from topolux.core import memory
from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import SPLAT_BACKENDS, STAGES
from topolux.io.cloudsource import PointSource, load_thinned
from topolux.splat import engines  # noqa: F401  (registers the built-in trainers)
from topolux.splat.engines import SplatError, TrainOptions
from topolux.splat.gaussians import init_from_points, write_ply
from topolux.splat.gsplat_train import GPU_OUT_OF_MEMORY
from topolux.splat.views import ViewSet, plan_views, scene_scale
from topolux.stages._util import image_root, write_json

log = logging.getLogger(__name__)

VIEW_SHARE = 0.6  # share of the step's memory budget the training views may take
GPU_RETRIES = 2  # when the GPU runs out of memory: train again at a smaller size this many times
GPU_SHRINK = 0.7  # image scale and Gaussian limit of each retry, as a share of the previous one
GPU_MIN_LONG_SIDE = 100  # no retry once the training images are this small


@STAGES.register("splat")
class SplatStage(BaseStage):
    name = "splat"
    version = "2"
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
        plan = plan_views(recon, c.image_scale, c.max_images, int(memory.active() * VIEW_SHARE))
        log.info("Gaussian splats: %s", plan.describe())
        backend = SPLAT_BACKENDS.get(c.backend)()
        opt = TrainOptions(iterations=c.iterations, sh_degree=c.sh_degree, ssim_weight=c.ssim_weight,
                           densify=c.densify, device=c.device, seed=c.seed, scene_scale=scene_scale(recon),
                           max_gaussians=c.max_gaussians)
        for attempt in range(GPU_RETRIES + 1):
            views = ViewSet(recon, image_root(cfg), plan)
            ctx.progress(0.02, f"training on {len(views)} images")
            try:
                g = backend.train(views, init, opt, lambda f, msg: ctx.progress(0.05 + 0.93 * f, msg))
                break
            except SplatError as exc:
                long = max(plan.size)
                if GPU_OUT_OF_MEMORY not in str(exc) or attempt == GPU_RETRIES or long <= GPU_MIN_LONG_SIDE:
                    raise PipelineError(str(exc)) from exc
                # smaller views and fewer Gaussians, the same images
                plan = plan_views(recon, plan.scale * GPU_SHRINK, 0, 0, ids=plan.ids)
                cap = opt.max_gaussians or len(init) * 2
                opt.max_gaussians = max(int(cap * GPU_SHRINK), len(init))
                log.warning("Gaussian splats: the GPU ran out of memory; training again at %d x %d px with "
                            "at most %d Gaussians", *plan.size, opt.max_gaussians)
        out = ctx.stage_dir(self.name)
        ply = write_ply(out / "splats.ply", g)
        off = recon.frame.offset
        # viewers work in the stored frame; this file says how to get true coordinates
        write_json(out / "frame.json", {"crs": recon.frame.crs, "offset": list(map(float, off)),
                                        "note": "true coordinates = PLY coordinates + offset"})
        metrics = {"backend": c.backend, "initial_points": len(init), "init_source": source,
                   "gaussians": len(g), "views": len(plan.ids), "iterations": c.iterations,
                   "image_size": list(plan.size), "image_scale": round(plan.scale, 4)}
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        return {"splat_ply": ply}
