"""SfM stage: sparse reconstruction with the configured engine."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import ImageSet, Reconstruction
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import SFM_BACKENDS, STAGES
from topolux.georef.accuracy import reprojection_errors, summary
from topolux.stages._util import file_signature, image_root, write_json

log = logging.getLogger(__name__)


@STAGES.register("sfm")
class SfmStage(BaseStage):
    name = "sfm"
    version = "2"
    requires = ("images",)
    provides = ("sparse", "sfm_info")
    config_sections = ("sfm",)

    def input_signature(self, cfg):
        if cfg.project.masks is None:
            return None
        root = cfg.resolve(cfg.project.masks)
        return [str(root), file_signature(*sorted(root.rglob("*.png"))) if root.is_dir() else None]

    def run(self, ctx):
        cfg = ctx.config
        import topolux.sfm.colmap  # noqa: F401  (registers the built-in engine)

        engine = SFM_BACKENDS.get(cfg.sfm.backend)
        engine = engine() if isinstance(engine, type) else engine
        images = ImageSet.load(ctx.artifact("images"))
        out = ctx.stage_dir(self.name)
        masks = None
        if cfg.project.masks is not None:
            from topolux.closerange.masks import prepare_colmap_masks

            masks, n = prepare_colmap_masks(cfg.resolve(cfg.project.masks),
                                            [im.name for im in images.images.values()], out / "masks")
            log.info("masks for %d of %d images", n, len(images.images))
            if n == 0:
                log.warning("no masks found in %s", cfg.project.masks)
                masks = None
        kw = {"masks": masks} if masks is not None else {}
        res = engine.run(images, image_root(cfg), out / "work", cfg.sfm, ctx.threads, **kw)
        recon = res.recon
        if len(recon.poses) < 2:
            raise PipelineError("SfM registered fewer than 2 images")
        model = out / "model"
        recon.save(model)
        models = save_models(out, recon, res.others, images)
        reproj = summary(reprojection_errors(recon))
        tracks = recon.track_lengths()
        metrics = {
            "engine": cfg.sfm.backend,
            "images": len(images.images),
            "registered": len(recon.poses),
            "points": int(len(recon.points)),
            "reprojection_px": reproj,
            "mean_track_length": float(tracks.mean()) if len(tracks) else 0.0,
            "observations": int(tracks.sum()),
            "models": len(models),
            "model_images": [m["images"] for m in models],
            "unregistered": len(images.images) - sum(m["images"] for m in models),
            **{k: v for k, v in res.info.items() if isinstance(v, (int, float, str, bool))},
        }
        info = dict(res.info)
        info_path = write_json(out / "info.json", info)
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        log.info("SfM registered %d of %d images, %d points, reprojection %.2f px",
                 len(recon.poses), len(images.images), len(recon.points), reproj.get("mean", np.nan))
        if len(models) > 1:
            for k, m in enumerate(models):
                log.info("model %d: %d photos (%s)", k, m["images"],
                         ", ".join(f"{f}: {n}" for f, n in m["folders"].items()))
        return {"sparse": model, "sfm_info": info_path}


def save_models(out, main, others, images) -> list[dict]:
    """Keep the further models next to the main one (``models/1``, ``models/2``...) and write
    ``models.json``: the photos of each model, per folder, and the photos in none."""
    import shutil

    from topolux.sfm.blocks import describe

    d = out / "models"
    if d.exists():
        shutil.rmtree(d)
    entries = [describe(main)]
    for k, m in enumerate(others, 1):
        m.save(d / str(k))
        entries.append(describe(m))
    placed = {n for e in entries for n in e["names"]}
    write_json(out / "models.json", {"models": entries,
                                     "unregistered": sorted(im.name for im in images.images.values()
                                                            if im.name not in placed)})
    return entries


def load_models(sparse) -> list:
    """The further models saved by the SfM step next to the main model ``sparse``."""
    from pathlib import Path

    d = Path(sparse).parent / "models"
    if not d.is_dir():
        return []
    dirs = sorted((p for p in d.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    return [Reconstruction.load(p) for p in dirs]
