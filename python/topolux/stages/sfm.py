"""SfM stage: sparse reconstruction with the configured engine."""

from __future__ import annotations

import logging
import shutil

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
        masks = None
        if cfg.project.masks is not None:
            root = cfg.resolve(cfg.project.masks)
            masks = [str(root), file_signature(*sorted(root.rglob("*.png"))) if root.is_dir() else None]
        if cfg.sfm.from_model is None:
            return masks  # as before the setting existed, so earlier alignments stay up to date
        d = cfg.resolve(cfg.sfm.from_model)
        return [file_signature(d / "reconstruction.json", d / "arrays.npz"), masks]

    def check(self, cfg) -> list[str]:
        if cfg.sfm.from_model is None:
            return []
        d = cfg.resolve(cfg.sfm.from_model)
        if not (d / "reconstruction.json").is_file():
            return [f"sfm.from_model: no aligned model in {d}"]
        return []

    def run(self, ctx):
        cfg = ctx.config
        if cfg.sfm.from_model is not None:
            return self._reuse(ctx)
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
        from topolux.sfm.parts import align_in_parts, part_size

        per = part_size(cfg, images)
        if per:  # too large for the memory at once: aligned in parts joined into one model
            res = align_in_parts(engine, images, image_root(cfg), out / "work", cfg, ctx.threads, per, **kw)
            if res.info.get("colmap_model"):  # the engine's model, for the dense step: the joined one
                from topolux.sfm.colmap_model import write_model_txt

                engine_model = out / "work" / "model_txt"
                write_model_txt(res.recon, engine_model)
                res.info["colmap_model"] = str(engine_model)
        else:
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
            "cameras": len(recon.cameras),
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


    def _reuse(self, ctx):
        """The photos' alignment taken from an aligned model (``sfm.from_model``), without matching."""
        from topolux.sfm.colmap_model import write_model_txt
        from topolux.sfm.reuse import subset_model

        cfg = ctx.config
        src = cfg.resolve(cfg.sfm.from_model)
        images = ImageSet.load(ctx.artifact("images"))
        recon = subset_model(Reconstruction.load(src), images)
        if len(recon.poses) < 2:
            raise PipelineError(f"the aligned model in {src} holds fewer than 2 of these photos")
        others = [m for m in (subset_model(o, images) for o in load_models(src)) if len(m.poses) >= 2]
        out = ctx.stage_dir(self.name)
        work = out / "work"
        if work.is_dir():  # the photos' own alignment from an earlier run (features, matches, models)
            for old in work.iterdir():
                if old.is_dir() and old.name != "model_txt":
                    shutil.rmtree(old, ignore_errors=True)
                elif old.is_file():
                    old.unlink(missing_ok=True)
        model = out / "model"
        recon.save(model)
        models = save_models(out, recon, others, images)
        engine_model = work / "model_txt"
        write_model_txt(recon, engine_model)
        info = {"colmap_model": str(engine_model), "models": len(models), "from_model": str(src)}
        reproj = summary(reprojection_errors(recon))
        tracks = recon.track_lengths()
        metrics = {
            "engine": "from_model",
            "images": len(images.images),
            "registered": len(recon.poses),
            "points": int(len(recon.points)),
            "reprojection_px": reproj,
            "mean_track_length": float(tracks.mean()) if len(tracks) else 0.0,
            "observations": int(tracks.sum()),
            "models": len(models),
            "model_images": [m["images"] for m in models],
            "unregistered": len(images.images) - sum(m["images"] for m in models),
            "from_model": str(src),
        }
        info_path = write_json(out / "info.json", info)
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        log.info("alignment of %d of %d photos taken from %s, %d points", len(recon.poses), len(images.images),
                 src, len(recon.points))
        return {"sparse": model, "sfm_info": info_path}


def save_models(out, main, others, images) -> list[dict]:
    """Keep the further models next to the main one (``models/1``, ``models/2``...) and write
    ``models.json``: the photos of each model, per folder, and the photos in none."""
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
