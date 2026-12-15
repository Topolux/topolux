"""Check stage: the photo check (blur, exposure, copies, GPS, overlap) as part of a run.

It runs beside the alignment and changes nothing: its findings go to
``check/check.json``, a coverage map and the report.
"""

from __future__ import annotations

import logging

from topolux.check import CheckOptions, CheckResult, check_images
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.raster.preview import save_png
from topolux.stages._util import file_signature, write_json
from topolux.stages.importer import image_names, project_images

log = logging.getLogger(__name__)


@STAGES.register("check")
class CheckStage(BaseStage):
    name = "check"
    version = "1"
    provides = ("check",)
    config_sections = ("check",)

    def enabled(self, cfg) -> bool:
        return cfg.check.enabled

    def input_signature(self, cfg):
        return {"photos": file_signature(*project_images(cfg, keep_excluded=True)),
                "exclude": sorted(cfg.project.exclude), "mode": cfg.project.mode}

    def run(self, ctx):
        cfg = ctx.config
        out = ctx.stage_dir(self.name)
        try:
            paths = project_images(cfg, keep_excluded=True)
            res = check_images(paths, cfg.image_dir,
                               CheckOptions.from_config(cfg, ctx.threads), excluded=cfg.project.exclude,
                               cache_path=out / "pixels.json", progress=ctx.progress,
                               names=image_names(cfg, paths))
        except Exception as exc:  # noqa: BLE001 - the check only warns; it never stops the processing
            log.warning("photo check failed: %s", exc)
            res = CheckResult([], {"error": str(exc) or type(exc).__name__})
        path = res.save(out / "check.json")
        arts = {"check": path}
        rgba = res.coverage_rgba()
        if rgba is not None:
            save_png(out / "coverage.png", rgba)
            arts["check_coverage"] = out / "coverage.png"
        s = res.summary
        metrics = {k: s[k] for k in ("photos", "flagged", "forward_overlap", "side_overlap", "gsd_m", "gaps_m2")
                   if k in s}
        metrics["notes"] = [n.text() for n in res.notes]
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        flagged = [p for p in res.photos if p.flagged and not p.excluded]
        if flagged:
            log.warning("photo check: %d of %d photos have warnings (see %s or run `topolux check`)",
                        len(flagged), len(res.photos), path)
        else:
            log.info("photo check: no warnings for %d photos", len(res.photos))
        for n in res.notes:
            log.warning("photo check: %s", n.text())
        return arts
