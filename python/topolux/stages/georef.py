"""Georeferencing stage: similarity transform to the target CRS."""

from __future__ import annotations

import logging

from topolux.core.model import ControlSet, Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.georef.solve import georeference
from topolux.stages._util import write_json

log = logging.getLogger(__name__)


@STAGES.register("georef")
class GeorefStage(BaseStage):
    name = "georef"
    version = "1"
    requires = ("sparse",)
    optional_requires = ("control",)
    provides = ("georef", "accuracy")
    config_sections = ("georef", "crs")

    def run(self, ctx):
        cfg = ctx.config
        recon = Reconstruction.load(ctx.artifact("sparse"))
        control = ControlSet.load(ctx.artifact("control")) if ctx.has("control") else None
        g = cfg.georef
        res = georeference(recon, control, cfg.crs.target, g.method, g.ransac_threshold_m, g.ransac_iterations)
        out = ctx.stage_dir(self.name)
        model = out / "model"
        res.recon.save(model)
        report = dict(res.report)
        report["transform"] = res.transform.to_dict()
        report["frame"] = res.frame.to_dict()
        acc = write_json(out / "accuracy.json", report)
        ctx.metrics[self.name] = {k: report[k] for k in ("method", "target_crs", "scale", "camera_positions",
                                                         "gcp_stats", "cp_stats") if k in report}
        log.info("georeferenced with %s in %s", res.method, report.get("target_crs"))
        return {"georef": model, "accuracy": acc}
