"""Report stage: HTML quality report and machine-readable summary."""

from __future__ import annotations

from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES


@STAGES.register("report")
class ReportStage(BaseStage):
    name = "report"
    version = "8"
    requires = ("oriented", "accuracy_final")
    optional_requires = ("images", "sparse", "control", "dense_cloud", "dsm", "dsm_grid", "dtm", "ortho",
                         "mesh", "contours", "check")
    provides = ("report",)
    config_sections = ("report", "project")

    def enabled(self, cfg) -> bool:
        return cfg.report.enabled

    def run(self, ctx):
        from topolux.report.build import write_report

        path = write_report(ctx, ctx.stage_dir(self.name))
        return {"report": path}
