"""Control stage: ground control and check points with image measurements."""

from __future__ import annotations

import logging

from topolux.core.model import ControlObservation, ControlSet, ImageSet
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import STAGES
from topolux.io.control import check_project_control, read_project_control
from topolux.stages._util import file_signature, match_name, name_index

log = logging.getLogger(__name__)


def bind_observations(control: ControlSet, images: ImageSet) -> tuple[ControlSet, list[str]]:
    """Rename observation images to the image set's names; returns unknown names."""
    idx = name_index([r.name for r in images.images.values()])
    obs, unknown = [], []
    for o in control.observations:
        n = match_name(o.image, idx)
        if n is None:
            unknown.append(o.image)
            continue
        obs.append(ControlObservation(o.point, n, o.uv))
    return ControlSet(control.crs, control.points, obs), sorted(set(unknown))


@STAGES.register("control")
class ControlStage(BaseStage):
    name = "control"
    version = "1"
    requires = ("images",)
    provides = ("control",)
    config_sections = ("control", "crs")

    def enabled(self, cfg) -> bool:
        return cfg.control.file is not None

    def check(self, cfg) -> list[str]:
        return check_project_control(cfg)

    def input_signature(self, cfg):
        return file_signature(cfg.resolve(cfg.control.file), cfg.resolve(cfg.control.observations))

    def run(self, ctx):
        cfg = ctx.config
        c = cfg.control
        cs = read_project_control(cfg)
        if not cs.points:
            raise PipelineError(f"no control points in {c.file}")
        images = ImageSet.load(ctx.artifact("images"))
        cs, unknown = bind_observations(cs, images)
        if unknown:
            log.warning("control measurements on %d unknown images, e.g. %s", len(unknown), unknown[0])
        path = ctx.stage_dir(self.name) / "control.json"
        cs.save(path)
        roles = [p.role for p in cs.points.values()]
        ctx.metrics[self.name] = {"points": len(cs.points), "gcp": roles.count("gcp"), "cp": roles.count("cp"),
                                  "mtp": roles.count("mtp"),
                                  "observations": len(cs.observations), "unknown_images": unknown[:20],
                                  "crs": cs.crs}
        marked = {o.point for o in cs.observations}
        log.info("%d control points (%d control, %d check, %d tie) in %s, %d marks on %d points",
                 len(cs.points), roles.count("gcp"), roles.count("cp"), roles.count("mtp"), cs.crs or "the output CRS",
                 len(cs.observations), len(marked))
        return {"control": path}
