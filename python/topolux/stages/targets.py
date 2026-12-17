"""Targets stage: image measurements of scale bar ends, coded targets and axis points."""

from __future__ import annotations

import logging

from topolux.closerange.targets import TargetError
from topolux.closerange.targets import observations as detect_observations
from topolux.core.model import ControlSet, ImageSet
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import STAGES
from topolux.io.control import read_observations_csv
from topolux.stages._util import file_signature, image_root, match_name, name_index, write_json

log = logging.getLogger(__name__)


@STAGES.register("targets")
class TargetsStage(BaseStage):
    name = "targets"
    version = "1"
    requires = ("images",)
    provides = ("targets",)
    config_sections = ("scale",)

    def enabled(self, cfg) -> bool:
        return cfg.scale.targets != "none" or cfg.scale.observations is not None

    def input_signature(self, cfg):
        return file_signature(cfg.resolve(cfg.scale.observations))

    def check(self, cfg) -> list[str]:
        f = cfg.scale.observations
        if f is None:
            return []
        if not cfg.resolve(f).is_file():
            return [f"scale.observations: {cfg.resolve(f)} does not exist"]
        try:
            read_observations_csv(cfg.resolve(f))
        except Exception as exc:  # noqa: BLE001 - reported before the run starts
            return [str(exc)]
        return []

    def run(self, ctx):
        cfg = ctx.config
        sc = cfg.scale
        images = ImageSet.load(ctx.artifact("images"))
        names = sorted(im.name for im in images.images.values())
        obs, unknown = [], []
        if sc.observations is not None:
            path = cfg.resolve(sc.observations)
            if not path.is_file():
                raise PipelineError(f"scale.observations: {path} does not exist")
            idx = name_index(names)
            for o in read_observations_csv(path):
                n = match_name(o.image, idx)
                if n is None:
                    unknown.append(o.image)
                    continue
                obs.append(type(o)(o.point, n, o.uv))
        manual = {(o.point, o.image) for o in obs}
        detected = 0
        if sc.targets == "aruco":
            try:
                found = detect_observations(image_root(cfg), names, sc.dictionary, sc.target_size is not None,
                                            ctx.threads, ctx.progress)
            except TargetError as exc:
                raise PipelineError(str(exc)) from exc
            for o in found:
                if (o.point, o.image) not in manual:
                    obs.append(o)
                    detected += 1
        cs = ControlSet(None, {}, obs)
        out = ctx.stage_dir(self.name)
        path = out / "targets.json"
        cs.save(path)
        per_point: dict[str, int] = {}
        for o in obs:
            per_point[o.point] = per_point.get(o.point, 0) + 1
        metrics = {"observations": len(obs), "detected": detected, "points": len(per_point),
                   "points_in_one_image": sorted(p for p, n in per_point.items() if n < 2)[:50],
                   "unknown_images": sorted(set(unknown))[:20]}
        if sc.targets == "aruco" and not detected:
            log.warning("no %s markers found in the images", sc.dictionary)
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        return {"targets": path}
