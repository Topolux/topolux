"""Georeferencing stage: similarity transform to the target CRS, or a local frame.

A model that cannot be georeferenced (no usable camera positions, no control
in a CRS) gets a local frame in close range projects or when scale data is
given: scale from known distances, axes from named points or the photos'
up direction (see :mod:`topolux.closerange.frame`).
"""

from __future__ import annotations

import logging

import numpy as np

from topolux.closerange.frame import check_distances, local_frame
from topolux.closerange.targets import marker_distances
from topolux.core.model import ControlSet, Reconstruction
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import STAGES
from topolux.georef.solve import georeference
from topolux.stages._util import read_json, write_json
from topolux.stages.sfm import load_models

log = logging.getLogger(__name__)


def scale_inputs(cfg, artifacts: dict) -> tuple[list, list[dict], ControlSet | None]:
    """(target and control observations, known distances, control set) of a project."""
    from pathlib import Path

    obs, control = [], None
    if artifacts.get("targets") and Path(artifacts["targets"]).exists():
        obs += ControlSet.load(artifacts["targets"]).observations
    if artifacts.get("control") and Path(artifacts["control"]).exists():
        control = ControlSet.load(artifacts["control"])
        obs += control.observations
    dists = [d.model_dump() for d in cfg.scale.distances]
    if cfg.scale.target_size:
        dists += marker_distances({o.point for o in obs}, cfg.scale.target_size)
    return obs, dists, control


def join_further_models(recon, others, obs, control, place, target, local_ctrl):
    """The main model with the further models of the SfM step that can be placed in its frame."""
    from topolux.core.model import ControlPoint
    from topolux.sfm.blocks import join_models

    marks = ControlSet(control.crs if control else None, dict(control.points) if control else {}, list(obs))
    for o in obs:
        if o.point not in marks.points:
            marks.points[o.point] = ControlPoint(o.point, np.full(3, np.nan), role="mtp")
    main_res = None
    if not local_ctrl:
        # the largest model that can be placed in the CRS on its own leads (for example the
        # air photos with RTK positions when a larger set of ground photos has none)
        for k, r in enumerate([recon, *others]):
            try:
                res_k = place(r, target)
            except ValueError:
                continue
            if res_k.method != "none" and res_k.frame.is_georeferenced:
                if k:
                    log.info("the SfM model of %d photos leads: it is placed by %s", len(r.registered_ids),
                             res_k.method)
                    others = [recon, *others[: k - 1], *others[k:]]
                    recon = r
                main_res = res_k
                break
    res = join_models(recon, others, marks, main_res, None if local_ctrl else place)
    return res.recon, res


@STAGES.register("georef")
class GeorefStage(BaseStage):
    name = "georef"
    version = "3"
    requires = ("sparse",)
    optional_requires = ("control", "targets")
    provides = ("georef", "accuracy")
    config_sections = ("georef", "crs", "scale")

    def input_signature(self, cfg):
        return cfg.project.mode

    def run(self, ctx):
        cfg = ctx.config
        if cfg.sfm.oriented and cfg.sfm.from_model is not None:
            return self._keep(ctx)
        recon = Reconstruction.load(ctx.artifact("sparse"))
        obs, dists, control = scale_inputs(cfg, ctx.artifacts)
        g = cfg.georef
        local_ctrl = None
        if control is not None and control.points and not control.crs and not cfg.crs.target \
                and cfg.project.mode == "closerange":
            # control in a local system (e.g. a total station): no CRS, so no GPS in the same frame
            local_ctrl = {n: p.xyz for n, p in control.points.items() if p.surveyed}

        def place(r, target):
            return georeference(r, None if local_ctrl else control, target, g.method, g.ransac_threshold_m,
                                g.ransac_iterations, "ignore" if local_ctrl else g.positions)

        joined = None
        others = load_models(ctx.artifact("sparse"))
        if others:
            recon, joined = join_further_models(recon, others, obs, control, place, cfg.crs.target, local_ctrl)
        try:
            res = place(recon, cfg.crs.target)
        except ValueError as exc:
            raise PipelineError(str(exc)) from exc
        out = ctx.stage_dir(self.name)
        model = out / "model"
        report = dict(res.report)
        sc = cfg.scale
        wants_local = (cfg.project.mode == "closerange" or bool(dists) or bool(sc.origin) or bool(local_ctrl))
        if res.method == "none" and wants_local:
            try:
                lf = local_frame(res.recon, obs, dists, sc.origin, sc.x_axis, sc.plane, sc.up, local_ctrl)
            except ValueError as exc:
                raise PipelineError(str(exc)) from exc
            lf.recon.save(model)
            report.update(lf.report)
            report["transform"] = lf.transform.to_dict()
            report["frame"] = lf.recon.frame.to_dict()
            report["target_crs"] = None
            ss = lf.report.get("scale_stats") or {}
            ctx.metrics[self.name] = {"method": lf.method, "scale": lf.report.get("scale"),
                                      "scale_rms_m": ss.get("rms"), "check_rms_m":
                                      (lf.report.get("check_stats") or {}).get("rms"),
                                      **({"positions_ignored": report["positions_ignored"]}
                                         if "positions_ignored" in report else {}),
                                      **({"warning": lf.report["warning"]} if "warning" in lf.report else {})}
            log.info("local frame (%s), scale %.6g", lf.method, lf.report.get("scale", np.nan))
        else:
            res.recon.save(model)
            report["transform"] = res.transform.to_dict()
            report["frame"] = res.frame.to_dict()
            if dists and res.method != "none":
                report.update(check_distances(res.recon, obs, dists))
            ctx.metrics[self.name] = {k: report[k] for k in ("method", "target_crs", "scale", "camera_positions",
                                                             "gcp_stats", "cp_stats", "check_stats",
                                                             "positions_ignored") if k in report}
            how = {"positions": "the photo positions", "gcp": "the control points",
                   "both": "the photo positions and the control points"}.get(res.method, res.method)
            log.info("georeferenced with %s in %s", how, report.get("target_crs"))
        if joined is not None:
            report["models"] = joined.joined
            report["photos_left_out"] = joined.left_out
            ctx.metrics[self.name]["models_joined"] = sum(1 for m in joined.joined if m.get("joined"))
            ctx.metrics[self.name]["models_left_out"] = sum(1 for m in joined.joined if not m.get("joined"))
            ctx.metrics[self.name]["photos_left_out"] = len(joined.left_out)
        acc = write_json(out / "accuracy.json", report)
        return {"georef": model, "accuracy": acc}

    def _keep(self, ctx):
        """The photos come from a model that is already georeferenced and adjusted (``sfm.oriented``, the
        whole block of a run in parts): its frame and its accuracy stay as they are."""
        from pathlib import Path

        cfg = ctx.config
        recon = Reconstruction.load(ctx.artifact("sparse"))
        src = Path(cfg.resolve(cfg.sfm.from_model))
        acc_src = src.parent / "accuracy.json"
        report = dict(read_json(acc_src)) if acc_src.exists() else {"method": "kept"}
        report["oriented_from"] = str(src)
        out = ctx.stage_dir(self.name)
        model = out / "model"
        recon.save(model)
        acc = write_json(out / "accuracy.json", report)
        method = (report.get("georef") or {}).get("method") or report.get("method")
        ctx.metrics[self.name] = {"method": method, "oriented_from": str(src),
                                  **{k: report[k] for k in ("target_crs", "gcp_stats", "cp_stats", "check_stats")
                                     if k in report}}
        log.info("georeferencing and adjustment of %d photos taken from the whole block in %s",
                 len(recon.poses), src)
        return {"georef": model, "accuracy": acc}
