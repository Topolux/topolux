"""Adjustment stage: bundle adjustment with self-calibration and constraints."""

from __future__ import annotations

import logging

from topolux.ba import AdjustSettings, BundleOptions, adjust
from topolux.core.model import ControlSet, Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.stages._util import read_json, write_json

log = logging.getLogger(__name__)


def settings_from_config(cfg) -> AdjustSettings:
    a = cfg.adjust
    opts = BundleOptions(max_iterations=a.max_iterations, huber=a.huber, dense_max_dim=a.dense_max_dim)
    pos = cfg.positions
    return AdjustSettings(tuple(a.refine_intrinsics), a.use_positions, a.observation_sigma_px, a.gcp_sigma_px,
                          a.outlier_px, a.position_outlier_sigma, a.rounds, opts, tuple(pos.lever_arm),
                          pos.estimate_lever_arm, pos.estimate_time_offset, pos.time_offset_s, a.precision,
                          a.rolling_shutter, a.readout_ms, cfg.rig)


@STAGES.register("adjust")
class AdjustStage(BaseStage):
    """Refines poses, intrinsics and points of the georeferenced model.

    Provides ``oriented`` (the final model) and ``accuracy_final``. With
    ``adjust.enabled = false`` both point to the georef stage's results.
    """

    name = "adjust"
    version = "5"
    requires = ("georef", "accuracy")
    optional_requires = ("control", "targets")
    provides = ("oriented", "accuracy_final")
    config_sections = ("adjust", "positions", "rig")

    def run(self, ctx):
        cfg = ctx.config
        if cfg.sfm.oriented:
            # the photos come from a model adjusted as a whole block (a run in parts): nothing to repeat
            acc = read_json(ctx.artifact("accuracy"))
            ctx.metrics[self.name] = {"enabled": True, "whole_block": True,
                                      **{k: acc[k] for k in ("gcp_stats", "cp_stats", "check_stats") if k in acc}}
            return {"oriented": ctx.artifact("georef"), "accuracy_final": ctx.artifact("accuracy")}
        if not cfg.adjust.enabled:
            ctx.metrics[self.name] = {"enabled": False}
            return {"oriented": ctx.artifact("georef"), "accuracy_final": ctx.artifact("accuracy")}
        recon = Reconstruction.load(ctx.artifact("georef"))
        acc0 = read_json(ctx.artifact("accuracy"))
        control = ControlSet.load(ctx.artifact("control")) if ctx.has("control") else None
        inliers = {r["image"]: bool(r["inlier"]) for r in acc0.get("camera_residuals", [])}
        res = adjust(recon, control, settings_from_config(cfg), inliers or None)
        out = ctx.stage_dir(self.name)
        model = out / "model"
        res.recon.save(model)
        report = dict(res.report)
        report["georef"] = {k: acc0[k] for k in ("method", "scale", "transform") if k in acc0}
        report["frame"] = res.recon.frame.to_dict()
        report["adjusted"] = True
        if acc0.get("distances"):
            # known distances measured again in the adjusted model (the gauge keeps the local scale)
            from topolux.closerange.frame import distance_rows, distance_stats, triangulate_points
            from topolux.stages.georef import scale_inputs

            obs, _, _ = scale_inputs(cfg, ctx.artifacts)
            pts = {n: v[0] for n, v in triangulate_points(res.recon, obs).items()}
            rows = distance_rows(pts, [{k: r[k] for k in ("a", "b", "sigma", "check", "auto")} | {"length": r["known"]}
                                       for r in acc0["distances"]])
            report["distances"] = rows
            report["scale_stats"] = distance_stats(rows, False)
            report["check_stats"] = distance_stats(rows, True)
            report["local_frame"] = {k: acc0[k] for k in ("method", "scale", "axes", "warning", "positions_ignored")
                                     if k in acc0}
        acc = write_json(out / "accuracy.json", report)
        last = report["rounds"][-1]
        ctx.metrics[self.name] = {
            "enabled": True, "solver": last["solver"], "backend": last.get("backend"),
            "iterations": sum(r["iterations"] for r in report["rounds"]),
            "seconds": sum(r["seconds"] for r in report["rounds"]),
            "reprojection_rms_px": report["reprojection_px"].get("rms"),
            **{k: report[k] for k in ("camera_positions", "gcp_stats", "cp_stats", "check_stats", "offsets")
               if k in report},
        }
        rs = report.get("rolling_shutter") or {}
        if rs.get("enabled"):
            ctx.metrics[self.name]["rolling_shutter"] = {k: rs[k] for k in ("images", "speed_m_s", "effect") if k in rs}
        rig = report.get("rig") or {}
        if rig.get("enabled"):
            ctx.metrics[self.name]["rig"] = {k: rig[k] for k in ("reference", "frames", "photos_tied", "constants")}
        log.info("bundle adjustment done: reprojection RMS %.3f px", report["reprojection_px"].get("rms", 0.0))
        return {"oriented": model, "accuracy_final": acc}
