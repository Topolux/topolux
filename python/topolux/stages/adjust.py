"""Adjustment stage: bundle adjustment with self-calibration and constraints."""

from __future__ import annotations

import logging

from topolux.ba import AdjustSettings, BundleOptions, adjust
from topolux.core.model import ControlSet, ImageSet, Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.stages._util import read_json, write_json

log = logging.getLogger(__name__)


def settings_from_config(cfg) -> AdjustSettings:
    a = cfg.adjust
    opts = BundleOptions(max_iterations=a.max_iterations, huber=a.huber, dense_max_dim=a.dense_max_dim,
                         pcg_max_iterations=a.pcg_max_iterations)
    pos = cfg.positions
    return AdjustSettings(tuple(a.refine_intrinsics), a.use_positions, a.observation_sigma_px, a.gcp_sigma_px,
                          a.outlier_px, a.position_outlier_sigma, a.rounds, opts, tuple(pos.lever_arm),
                          pos.estimate_lever_arm, pos.estimate_time_offset, pos.time_offset_s, a.precision,
                          a.rolling_shutter, a.readout_ms, cfg.rig)


WORSE_FACTOR = 2.0  # check point RMSE after the adjustment above this many times the one before it ...
WORSE_MIN_M = 0.05  # ... and worse by more than this many metres
FOCAL_CHANGE = 0.05  # relative focal length change in the adjustment worth a warning


def check_points_worse(before: dict, after: dict) -> list[tuple[str, float, float]]:
    """(direction, RMSE before, RMSE after) where the check points got clearly worse in the adjustment."""
    out = []
    b, a = before.get("cp_stats") or {}, after.get("cp_stats") or {}
    if b.get("n") and a.get("n"):
        for key, what in (("rmse_xy", "horizontal"), ("rmse_z", "vertical")):
            x0, x1 = b.get(key), a.get(key)
            if x0 is not None and x1 is not None and x1 > WORSE_FACTOR * x0 and x1 - x0 > WORSE_MIN_M:
                out.append((what, float(x0), float(x1)))
    return out


def adjustment_warnings(before: dict, after: dict) -> list[str]:
    """Signs that the adjustment made the model worse than the georeferencing before it."""
    out = []
    if after.get("gcp_not_used"):
        out.append("GCPs without marks in the adjustment: " + ", ".join(after["gcp_not_used"])
                   + ". They did not hold the model and are not in the GCP RMSE.")
    rounds = after.get("rounds") or []
    if rounds and rounds[-1].get("termination") == "max_iterations":
        out.append(f"The bundle adjustment stopped at its iteration limit ({rounds[-1].get('iterations')}) before "
                   "it converged; raise adjust.max_iterations and run it again.")
    if rounds and rounds[-1].get("linear_solves_at_limit"):
        r = rounds[-1]
        out.append(f"The linear solver of the bundle adjustment reached its step limit ({r.get('pcg_limit')}) in "
                   f"{r['linear_solves_at_limit']} of {r.get('iterations')} iterations of the last round, so the "
                   "adjustment may have stopped short; raise adjust.pcg_max_iterations or adjust.dense_max_dim.")
    for what, x0, x1 in check_points_worse(before, after):
        out.append(f"The {what} check point RMSE got worse in the bundle adjustment: {x0:.3f} m after "
                   f"georeferencing, {x1:.3f} m after the adjustment. Check the GCP marks and whether "
                   "enough GCPs, spread over the area, held the model.")
    for c in after.get("intrinsics") or []:
        f0, f1 = (c.get("before") or {}).get("fx"), (c.get("after") or {}).get("fx")
        if not (f0 and f1) or abs(f1 / f0 - 1.0) <= FOCAL_CHANGE:
            continue
        fn = c.get("nominal_fx")
        if fn and abs(f1 / fn - 1.0) <= FOCAL_CHANGE:
            continue  # the adjustment brought the focal length back near the value of the photo metadata
        text = (f"{c.get('label') or 'Camera'}: the focal length moved by {100 * (f1 / f0 - 1.0):+.1f} % in the "
                f"adjustment ({f0:.2f} to {f1:.2f} px)")
        if fn:
            text += f"; the photo metadata gives {fn:.2f} px"
        out.append(text + ". In a nadir block the focal length trades with the flying height, so check the "
                   "heights against check points.")
    return out


def nominal_focals(recon: Reconstruction, iset: ImageSet | None) -> dict[int, float]:
    """Focal length (px) of each model camera from the photo metadata, where the import read one."""
    if iset is None:
        return {}
    by_name = iset.by_name()
    out: dict[int, float] = {}
    for im in recon.images.values():
        if im.camera_id in out:
            continue
        rec = by_name.get(im.name)
        if rec is None or (rec.meta or {}).get("focal_source") not in ("exif", "exif35"):
            continue
        cam = iset.cameras.get(rec.camera_id)
        mcam = recon.cameras.get(im.camera_id)
        if cam is None or mcam is None or len(cam.params) == 0 or not float(cam.params[0]) > 0:
            continue
        # the import keeps the full photo size; the model camera may be at another size
        out[im.camera_id] = float(cam.params[0]) * (mcam.width / cam.width if cam.width else 1.0)
    return out


@STAGES.register("adjust")
class AdjustStage(BaseStage):
    """Refines poses, intrinsics and points of the georeferenced model.

    Provides ``oriented`` (the final model) and ``accuracy_final``. With
    ``adjust.enabled = false`` both point to the georef stage's results.
    """

    name = "adjust"
    version = "7"
    requires = ("georef", "accuracy")
    optional_requires = ("control", "targets", "images")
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
        iset = ImageSet.load(ctx.artifact("images")) if ctx.has("images") else None
        nominal = nominal_focals(recon, iset)
        for row in report.get("intrinsics") or []:
            fn = nominal.get(row.get("camera"))
            if fn:
                row["nominal_fx"] = fn
        warnings = adjustment_warnings(acc0, report)
        for w in warnings:
            log.warning("%s", w)
        if warnings:
            report["warnings"] = warnings
        worse = check_points_worse(acc0, report)
        if worse and cfg.adjust.reject_worse:
            return self._keep_georef(ctx, acc0, report, worse)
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

    def _keep_georef(self, ctx, acc0: dict, report: dict, worse) -> dict:
        """The later steps take the georeferenced model; the report keeps both results."""
        what = " and ".join(w[0] for w in worse)
        note = (f"The bundle adjustment was not used: it made the {what} check point RMSE clearly worse "
                f"({'; '.join(f'{w[1]:.3f} m before, {w[2]:.3f} m after' for w in worse)}). The later steps use "
                "the georeferenced model; set adjust.reject_worse = false to keep the adjusted one.")
        log.warning("%s", note)
        rejected = {k: report[k] for k in ("gcp_stats", "cp_stats", "reprojection_px", "intrinsics", "rounds",
                                           "positions") if k in report}
        acc = dict(acc0)
        acc["adjusted"] = False
        acc["adjustment_rejected"] = rejected
        acc["warnings"] = list(acc0.get("warnings") or []) + list(report.get("warnings") or []) + [note]
        path = write_json(ctx.stage_dir(self.name) / "accuracy.json", acc)
        ctx.metrics[self.name] = {"enabled": True, "used": False, "reason": note,
                                  **{k: acc0[k] for k in ("gcp_stats", "cp_stats") if k in acc0}}
        return {"oriented": ctx.artifact("georef"), "accuracy_final": path}
