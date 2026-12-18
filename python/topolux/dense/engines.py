"""Built-in dense engines."""

from __future__ import annotations

import logging
import time
from dataclasses import replace

import numpy as np

from topolux.core.config import DenseSection
from topolux.core.registry import DENSE_BACKENDS
from topolux.dense.base import DenseInput, DenseResult
from topolux.dense.plan import (
    GEOM_COST,
    aspect_ratio,
    geometric_sources,
    gpu_index,
    make_plan,
    maps_done,
    model_fingerprint,
    prepare_workspace,
    read_stereo_cfg,
    select_views,
    worker_memory_mb,
    write_fusion_cfg,
    write_stereo_cfg,
)
from topolux.io.pointcloud import read_ply
from topolux.raster.dsm import ground_sampling_distance
from topolux.sfm.colmap import ColmapError, ColmapRunner, colmap_runner, describe_exit

log = logging.getLogger(__name__)


@DENSE_BACKENDS.register("sparse")
class SparseCloud:
    """Use the SfM tie points as the cloud. Works everywhere, but is thin."""

    name = "sparse"

    def run(self, inp: DenseInput, cfg: DenseSection) -> DenseResult:
        r = inp.recon
        return DenseResult(r.points.copy(), r.colors.copy(), {"engine": "sparse", "points": int(len(r.points))})


@DENSE_BACKENDS.register("colmap")
class ColmapDense:
    """COLMAP PatchMatch stereo and fusion (needs a CUDA build of COLMAP).

    The settings come from :func:`topolux.dense.plan.make_plan`. Depth maps
    of an earlier run are kept only when the settings and the sparse model
    are the same, so a cancelled run resumes where it stopped.
    """

    name = "colmap"

    def __init__(self, runner: ColmapRunner | None = None, colmap: str = "colmap", gpus=None):
        self.runner = runner
        self.colmap = colmap
        self.gpus = gpus  # [(index, free MiB)] for tests; None asks nvidia-smi

    def run(self, inp: DenseInput, cfg: DenseSection) -> DenseResult:
        if inp.engine_model is None:
            raise ColmapError("COLMAP dense matching needs the COLMAP sparse model; run SfM with COLMAP")
        r = self.runner or colmap_runner(inp.extra.get("colmap", self.colmap), inp.workdir / "colmap_dense.log",
                                         auto_download=False)
        if not r.gpu_usable():
            raise ColmapError(
                "COLMAP PatchMatch stereo needs a CUDA build of COLMAP and an NVIDIA GPU; "
                "set dense.backend = \"sparse\" to continue without a GPU"
            )
        plan = make_plan(cfg, inp.recon, ground_sampling_distance(inp.recon))
        ws = inp.workdir / "colmap_dense"
        only = inp.extra.get("ref_names")  # depth maps for these images only (hybrid blocks)
        stamp = {"plan": plan.to_dict(), "model": model_fingerprint(inp.engine_model), "limit": inp.extra.get("limit")}
        if only is not None:
            stamp["refs"] = sorted(only)
        resumed = prepare_workspace(ws, stamp, reuse=cfg.reuse)
        log.info("dense settings: %s%s", plan.describe(), " (resuming)" if resumed else "")
        seconds: dict[str, float] = {}

        def timed(key, *args, **kw):
            t0 = time.perf_counter()
            r(*args, **kw)
            seconds[key] = round(time.perf_counter() - t0, 1)

        timed("undistort_s", "image_undistorter",
          {"image_path": inp.image_dir, "input_path": inp.engine_model, "output_path": ws, "output_type": "COLMAP"},
          {("max_image_size",): plan.max_image_size}, span=(0.0, 0.05))
        stereo = ws / "stereo"
        names = read_stereo_cfg(stereo / "patch-match.cfg")
        _check_undistorted(ws, names, r)
        cand = names if only is None else [n for n in names if n in set(only)] or names
        refs = select_views(inp.recon, cand, plan.min_views) if plan.view_selection else cand
        planned = len(refs)
        if inp.extra.get("limit"):
            refs = central_views(inp.recon, refs, int(inp.extra["limit"]))
        write_stereo_cfg(stereo, refs, plan.max_sources)
        need = worker_memory_mb(plan.max_image_size, aspect_ratio(inp.recon), plan.max_sources,
                                plan.geom_consistency)
        gpus = gpu_index(cfg.workers, need, self.gpus)
        log.info("depth maps for %d of %d images, %s source images each, GPU jobs %s",
                 len(refs), len(names), plan.max_sources, gpus)
        common = {("PatchMatchStereo.max_image_size",): plan.max_image_size,
                  ("PatchMatchStereo.window_radius",): plan.window_radius,
                  ("PatchMatchStereo.window_step",): plan.window_step,
                  ("PatchMatchStereo.num_samples",): plan.num_samples,
                  ("PatchMatchStereo.gpu_index",): gpus}
        req = {"workspace_path": ws, "workspace_format": "COLMAP"}
        partial = len(refs) < len(names)
        notes: list[str] = []
        kind = "geometric" if plan.geom_consistency else "photometric"
        t0 = time.perf_counter()
        if plan.geom_consistency and (plan.geom_iterations != plan.num_iterations or partial):
            # photometric maps first, unfiltered as COLMAP does it; the geometric run then skips them
            # (they exist) and refines each map with its own number of iterations
            try:
                photo = self._pass(r, ws, refs, "photometric", req,
                                   {**common, ("PatchMatchStereo.geom_consistency",): False,
                                    ("PatchMatchStereo.filter",): False,
                                    ("PatchMatchStereo.num_iterations",): plan.num_iterations},
                                   (0.05, 0.05 + 0.85 * _share(plan)), notes)
            except _PassFailed as exc:
                if len(exc.done) < max(2, len(refs) // 2):
                    raise
                photo = exc.done
                notes.append(f"the photometric pass stopped ({exc.reason}) after {len(exc.done)} of {len(refs)} "
                             "depth maps; the cloud is made from those, so parts may be missing")
                log.warning("dense: %s", notes[-1])
            geo_refs, allow_missing = photo, False
            if partial:
                # depth maps for a part of the images: the sources of the geometric pass are taken among
                # them, so that every depth map is checked against others (COLMAP would pick sources
                # among all images, most of them without a depth map)
                if any("," in n for n in photo):  # COLMAP reads a source list split at commas
                    allow_missing = True
                else:
                    src = geometric_sources(inp.recon, photo, plan.max_sources)
                    geo_refs = [n for n in photo if src.get(n)]
                    if len(geo_refs) < len(photo):
                        log.info("%d of %d depth maps share no view with another depth map and are left "
                                 "out of the geometric check", len(photo) - len(geo_refs), len(photo))
                    write_stereo_cfg(stereo, geo_refs, plan.max_sources, src)
            geo_opts = {**common, ("PatchMatchStereo.geom_consistency",): True,
                        ("PatchMatchStereo.num_iterations",): plan.geom_iterations,
                        ("PatchMatchStereo.allow_missing_files",): allow_missing}
            try:
                if not geo_refs:
                    raise _PassFailed("geometric", [], photo, ColmapError("no two depth maps share a view"))
                fused_refs = self._pass(r, ws, geo_refs, "geometric", req, geo_opts,
                                        (0.05 + 0.85 * _share(plan), 0.9), notes)
            except _PassFailed as exc:
                if len(exc.done) >= max(2, len(geo_refs) // 2):
                    fused_refs = exc.done
                    notes.append(f"the geometric pass stopped ({exc.reason}); the cloud uses the "
                                 f"{len(exc.done)} of {len(geo_refs)} depth maps it finished, so parts may be missing")
                else:
                    fused_refs, kind = photo, "photometric"
                    notes.append(f"the geometric pass stopped ({exc.reason}); the cloud uses the photometric depth "
                                 "maps, which are not checked against each other and give a noisier cloud")
                log.warning("dense: %s", notes[-1])
        else:
            fused_refs = self._pass(r, ws, refs, kind, req,
                                    {**common, ("PatchMatchStereo.geom_consistency",): plan.geom_consistency,
                                     ("PatchMatchStereo.num_iterations",): plan.num_iterations,
                                     ("PatchMatchStereo.allow_missing_files",): bool(plan.geom_consistency
                                                                                     and partial)},
                                    (0.05, 0.9), notes, passes=None)
        seconds["patch_match_s"] = round(time.perf_counter() - t0, 1)
        if not fused_refs:
            raise ColmapError("COLMAP PatchMatch wrote no depth map; the images may overlap too little, "
                              f"see {ws.parent / 'colmap_dense.log'}")
        write_fusion_cfg(stereo, fused_refs)
        fused = ws / "fused.ply"
        timed("fusion_s", "stereo_fusion", {"workspace_path": ws, "workspace_format": "COLMAP",
                            "input_type": kind, "output_path": fused},
          {("StereoFusion.min_num_pixels",): plan.min_num_pixels,
           ("StereoFusion.num_threads",): inp.threads}, span=(0.9, 1.0))
        xyz, rgb, _ = read_ply(fused)
        xyz = inp.transform.apply(xyz)
        info = {"engine": "colmap", "points": int(len(xyz)), "preset": plan.preset,
                "image_size": plan.max_image_size, "depth_maps": len(fused_refs),
                "depth_maps_planned": planned, "images": len(names), "gpu_jobs": gpus,
                "resumed": resumed, "fused_maps": kind, **seconds}
        if notes:
            info["warnings"] = notes
        return DenseResult(xyz, rgb, info)

    def _pass(self, r, ws, expected: list[str], kind: str, req, opts, span, notes: list[str],
              passes: int | None = 1) -> list[str]:
        """One PatchMatch run; the images of ``expected`` whose maps of ``kind`` exist afterwards.

        A COLMAP run that stops with an error after writing every map is taken
        as done. Otherwise it runs once more with one GPU job when it had
        several (COLMAP skips the maps that exist). :class:`_PassFailed` holds
        what was done when that fails too.
        """
        gpu_key = ("PatchMatchStereo.gpu_index",)
        try:
            r("patch_match_stereo", req, opts, span=span, passes=passes)
        except ColmapError as exc:
            if exc.code is None:  # not a program that stopped: COLMAP missing, cancelled, ...
                raise
            done = maps_done(ws, expected, kind)
            reason = describe_exit(exc.code)
            if len(done) == len(expected):
                log.warning("COLMAP PatchMatch (%s pass) stopped with %s after writing all %d depth maps; "
                            "going on with them", kind, reason, len(done))
                return done
            jobs = str(opts.get(gpu_key, "-1")).split(",")
            if len(jobs) > 1:
                log.warning("COLMAP PatchMatch (%s pass) stopped with %s after %d of %d depth maps; "
                            "running the rest with one GPU job", kind, reason, len(done), len(expected))
                try:
                    r("patch_match_stereo", req, {**opts, gpu_key: jobs[0]}, span=span, passes=passes)
                except ColmapError as exc2:
                    if exc2.code is None:
                        raise
                    exc = exc2
                else:
                    notes.append(f"the {kind} pass needed a second run with one GPU job")
                    return maps_done(ws, expected, kind)
            done = maps_done(ws, expected, kind)
            if len(done) == len(expected):
                return done
            raise _PassFailed(kind, done, expected, exc) from exc
        return maps_done(ws, expected, kind)


class _PassFailed(ColmapError):
    """A PatchMatch pass that stopped with some depth maps missing, after its second run."""

    def __init__(self, kind: str, done: list[str], expected: list[str], cause: ColmapError):
        self.kind, self.done, self.expected = kind, done, expected
        self.reason = describe_exit(cause.code) if cause.code is not None else str(cause)
        last = f"; last messages: {' | '.join(cause.messages)}" if cause.messages else ""
        super().__init__(
            f"dense matching stopped in the {kind} pass of COLMAP PatchMatch with depth maps for {len(done)} of "
            f"{len(expected)} images: {self.reason}{last}. Setting [dense] workers = 1, a faster preset or a "
            "smaller resolution may help", command=cause.command, code=cause.code, messages=cause.messages)


def _check_undistorted(ws, names: list[str], r) -> None:
    """Every image of the model must have an undistorted copy; COLMAP only warns when it cannot read one."""
    folder = ws / "images"
    if not folder.is_dir():
        return
    missing = [n for n in names if not (folder / n).is_file()]
    if missing:
        log_path = getattr(r, "log_path", None)
        raise ColmapError(
            f"COLMAP could not read {len(missing)} of the {len(names)} images for dense matching "
            f"(first: {missing[0]}); the photos may have moved, been renamed or be damaged"
            + (f"; see {log_path}" if log_path else ""))


@DENSE_BACKENDS.register("hybrid")
class HybridDense:
    """Nadir and oblique images in one block: SGM for the nadir part, PatchMatch for the rest.

    Semi-global matching is fast and accurate on near-vertical pairs; tilted
    views of facades need PatchMatch. The nadir images still serve as source
    images for the oblique depth maps, and the two clouds are joined.
    """

    name = "hybrid"

    def __init__(self, colmap: ColmapDense | None = None, sgm=None, max_tilt_deg: float = 20.0):
        self.colmap = colmap
        self.sgm = sgm
        self.max_tilt_deg = max_tilt_deg

    def run(self, inp: DenseInput, cfg: DenseSection) -> DenseResult:
        from topolux.dense.sgm import SgmDense, split_views

        nadir, oblique = split_views(inp.recon, self.max_tilt_deg)
        progress = inp.extra.get("progress") or (lambda *_a, **_k: None)
        share = len(oblique) / max(1, len(nadir) + len(oblique))
        parts, xyzs, rgbs = {}, [], []

        def part(lo, hi):
            return lambda f, msg="": progress(lo + (hi - lo) * float(f), msg)

        if oblique:
            extra = {**inp.extra, "ref_names": [inp.recon.images[i].name for i in oblique],
                     "progress": part(0.0, share)}
            res = (self.colmap or ColmapDense()).run(replace(inp, extra=extra), cfg)
            parts["colmap"] = res.info
            xyzs.append(res.xyz)
            rgbs.append(res.rgb)
        if len(nadir) >= 2:
            extra = {**inp.extra, "sgm_images": nadir, "progress": part(share, 1.0)}
            try:
                res = (self.sgm or SgmDense()).run(replace(inp, extra=extra), cfg)
            except RuntimeError as exc:  # too few nadir pairs: the PatchMatch cloud covers the area
                log.warning("SGM on the nadir images: %s", exc)
            else:
                parts["sgm"] = res.info
                xyzs.append(res.xyz)
                rgbs.append(res.rgb)
        if not xyzs:
            raise RuntimeError("dense matching found nothing to match in the nadir or the oblique images")
        xyz = np.concatenate([np.asarray(x, np.float64).reshape(-1, 3) for x in xyzs])
        rgb = None
        if all(c is not None for c in rgbs):
            rgb = np.concatenate([np.asarray(c, np.uint8).reshape(-1, 3) for c in rgbs])
        info = {"engine": "hybrid", "points": int(len(xyz)), "preset": cfg.preset,
                "nadir_images": len(nadir), "oblique_images": len(oblique), "parts": parts}
        if "colmap" in parts:
            info["depth_maps"] = parts["colmap"].get("depth_maps")
            info["image_size"] = parts["colmap"].get("image_size")
            info["patchmatch_points"] = parts["colmap"].get("points")
        if "sgm" in parts:
            info["pairs"] = parts["sgm"].get("pairs")
            info["sgm_points"] = parts["sgm"].get("points")
        return DenseResult(xyz, rgb, {k: v for k, v in info.items() if v is not None})


def _share(plan) -> float:
    """Part of the PatchMatch time that the photometric pass takes."""
    geo = GEOM_COST * plan.geom_iterations if plan.geom_consistency else 0.0
    return plan.num_iterations / (plan.num_iterations + geo)


def central_views(recon, names: list[str], n: int) -> list[str]:
    """The ``n`` images nearest the middle of the block (for timing a few depth maps)."""
    by_name = {im.name: i for i, im in recon.images.items()}
    have = [x for x in names if by_name.get(x) in recon.poses]
    if len(have) <= n:
        return have or names[:n]
    c = np.array([recon.poses[by_name[x]].center for x in have])
    d = np.linalg.norm(c[:, :2] - np.median(c[:, :2], axis=0), axis=1)
    pick = set(np.argsort(d)[:n].tolist())
    return [x for k, x in enumerate(have) if k in pick]


from topolux.dense import sgm as _sgm  # noqa: E402,F401  (registers the SGM engine)
