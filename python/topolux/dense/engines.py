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
    gpu_index,
    make_plan,
    model_fingerprint,
    prepare_workspace,
    read_stereo_cfg,
    select_views,
    worker_memory_mb,
    write_stereo_cfg,
)
from topolux.io.pointcloud import read_ply
from topolux.raster.dsm import ground_sampling_distance
from topolux.sfm.colmap import ColmapError, ColmapRunner, colmap_runner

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
        t0 = time.perf_counter()
        if plan.geom_consistency and plan.geom_iterations != plan.num_iterations:
            # photometric maps first, unfiltered as COLMAP does it; the geometric run then skips them
            # (they exist) and refines each map with its own number of iterations
            r("patch_match_stereo", req,
              {**common, ("PatchMatchStereo.geom_consistency",): False, ("PatchMatchStereo.filter",): False,
               ("PatchMatchStereo.num_iterations",): plan.num_iterations},
              span=(0.05, 0.05 + 0.85 * _share(plan)), passes=1)
            r("patch_match_stereo", req,
              {**common, ("PatchMatchStereo.geom_consistency",): True,
               ("PatchMatchStereo.num_iterations",): plan.geom_iterations,
               # with view selection some source images have no depth map for the geometric pass
               ("PatchMatchStereo.allow_missing_files",): len(refs) < len(names)},
              span=(0.05 + 0.85 * _share(plan), 0.9), passes=1)
        else:
            r("patch_match_stereo", req,
              {**common, ("PatchMatchStereo.geom_consistency",): plan.geom_consistency,
               ("PatchMatchStereo.num_iterations",): plan.num_iterations,
               ("PatchMatchStereo.allow_missing_files",): bool(plan.geom_consistency and len(refs) < len(names))},
              span=(0.05, 0.9))
        seconds["patch_match_s"] = round(time.perf_counter() - t0, 1)
        fused = ws / "fused.ply"
        timed("fusion_s", "stereo_fusion", {"workspace_path": ws, "workspace_format": "COLMAP",
                            "input_type": "geometric" if plan.geom_consistency else "photometric",
                            "output_path": fused},
          {("StereoFusion.min_num_pixels",): plan.min_num_pixels,
           ("StereoFusion.num_threads",): inp.threads}, span=(0.9, 1.0))
        xyz, rgb, _ = read_ply(fused)
        xyz = inp.transform.apply(xyz)
        return DenseResult(xyz, rgb, {"engine": "colmap", "points": int(len(xyz)), "preset": plan.preset,
                                      "image_size": plan.max_image_size, "depth_maps": len(refs),
                                      "depth_maps_planned": planned, "images": len(names), "gpu_jobs": gpus,
                                      "resumed": resumed, **seconds})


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
