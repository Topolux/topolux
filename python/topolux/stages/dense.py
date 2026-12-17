"""Dense stage: dense point cloud in the georeferenced frame."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux.core.memory import config_budget
from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import DENSE_BACKENDS, STAGES
from topolux.dense.base import DenseInput
from topolux.georef.helmert import Similarity
from topolux.io.pointcloud import write_las, write_ply
from topolux.sfm.colmap import ColmapError, colmap_runner
from topolux.sfm.colmap_model import write_model_txt
from topolux.stages._util import file_signature, image_root, read_json, write_json

log = logging.getLogger(__name__)


NADIR_SHARE = 0.8  # share of near-vertical images that makes a block a nadir survey
MIXED_SHARE = 0.1  # below this share of nadir images a block is all oblique or close range


def pick_backend(name: str, colmap: str, engine_model, recon: Reconstruction | None = None,
                 preset: str = "balanced") -> str:
    """Dense engine for ``backend = "auto"``.

    Nadir surveys use semi-global matching (``sgm``): it runs on the CPU and
    takes minutes where PatchMatch takes most of an hour. With a CUDA build of
    COLMAP, the ``quality`` preset and oblique or close-range blocks use
    COLMAP PatchMatch, and blocks that mix nadir and oblique images use both
    (``hybrid``: SGM for the nadir images, PatchMatch for the oblique ones).
    Without CUDA every block uses SGM. Without tie points the sparse cloud is
    all there is.
    """
    if name != "auto":
        return name
    from topolux.dense.sgm import nadir_share

    have_points = recon is None or (len(recon.points) > 0 and len(recon.poses) >= 2)
    share = nadir_share(recon) if recon is not None and have_points else 0.0
    if recon is not None and have_points and preset != "quality" and share >= NADIR_SHARE:
        return "sgm"
    if engine_model is not None:
        try:
            if colmap_runner(colmap, auto_download=False).gpu_usable():
                return "hybrid" if preset != "quality" and MIXED_SHARE <= share < NADIR_SHARE else "colmap"
        except (ColmapError, OSError):
            pass
    if have_points and _has_opencv():
        log.info("No CUDA build of COLMAP or no NVIDIA GPU: dense matching runs SGM on the CPU")
        return "sgm"
    log.warning("No tie points to match from: the dense cloud is the sparse tie points")
    return "sparse"


def _has_opencv() -> bool:
    try:
        import cv2  # noqa: F401
    except ImportError:
        return False
    return True


@STAGES.register("dense")
class DenseStage(BaseStage):
    name = "dense"
    version = "1"
    requires = ("oriented", "accuracy_final")
    optional_requires = ("sfm_info",)
    provides = ("dense_cloud", "dense_las")
    scratch = ("work",)  # undistorted photos, depth maps, the exported model
    config_sections = ("dense",)

    def enabled(self, cfg) -> bool:
        return cfg.dense.enabled

    def input_signature(self, cfg):
        from topolux.vector.boundary import boundary_signature

        area = boundary_signature(cfg)
        if cfg.project.masks is None:
            return None if area is None else {"boundary": area}
        root = cfg.resolve(cfg.project.masks)
        sig = [str(root), file_signature(*sorted(root.rglob("*.png")))] if root.is_dir() else [str(root)]
        return sig if area is None else {"masks": sig, "boundary": area}

    def run(self, ctx):
        import topolux.dense.engines  # noqa: F401  (registers the built-in engines)

        cfg = ctx.config
        out = ctx.stage_dir(self.name)
        (out / "work").mkdir(exist_ok=True)
        inp, recon = build_input(cfg, ctx.artifacts, out / "work", ctx.threads, {"progress": ctx.progress})
        name = pick_backend(cfg.dense.backend, cfg.sfm.colmap, inp.engine_model, recon, cfg.dense.preset)
        engine = DENSE_BACKENDS.get(name)
        engine = engine() if isinstance(engine, type) else engine
        res = engine.run(inp, cfg.dense)
        xyz = np.asarray(res.xyz, np.float64)
        rgb = res.rgb
        removed = 0
        if cfg.project.masks is not None and len(xyz):
            from topolux.closerange.masks import filter_points

            ctx.progress(0.95, "removing masked points")
            keep = filter_points(xyz, recon, cfg.resolve(cfg.project.masks))
            removed = int((~keep).sum())
            xyz = xyz[keep]
            rgb = None if rgb is None else np.asarray(rgb)[keep]
            log.info("masks removed %d dense points", removed)
        outside = 0
        if cfg.project.boundary is not None and len(xyz):
            from topolux.vector.boundary import project_boundary

            keep = project_boundary(cfg, recon.frame).contains(xyz)
            outside = int((~keep).sum())
            xyz = xyz[keep]
            rgb = None if rgb is None else np.asarray(rgb)[keep]
            log.info("processing area removed %d dense points", outside)
        ply = out / "cloud.ply"
        write_ply(ply, xyz.astype(np.float32), rgb, comments=[f"offset {' '.join(map(str, recon.frame.offset))}",
                                                                   f"crs {recon.frame.crs}"])
        las = out / "cloud.las"
        off = np.asarray(recon.frame.offset)
        write_las(las, xyz, rgb, offset=off)
        write_json(out / "frame.json", recon.frame.to_dict())
        ctx.metrics[self.name] = {"engine": name, "points": int(len(xyz)),
                                  **({"masked_points": removed} if cfg.project.masks is not None else {}),
                                  **({"outside_area_points": outside} if cfg.project.boundary is not None else {}), **{
            k: v for k, v in res.info.items() if isinstance(v, (int, float, str, bool))}}
        log.info("dense cloud: %d points (%s)", len(xyz), name)
        return {"dense_cloud": ply, "dense_las": las}


def build_input(cfg, artifacts: dict, workdir: Path, threads: int, extra: dict | None = None):
    """Dense input from the artifacts of the oriented model: (DenseInput, Reconstruction)."""
    recon = Reconstruction.load(Path(artifacts["oriented"]))
    acc = read_json(Path(artifacts["accuracy_final"]))
    sfm_info = artifacts.get("sfm_info")
    info = read_json(Path(sfm_info)) if sfm_info and Path(sfm_info).exists() else {}
    engine_model = Path(info["colmap_model"]) if info.get("colmap_model") else None
    if acc.get("adjusted") or info.get("models", 1) > 1:
        # the adjusted model, or the main model with further models joined, replaces the SfM model:
        # export it, no transform needed
        sim = Similarity.identity()
        if engine_model is not None:
            engine_model = Path(workdir) / "oriented_model"
            write_model_txt(recon, engine_model)
    else:
        sim = Similarity.from_dict(acc["transform"])
    inp = DenseInput(recon, sim, image_root(cfg), Path(workdir), engine_model, threads,
                     {"colmap": cfg.sfm.colmap, "memory_budget": config_budget(cfg), **(extra or {})})
    return inp, recon
