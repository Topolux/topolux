"""Dense stage: dense point cloud in the georeferenced frame."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import DENSE_BACKENDS, STAGES
from topolux.dense.base import DenseInput
from topolux.georef.helmert import Similarity
from topolux.io.pointcloud import write_las, write_ply
from topolux.sfm.colmap import ColmapError, colmap_runner
from topolux.sfm.colmap_model import write_model_txt
from topolux.stages._util import image_root, read_json, write_json

log = logging.getLogger(__name__)


def pick_backend(name: str, colmap: str, engine_model) -> str:
    if name != "auto":
        return name
    if engine_model is None:
        return "sparse"
    try:
        if colmap_runner(colmap, auto_download=False).gpu_usable():
            return "colmap"
    except (ColmapError, OSError):
        pass
    log.warning("No CUDA build of COLMAP or no NVIDIA GPU: the dense cloud falls back to the sparse tie points")
    return "sparse"


@STAGES.register("dense")
class DenseStage(BaseStage):
    name = "dense"
    version = "1"
    requires = ("oriented", "accuracy_final")
    optional_requires = ("sfm_info",)
    provides = ("dense_cloud", "dense_las")
    config_sections = ("dense",)

    def enabled(self, cfg) -> bool:
        return cfg.dense.enabled

    def run(self, ctx):
        import topolux.dense.engines  # noqa: F401  (registers the built-in engines)

        cfg = ctx.config
        recon = Reconstruction.load(ctx.artifact("oriented"))
        acc = read_json(ctx.artifact("accuracy_final"))
        info = read_json(ctx.artifact("sfm_info")) if ctx.has("sfm_info") else {}
        engine_model = Path(info["colmap_model"]) if info.get("colmap_model") else None
        name = pick_backend(cfg.dense.backend, cfg.sfm.colmap, engine_model)
        engine = DENSE_BACKENDS.get(name)
        engine = engine() if isinstance(engine, type) else engine
        out = ctx.stage_dir(self.name)
        if acc.get("adjusted"):
            # the adjusted model replaces the SfM model: export it, no transform needed
            sim = Similarity.identity()
            if engine_model is not None:
                engine_model = out / "work" / "oriented_model"
                write_model_txt(recon, engine_model)
        else:
            sim = Similarity.from_dict(acc["transform"])
        inp = DenseInput(recon, sim, image_root(cfg), out / "work", engine_model, ctx.threads,
                         {"colmap": cfg.sfm.colmap})
        (out / "work").mkdir(exist_ok=True)
        res = engine.run(inp, cfg.dense)
        xyz = np.asarray(res.xyz, np.float64)
        ply = out / "cloud.ply"
        write_ply(ply, xyz.astype(np.float32), res.rgb, comments=[f"offset {' '.join(map(str, recon.frame.offset))}",
                                                                   f"crs {recon.frame.crs}"])
        las = out / "cloud.las"
        off = np.asarray(recon.frame.offset)
        write_las(las, xyz, res.rgb, offset=off)
        write_json(out / "frame.json", recon.frame.to_dict())
        ctx.metrics[self.name] = {"engine": name, "points": int(len(xyz)), **{
            k: v for k, v in res.info.items() if isinstance(v, (int, float, str, bool))}}
        log.info("dense cloud: %d points (%s)", len(xyz), name)
        return {"dense_cloud": ply, "dense_las": las}
