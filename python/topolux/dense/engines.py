"""Built-in dense engines."""

from __future__ import annotations

import logging

from topolux.core.config import DenseSection
from topolux.core.registry import DENSE_BACKENDS
from topolux.dense.base import DenseInput, DenseResult
from topolux.io.pointcloud import read_ply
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
    """COLMAP PatchMatch stereo and fusion (needs a CUDA build of COLMAP)."""

    name = "colmap"

    def __init__(self, runner: ColmapRunner | None = None, colmap: str = "colmap"):
        self.runner = runner
        self.colmap = colmap

    def run(self, inp: DenseInput, cfg: DenseSection) -> DenseResult:
        if inp.engine_model is None:
            raise ColmapError("COLMAP dense matching needs the COLMAP sparse model; run SfM with COLMAP")
        ws = inp.workdir / "colmap_dense"
        ws.mkdir(parents=True, exist_ok=True)
        r = self.runner or colmap_runner(inp.extra.get("colmap", self.colmap), inp.workdir / "colmap_dense.log",
                                         auto_download=False)
        if not r.gpu_usable():
            raise ColmapError(
                "COLMAP PatchMatch stereo needs a CUDA build of COLMAP and an NVIDIA GPU; "
                "set dense.backend = \"sparse\" to continue without a GPU"
            )
        r("image_undistorter",
          {"image_path": inp.image_dir, "input_path": inp.engine_model, "output_path": ws, "output_type": "COLMAP"},
          {("max_image_size",): cfg.max_image_size}, span=(0.0, 0.05))
        r("patch_match_stereo", {"workspace_path": ws, "workspace_format": "COLMAP"},
          {("PatchMatchStereo.geom_consistency",): cfg.geom_consistency,
           ("PatchMatchStereo.max_image_size",): cfg.max_image_size}, span=(0.05, 0.9))
        fused = ws / "fused.ply"
        r("stereo_fusion", {"workspace_path": ws, "workspace_format": "COLMAP",
                            "input_type": "geometric" if cfg.geom_consistency else "photometric",
                            "output_path": fused},
          {("StereoFusion.min_num_pixels",): cfg.min_num_pixels,
           ("StereoFusion.num_threads",): inp.threads}, span=(0.9, 1.0))
        xyz, rgb, _ = read_ply(fused)
        xyz = inp.transform.apply(xyz)
        return DenseResult(xyz, rgb, {"engine": "colmap", "points": int(len(xyz))})
