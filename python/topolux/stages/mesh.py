"""Mesh stage: surface mesh with a multi-view texture atlas."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import MESH_BACKENDS, STAGES
from topolux.io.pointcloud import read_ply as read_cloud
from topolux.mesh import engines as _engines  # noqa: F401  (registers the built-in engines)
from topolux.mesh.engines import MeshInput
from topolux.mesh.mesh import write_obj, write_ply
from topolux.mesh.texture import texture_mesh
from topolux.raster import tiles
from topolux.stages._util import image_root

log = logging.getLogger(__name__)


@STAGES.register("mesh")
class MeshStage(BaseStage):
    name = "mesh"
    version = "1"
    requires = ("oriented", "dsm_grid")
    optional_requires = ("dense_cloud",)
    provides = ("mesh", "mesh_ply")
    config_sections = ("mesh",)

    def enabled(self, cfg) -> bool:
        return cfg.mesh.enabled and cfg.dsm.enabled

    def run(self, ctx):
        cfg = ctx.config
        m = cfg.mesh
        recon = Reconstruction.load(ctx.artifact("oriented"))
        dsm, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        out = ctx.stage_dir(self.name)
        cloud = colors = None
        if m.backend != "dsm" and ctx.has("dense_cloud"):
            xyz, colors, _ = read_cloud(ctx.artifact("dense_cloud"))
            cloud = np.asarray(xyz, np.float64)
        engine = MESH_BACKENDS.get(m.backend)
        engine = engine() if isinstance(engine, type) else engine
        inp = MeshInput(dsm, spec, out, cloud, colors, ctx.threads, {"colmap": cfg.sfm.colmap})
        ctx.progress(0.0, f"meshing ({m.backend})")
        mesh = engine.run(inp, m)
        log.info("mesh: %d vertices, %d faces", mesh.n_vertices, mesh.n_faces)
        off = tuple(float(x) for x in recon.frame.offset)
        texture = None
        if m.texture == "views" and mesh.n_faces:
            ctx.progress(0.2, "texturing")
            texture = texture_mesh(mesh, recon, image_root(cfg), m.texture_scale, m.page_size,
                                   prefetch=min(ctx.threads, 8))
        obj = out / "mesh.obj"
        write_obj(obj, mesh, texture, offset=off)
        comments = [f"crs {recon.frame.crs}", "offset " + " ".join(map(repr, off))]
        ply = write_ply(out / "mesh.ply", mesh, comments=comments)
        ctx.metrics[self.name] = {
            "backend": m.backend, "vertices": mesh.n_vertices, "faces": mesh.n_faces, "area_m2": mesh.area(),
            **({k: v for k, v in texture.info.items() if k != "faces"} if texture else {}),
        }
        return {"mesh": obj, "mesh_ply": ply}
