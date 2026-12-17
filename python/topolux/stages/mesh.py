"""Mesh stage: surface mesh with a multi-view texture atlas."""

from __future__ import annotations

import logging

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import MESH_BACKENDS, STAGES
from topolux.io.cloudsource import PointSource, load_thinned
from topolux.mesh import engines as _engines  # noqa: F401  (registers the built-in engines)
from topolux.mesh.engines import MeshInput
from topolux.mesh.mesh import write_obj, write_ply
from topolux.mesh.texture import texture_mesh
from topolux.raster import tiles
from topolux.stages._util import image_root

log = logging.getLogger(__name__)
# working bytes per point while meshing (normals, neighbours, the octree of the reconstruction)
MESH_BYTES_PER_POINT = 600

OBLIQUE_SHARE = 0.2  # share of tilted photos from which ``auto`` meshes the dense cloud in 3D


def pick_mesh_backend(name: str, recon: Reconstruction, have_cloud: bool, have_dsm: bool) -> str:
    """Mesh engine for ``backend = "auto"``.

    Nadir flights get the 2.5D mesh of the DSM. Blocks where a fifth or more
    of the photos look obliquely (oblique heads, mixed nadir and oblique
    flights) get the full 3D Poisson surface of the dense cloud, so walls and
    eaves can be drawn on the textured mesh.
    """
    if name != "auto":
        return name
    from topolux.dense.sgm import nadir_share

    share = nadir_share(recon)
    oblique = recon.frame.is_georeferenced and recon.registered_ids and 1.0 - share >= OBLIQUE_SHARE
    if have_cloud and (oblique or not have_dsm):
        return "poisson"
    return "dsm"


@STAGES.register("mesh")
class MeshStage(BaseStage):
    name = "mesh"
    version = "4"
    requires = ("oriented",)
    optional_requires = ("dsm_grid", "dense_cloud")
    provides = ("mesh", "mesh_ply")
    config_sections = ("mesh",)

    def input_signature(self, cfg):
        # the texture follows the orthophoto resolution when mesh.texel_size is 0
        return {"ortho_resolution": cfg.ortho.resolution} if not cfg.mesh.texel_size else None

    def enabled(self, cfg) -> bool:
        # the DSM mesh needs the DSM; Poisson meshes the dense cloud alone (close-range projects)
        if cfg.mesh.backend == "auto":
            return cfg.mesh.enabled and (cfg.dsm.enabled or cfg.dense.enabled)
        return cfg.mesh.enabled and (cfg.dsm.enabled or cfg.mesh.backend != "dsm")

    def run(self, ctx):
        cfg = ctx.config
        m = cfg.mesh
        recon = Reconstruction.load(ctx.artifact("oriented"))
        dsm = spec = None
        if ctx.has("dsm_grid"):
            dsm, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        out = ctx.stage_dir(self.name)
        cloud = colors = None
        backend = pick_mesh_backend(m.backend, recon, ctx.has("dense_cloud"), dsm is not None)
        if backend != "dsm" and ctx.has("dense_cloud"):
            # surface reconstruction needs the points together: as many as the budget allows
            cloud, colors = load_thinned(PointSource.open(ctx.artifact("dense_cloud")), MESH_BYTES_PER_POINT,
                                         "Meshing")
        engine = MESH_BACKENDS.get(backend)
        engine = engine() if isinstance(engine, type) else engine
        centers = np.array([recon.poses[i].center for i in recon.registered_ids], np.float64).reshape(-1, 3)
        inp = MeshInput(dsm, spec, out, cloud, colors, ctx.threads, {"colmap": cfg.sfm.colmap, "centers": centers})
        ctx.progress(0.0, f"meshing ({backend})")
        mesh = engine.run(inp, m)
        log.info("mesh: %d vertices, %d faces", mesh.n_vertices, mesh.n_faces)
        off = tuple(float(x) for x in recon.frame.offset)
        texture = None
        if m.texture == "views" and mesh.n_faces:
            ctx.progress(0.2, "texturing")
            texel = m.texel_size or cfg.ortho.resolution or (spec.res if spec is not None else 0.0)
            texture = texture_mesh(mesh, recon, image_root(cfg), m.texture_scale, m.page_size,
                                   prefetch=min(ctx.threads, 8), texel_size=texel)
        obj = out / "mesh.obj"
        write_obj(obj, mesh, texture, offset=off)
        comments = [f"crs {recon.frame.crs}", "offset " + " ".join(map(repr, off))]
        ply = write_ply(out / "mesh.ply", mesh, comments=comments)
        ctx.metrics[self.name] = {
            "backend": backend, "vertices": mesh.n_vertices, "faces": mesh.n_faces, "area_m2": mesh.area(),
            **({k: v for k, v in texture.info.items() if k != "faces"} if texture else {}),
        }
        return {"mesh": obj, "mesh_ply": ply}
