"""3D Tiles stage: the textured mesh as one glTF binary file and as OGC 3D Tiles, the point cloud
as 3D Tiles, for web maps and 3D viewers (``[tiles3d]``).

Runs after the mesh and the point clouds, so changing these settings never repeats them.
"""

from __future__ import annotations

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.export import web
from topolux.stages._util import write_json

CLOUDS = {"classified": "classified_las", "dense": "dense_las", "ground": "ground_las"}


def cloud_artifact(ctx, choice: str) -> str | None:
    if choice != "auto":
        return CLOUDS[choice] if ctx.has(CLOUDS[choice]) else None
    for name in ("classified_las", "dense_las"):
        if ctx.has(name):
            return name
    return None


@STAGES.register("tiles3d")
class Tiles3dStage(BaseStage):
    name = "tiles3d"
    version = "1"
    requires = ("oriented",)
    optional_requires = ("mesh", "dense_las", "ground_las", "classified_las")
    provides = ("tiles3d",)
    config_sections = ("tiles3d",)

    def enabled(self, cfg) -> bool:
        t = cfg.tiles3d
        return t.enabled and (t.glb or t.mesh or t.cloud)

    def run(self, ctx):
        t = ctx.config.tiles3d
        frame = Reconstruction.load(ctx.artifact("oriented")).frame
        out = ctx.stage_dir(self.name)
        source = cloud_artifact(ctx, t.cloud_source)
        summary = web.export(
            out, frame.crs, mesh_path=ctx.artifact("mesh") if ctx.has("mesh") else None, offset=frame.offset,
            cloud_path=ctx.artifact(source) if source else None, glb=t.glb, mesh=t.mesh, cloud=t.cloud,
            faces_per_tile=t.faces_per_tile, page_size=t.page_size, jpeg_quality=t.jpeg_quality,
            progress=ctx.progress, threads=ctx.threads)
        index = write_json(out / "tiles3d.json", summary)
        ctx.metrics[self.name] = summary
        return {"tiles3d": index}
