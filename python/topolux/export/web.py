"""Web and 3D viewer files of a mesh and a point cloud: one GLB file and 3D Tiles tilesets.

Used by the ``tiles3d`` stage of a project and by ``topolux tiles`` for files made anywhere.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux.export import tiles3d
from topolux.export.gltf import GlbWriter, mesh_primitives, to_y_up

log = logging.getLogger(__name__)


def mesh_glb(path, mesh, uv, page, page_files, crs: str | None, offset) -> Path:
    """The whole mesh as one GLB: y up, around the centre of its box; the coordinate system and the
    true coordinates of the file's origin are kept in ``asset.extras``."""
    V = mesh.vertices
    center = np.round((V.min(axis=0) + V.max(axis=0)) / 2, 3) if len(V) else np.zeros(3)
    origin = center + np.asarray(offset, np.float64)
    gw = GlbWriter({"crs": crs or "", "origin": [float(x) for x in origin],
                    "axes": "x east, y up, z south (x, y, z of the file = E, U, -N from origin)"})
    pos = to_y_up(V - center).astype(np.float32)
    if uv is not None and page_files:
        pages = []
        for f in page_files:
            data = Path(f).read_bytes()
            pages.append((data, "image/png" if Path(f).suffix.lower() == ".png" else "image/jpeg"))
        guv = uv.copy()
        guv[..., 1] = 1.0 - guv[..., 1]
        prims = mesh_primitives(gw, pos, mesh.faces, uv=guv, page=page, pages=pages)
    else:
        prims = mesh_primitives(gw, pos, mesh.faces, colors=mesh.colors)
    gw.mesh(prims, name="mesh")
    return gw.write(path)


def mesh_offset(obj_path) -> np.ndarray:
    """The offset an OBJ file written by Topolux keeps in ``<name>_offset.xyz`` (zero without one)."""
    p = Path(obj_path)
    f = p.with_name(f"{p.stem}_offset.xyz")
    if f.is_file():
        vals = [float(x) for x in f.read_text().split()[:3]]
        if len(vals) == 3:
            return np.array(vals)
    return np.zeros(3)


def export(out_dir, crs: str | None, mesh_path=None, offset=None, cloud_path=None, glb: bool = True,
           mesh: bool = True, cloud: bool = True, faces_per_tile: int = 50_000, page_size: int = 2048,
           jpeg_quality: int = 85, progress=None, threads: int = 0) -> dict:
    """Write ``mesh.glb``, ``mesh/tileset.json`` and ``cloud/tileset.json`` into ``out_dir``.

    ``mesh_path`` is an OBJ file (with its texture, or vertex colours) whose coordinates plus
    ``offset`` (default: its ``_offset.xyz`` file) are in ``crs``; ``cloud_path`` a LAS, LAZ or PLY
    file in ``crs``. Without a coordinate system that can be placed on the Earth only the GLB file is
    written. Returns a summary of what was written.
    """
    from topolux.io.cloudsource import PointSource
    from topolux.mesh.mesh import read_obj_textured

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = progress or (lambda f, msg="": None)
    placed = tiles3d.usable(crs)
    summary: dict = {}
    if (mesh or cloud) and not placed:
        log.warning("3D Tiles need a coordinate system that can be placed on the Earth; this one is %s, "
                    "so only the GLB file is written", crs or "not known")
        summary["tilesets"] = "no coordinate system"
    if mesh_path and (glb or (mesh and placed)):
        off = mesh_offset(mesh_path) if offset is None else np.asarray(offset, np.float64)
        report(0.0, "reading the mesh")
        m, uv, page, files = read_obj_textured(mesh_path)
        if glb and m.n_faces:
            f = mesh_glb(out / "mesh.glb", m, uv, page, files, crs, off)
            summary["glb"] = {"file": f.name, "faces": m.n_faces, "mb": round(f.stat().st_size / 1e6, 1)}
        if mesh and placed and m.n_faces:
            center = (m.vertices.min(axis=0) + m.vertices.max(axis=0)) / 2
            frame = tiles3d.EarthFrame(crs, off, center)
            summary["mesh"] = tiles3d.mesh_tileset(
                out / "mesh", m.vertices, m.faces, frame, uv, page, files, m.colors,
                faces_per_tile=faces_per_tile, page_size=page_size, quality=jpeg_quality,
                progress=lambda f, msg="": report(0.1 + 0.5 * f, msg), threads=threads)
        del m, uv, page
    if cloud and placed and cloud_path:
        summary["cloud"] = {"source": Path(cloud_path).name, **tiles3d.cloud_tileset(
            out / "cloud", PointSource.open(cloud_path), crs, out,
            progress=lambda f, msg="": report(0.6 + 0.4 * f, msg))}
    report(1.0, "done")
    return summary
