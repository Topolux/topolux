"""Built-in meshing engines (``topolux.mesh`` registry).

An engine returns a :class:`~topolux.mesh.mesh.Mesh` in the stored frame of
the reconstruction (true coordinates minus the frame offset).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from topolux.core.config import MeshSection
from topolux.core.registry import MESH_BACKENDS
from topolux.mesh.from_dsm import mesh_from_dsm
from topolux.mesh.mesh import Mesh, read_ply
from topolux.raster.grid import GridSpec
from topolux.sfm.colmap import ColmapError, ColmapRunner, colmap_runner

log = logging.getLogger(__name__)


@dataclass
class MeshInput:
    dsm: np.ndarray  # DSM grid (may be a memory map)
    spec: GridSpec
    workdir: Path
    cloud: np.ndarray | None = None  # dense cloud (N, 3)
    colors: np.ndarray | None = None
    threads: int = 1
    extra: dict = field(default_factory=dict)


@runtime_checkable
class MeshBackend(Protocol):
    name: str

    def run(self, inp: MeshInput, cfg: MeshSection) -> Mesh: ...


@MESH_BACKENDS.register("dsm")
class DsmMesher:
    """2.5D mesh of the DSM: fast and robust, one height per ground position."""

    name = "dsm"

    def run(self, inp: MeshInput, cfg: MeshSection) -> Mesh:
        return mesh_from_dsm(inp.dsm, inp.spec, max_faces=cfg.max_faces)


def dsm_normals(xyz: np.ndarray, dsm: np.ndarray, spec: GridSpec) -> np.ndarray:
    """Upward point normals from the DSM slope (aerial clouds face the sky)."""
    g = np.asarray(dsm, np.float32)
    gy, gx = np.gradient(np.where(np.isfinite(g), g, np.nanmean(g) if np.isfinite(g).any() else 0.0))
    c = np.clip(((xyz[:, 0] - spec.x_left) / spec.res).astype(np.int64), 0, spec.ncols - 1)
    r = np.clip(((spec.y_top - xyz[:, 1]) / spec.res).astype(np.int64), 0, spec.nrows - 1)
    dzdx = gx[r, c] / spec.res
    dzdy = -gy[r, c] / spec.res  # rows run south
    n = np.stack([-dzdx, -dzdy, np.ones_like(dzdx)], 1)
    return (n / np.linalg.norm(n, axis=1, keepdims=True)).astype(np.float32)


def write_oriented_ply(path: Path, xyz: np.ndarray, normals: np.ndarray, rgb: np.ndarray | None = None) -> None:
    fields = [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4")]
    if rgb is not None:
        fields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(len(xyz), dtype=fields)
    for k, name in enumerate("xyz"):
        arr[name] = xyz[:, k]
        arr["n" + name] = normals[:, k]
    if rgb is not None:
        for k, name in enumerate(("red", "green", "blue")):
            arr[name] = rgb[:, k]
    head = ["ply", "format binary_little_endian 1.0", f"element vertex {len(arr)}"]
    head += [f"property {'float' if t == '<f4' else 'uchar'} {n}" for n, t in fields]
    head += ["end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode())
        fh.write(arr.tobytes())


def crop_to_coverage(mesh: Mesh, dsm: np.ndarray, spec: GridSpec, margin: float = 1.0) -> Mesh:
    """Drop faces outside the DSM coverage or far below it (Poisson closes the surface underneath)."""
    c = mesh.vertices[mesh.faces].mean(1)
    col = ((c[:, 0] - spec.x_left) / spec.res).astype(np.int64)
    row = ((spec.y_top - c[:, 1]) / spec.res).astype(np.int64)
    inside = (col >= 0) & (col < spec.ncols) & (row >= 0) & (row < spec.nrows)
    keep = np.zeros(len(c), bool)
    z = np.asarray(dsm[row[inside], col[inside]], np.float64)
    keep[np.nonzero(inside)[0]] = np.isfinite(z) & (c[inside, 2] > z - 3.0 * margin - 5.0 * spec.res)
    return Mesh(mesh.vertices, mesh.faces[keep], mesh.colors).compact()


@MESH_BACKENDS.register("colmap_poisson")
class ColmapPoisson:
    """Screened Poisson surface of the dense cloud with COLMAP's ``poisson_mesher``.

    Gives a full 3D surface (walls, overhangs) when the dense cloud is good.
    Normals come from the DSM slope, which suits aerial surveys.
    """

    name = "colmap_poisson"

    def __init__(self, runner: ColmapRunner | None = None):
        self.runner = runner

    def run(self, inp: MeshInput, cfg: MeshSection) -> Mesh:
        if inp.cloud is None or len(inp.cloud) < 100:
            raise ColmapError("Poisson meshing needs a dense cloud; run the dense stage or use mesh.backend = \"dsm\"")
        ws = inp.workdir / "poisson"
        ws.mkdir(parents=True, exist_ok=True)
        src, dst = ws / "oriented.ply", ws / "poisson.ply"
        write_oriented_ply(src, inp.cloud, dsm_normals(inp.cloud, inp.dsm, inp.spec), inp.colors)
        r = self.runner or colmap_runner(inp.extra.get("colmap", "colmap"), ws / "poisson.log", auto_download=False)
        r("poisson_mesher", {"input_path": src, "output_path": dst},
          {("PoissonMeshing.depth",): cfg.poisson_depth, ("PoissonMeshing.trim",): cfg.poisson_trim,
           ("PoissonMeshing.num_threads",): inp.threads})
        mesh = crop_to_coverage(read_ply(dst), inp.dsm, inp.spec)
        if cfg.max_faces and mesh.n_faces > cfg.max_faces:
            log.warning("Poisson mesh has %d faces, more than mesh.max_faces = %d; lower mesh.poisson_depth",
                        mesh.n_faces, cfg.max_faces)
        return mesh
