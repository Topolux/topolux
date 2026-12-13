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
from topolux.mesh.mesh import Mesh, read_ply, write_ply
from topolux.raster.grid import GridSpec
from topolux.sfm.colmap import ColmapError, ColmapRunner, colmap_runner

log = logging.getLogger(__name__)


@dataclass
class MeshInput:
    dsm: np.ndarray | None  # DSM grid (may be a memory map); None in close-range projects
    spec: GridSpec | None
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
        if inp.dsm is None:
            raise ValueError("mesh.backend = \"dsm\" needs the DSM; use mesh.backend = \"poisson\" for a full 3D mesh")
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


def _voxel_keys(xyz: np.ndarray, size: float, origin: np.ndarray) -> np.ndarray:
    return np.floor((xyz - origin) / size).astype(np.int64)


def _pack(keys: np.ndarray) -> np.ndarray:
    """One int64 per voxel key (21 bits per axis, offset to stay positive)."""
    k = keys + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


_NEIGHBOURS = np.array([(i, j, k) for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], np.int64)


def voxel_size(xyz: np.ndarray, per_voxel: float = 12.0, iterations: int = 4) -> float:
    """Voxel size holding about ``per_voxel`` points of a surface cloud on average."""
    lo, hi = xyz.min(0), xyz.max(0)
    v = max(float(np.linalg.norm(hi - lo)) / 200.0, 1e-9)
    for _ in range(iterations):
        n_occ = len(np.unique(_pack(_voxel_keys(xyz, v, lo))))
        mean = len(xyz) / max(n_occ, 1)
        v *= float(np.sqrt(per_voxel / max(mean, 1e-9)))  # points per voxel grow with the area, v^2
    return v


def cloud_normals(xyz: np.ndarray, centers: np.ndarray | None = None, size: float | None = None) -> np.ndarray:
    """Point normals from a plane fit to each voxel and its 26 neighbours, turned toward the cameras.

    All points of a voxel share its normal. Each normal points to the nearest
    camera centre, the side the surface was seen from; without centres they
    point away from the centroid of the cloud.
    """
    xyz = np.asarray(xyz, np.float64)
    size = size or voxel_size(xyz)
    lo = xyz.min(0)
    keys = _voxel_keys(xyz, size, lo)
    packed = _pack(keys)
    uniq, inv = np.unique(packed, return_inverse=True)
    n = len(uniq)
    rel = xyz - lo  # small numbers for the second moments
    cnt = np.bincount(inv, minlength=n).astype(np.float64)
    s1 = np.stack([np.bincount(inv, rel[:, a], n) for a in range(3)], 1)
    s2 = np.stack([np.bincount(inv, rel[:, a] * rel[:, b], n) for a in range(3) for b in range(3)], 1)
    vkeys = np.stack([(uniq >> 42) & 0x1FFFFF, (uniq >> 21) & 0x1FFFFF, uniq & 0x1FFFFF], 1) - (1 << 20)
    acc_c, acc_1, acc_2 = cnt.copy(), s1.copy(), s2.copy()
    for d in _NEIGHBOURS:
        if not d.any():
            continue
        nb = _pack(vkeys + d)
        j = np.searchsorted(uniq, nb)
        j = np.minimum(j, n - 1)
        hit = uniq[j] == nb
        acc_c[hit] += cnt[j[hit]]
        acc_1[hit] += s1[j[hit]]
        acc_2[hit] += s2[j[hit]]
    mean = acc_1 / acc_c[:, None]
    cov = acc_2.reshape(n, 3, 3) / acc_c[:, None, None] - mean[:, :, None] * mean[:, None, :]
    normals = np.empty((n, 3))
    for s in range(0, n, 500_000):
        _, vec = np.linalg.eigh(cov[s:s + 500_000])
        normals[s:s + 500_000] = vec[:, :, 0]  # smallest eigenvalue: across the surface
    centre = mean + lo
    if centers is not None and len(centers):
        c = np.asarray(centers, np.float64)
        toward = np.empty((n, 3))
        for s in range(0, n, 20_000):
            d2 = ((centre[s:s + 20_000, None, :] - c[None]) ** 2).sum(-1)
            toward[s:s + 20_000] = c[np.argmin(d2, 1)] - centre[s:s + 20_000]
    else:
        toward = centre - xyz.mean(0)
    flip = (normals * toward).sum(1) < 0
    normals[flip] *= -1
    return normals[inv].astype(np.float32)


def crop_to_cloud(mesh: Mesh, xyz: np.ndarray, size: float, reach: int = 2) -> Mesh:
    """Drop faces farther than about ``reach`` voxels from any cloud point (Poisson closes holes with
    large blobs where nothing was measured)."""
    lo = np.asarray(xyz, np.float64).min(0) - size * (reach + 1)
    occ = np.unique(_pack(_voxel_keys(np.asarray(xyz, np.float64), size, lo)))
    r = np.arange(-reach, reach + 1)
    offs = np.stack(np.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
    c = mesh.vertices[mesh.faces].mean(1)
    fk = _voxel_keys(c, size, lo)
    keep = np.zeros(len(c), bool)
    for d in offs:
        nb = _pack(fk + d)
        j = np.minimum(np.searchsorted(occ, nb), len(occ) - 1)
        keep |= occ[j] == nb
    return Mesh(mesh.vertices, mesh.faces[keep], mesh.colors).compact()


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


@MESH_BACKENDS.register("poisson")
@MESH_BACKENDS.register("colmap_poisson")
class ColmapPoisson:
    """Screened Poisson surface of the dense cloud with COLMAP's ``poisson_mesher``.

    Gives a full 3D surface (walls, overhangs, objects) when the dense cloud is
    good. With a DSM (aerial surveys) the normals come from its slope and the
    mesh is cut to its coverage; without one (close-range projects) they come
    from local plane fits turned toward the cameras (``extra["centers"]``) and
    the mesh is cut to the neighbourhood of the cloud.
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
        size = None
        if inp.dsm is not None:
            normals = dsm_normals(inp.cloud, inp.dsm, inp.spec)
        else:
            size = voxel_size(inp.cloud)
            normals = cloud_normals(inp.cloud, inp.extra.get("centers"), size)
        write_oriented_ply(src, inp.cloud, normals, inp.colors)
        r = self.runner or colmap_runner(inp.extra.get("colmap", "colmap"), ws / "poisson.log", auto_download=False)
        def poisson(trim: float) -> Mesh:
            r("poisson_mesher", {"input_path": src, "output_path": dst},
              {("PoissonMeshing.depth",): cfg.poisson_depth, ("PoissonMeshing.trim",): trim,
               ("PoissonMeshing.num_threads",): inp.threads})
            return read_ply(dst)

        mesh = poisson(cfg.poisson_trim)
        if mesh.n_faces == 0 and cfg.poisson_trim > 0:
            # a thin cloud has low density everywhere and the trim removes it all; the crop below
            # still removes the surface far from the points
            log.warning("Poisson trim %.1f left no surface (thin cloud); meshing again without trim",
                        cfg.poisson_trim)
            mesh = poisson(0.0)
        mesh = crop_to_coverage(mesh, inp.dsm, inp.spec) if inp.dsm is not None else crop_to_cloud(
            mesh, inp.cloud, size)
        if cfg.max_faces and mesh.n_faces > cfg.max_faces:
            mesh = simplify(mesh, cfg.max_faces, ws, inp.threads)
        return mesh


def simplify(mesh: Mesh, max_faces: int, workdir: Path, threads: int = 1) -> Mesh:
    """Reduce ``mesh`` to about ``max_faces`` faces (quadric decimation of pycolmap); unchanged without it."""
    try:
        import pycolmap  # type: ignore[import-not-found]

        opts = pycolmap.MeshSimplificationOptions()
        opts.target_face_ratio = max_faces / mesh.n_faces
        opts.num_threads = threads
        src, dst = workdir / "full.ply", workdir / "simplified.ply"
        write_ply(src, mesh)
        pycolmap.simplify_mesh(src, dst, opts)
        out = read_ply(dst)
    except Exception as exc:  # noqa: BLE001 - no pycolmap, or an older one without simplify_mesh
        log.warning("Poisson mesh has %d faces, more than mesh.max_faces = %d, and could not be simplified (%s); "
                    "lower mesh.poisson_depth", mesh.n_faces, max_faces, exc)
        return mesh
    log.info("mesh simplified from %d to %d faces", mesh.n_faces, out.n_faces)
    return out
