"""A textured mesh ready for 3D drawing: ray casting, region cropping and snapping.

Vertices are kept in the mesh's stored frame (true coordinates minus the
frame ``offset``) so that float precision holds with large projected
coordinates; every method takes and returns absolute coordinates.

Snapping looks for, in this order: a vertex of a drawing, a corner of the
mesh, a point on a drawn edge and a point on a mesh edge. Mesh corners and
edges are the "feature" ones: edges where the two faces meet at more than
``feature_angle`` degrees or that border a hole, and vertices where such
edges meet or turn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.mesh.mesh import Mesh

SNAP_KINDS = ("vertex", "corner", "edge", "mesh_edge", "surface")


@dataclass
class Snap:
    """Where a point went: ``kind`` is one of :data:`SNAP_KINDS` (``surface``: not moved)."""

    point: np.ndarray
    kind: str
    distance: float = 0.0


def read_offset(path: Path) -> tuple[float, float, float]:
    """The frame offset written with a mesh (header comment or ``<stem>_offset.xyz``), else zeros."""
    path = Path(path)
    side = path.parent / f"{path.stem}_offset.xyz"
    if side.exists():
        vals = side.read_text().split()
        if len(vals) >= 3:
            return tuple(float(v) for v in vals[:3])
    with open(path, "rb") as fh:
        head = fh.read(4096).decode("latin-1", "replace")
    for ln in head.splitlines():
        s = ln.strip().lstrip("#").strip()
        if s.startswith("comment "):
            s = s[8:].strip()
        if s.startswith("offset "):
            vals = s.split()[1:4]
            if len(vals) == 3:
                return tuple(float(v) for v in vals)
    return (0.0, 0.0, 0.0)


def read_textured_obj(path) -> tuple[Mesh, np.ndarray | None, np.ndarray | None, list[Path]]:
    """Mesh, per face-corner UVs (faces, 3, 2), atlas page per face and page image files of an OBJ.

    Faces come in file order; ``page`` is -1 for a face without a material.
    """
    path = Path(path)
    lines = path.read_text().splitlines()
    vs = [ln[2:] for ln in lines if ln.startswith("v ")]
    vts = [ln[3:] for ln in lines if ln.startswith("vt ")]
    ncol = len(vs[0].split()) if vs else 3
    vals = np.array(" ".join(vs).split(), np.float64).reshape(len(vs), ncol) if vs else np.zeros((0, 3))
    colors = (np.clip(vals[:, 3:6] * 255.0, 0, 255).round().astype(np.uint8)
              if ncol >= 6 and len(vals) else None)
    vt = np.array(" ".join(vts).split(), np.float32).reshape(-1, 2) if vts else None
    materials: dict[str, int] = {}
    images: list[Path] = []
    mtl = next((ln.split(None, 1)[1].strip() for ln in lines if ln.startswith("mtllib ")), None)
    if mtl and (path.parent / mtl).exists():
        name = None
        for ln in (path.parent / mtl).read_text().splitlines():
            if ln.startswith("newmtl "):
                name = ln.split(None, 1)[1].strip()
            elif ln.startswith("map_Kd ") and name is not None:
                materials[name] = len(images)
                images.append(path.parent / ln.split(None, 1)[1].strip())
    faces, pages = [], []
    current = -1
    for ln in lines:
        if ln.startswith("f "):
            faces.append(ln[2:])
            pages.append(current)
        elif ln.startswith("usemtl "):
            current = materials.get(ln.split(None, 1)[1].strip(), -1)
    if not faces:
        return Mesh(vals[:, :3], np.zeros((0, 3), np.int64)), None, None, images
    textured = "/" in faces[0]
    nums = np.array(" ".join(faces).replace("/", " ").split(), np.int64)
    if textured:
        nums = nums.reshape(len(faces), 3, 2)
        F = nums[:, :, 0] - 1
        uv = vt[nums[:, :, 1] - 1] if vt is not None else None
    else:
        F = nums.reshape(len(faces), 3) - 1
        uv = None
    page = np.array(pages, np.int32) if uv is not None else None
    return Mesh(vals[:, :3], F, colors), uv, page, images


class MeshIndex:
    """Ray casting and snapping on a mesh, optionally with its texture for display."""

    def __init__(self, vertices, faces, offset=(0.0, 0.0, 0.0), *, uv=None, page=None, pages=None,
                 colors=None, feature_angle: float = 30.0):
        self.vertices = np.ascontiguousarray(vertices, np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(faces, np.int32).reshape(-1, 3)
        self.offset = np.asarray(offset, np.float64).reshape(3)
        self.uv = None if uv is None else np.asarray(uv, np.float32).reshape(-1, 3, 2)
        self.page = None if page is None else np.asarray(page, np.int32).reshape(-1)
        self.pages = pages if pages is not None else []
        self.colors = None if colors is None else np.asarray(colors, np.uint8).reshape(-1, 3)
        self.feature_angle = float(feature_angle)
        self._bvh = None
        self._features = None

    # -- loading -------------------------------------------------------------------------
    @classmethod
    def load(cls, path, region=None, offset=None, textured: bool = True, **kw) -> "MeshIndex":
        """A mesh file (OBJ written by Topolux, with its texture, or PLY), optionally cut to ``region``."""
        path = Path(path)
        off = read_offset(path) if offset is None else offset
        uv = page = None
        pages: list = []
        if path.suffix.lower() == ".obj":
            mesh, uv, page, images = read_textured_obj(path)
            if textured and uv is not None and images:
                pages = _LazyPages(images)
            else:
                uv = page = None
        else:
            from topolux.mesh.mesh import read_ply

            mesh = read_ply(path)
        idx = cls(mesh.vertices, mesh.faces, off, uv=uv, page=page, pages=pages,
                  colors=None if mesh.colors is None else _face_colors(mesh), **kw)
        return idx if region is None else idx.crop(region)

    # -- basics ----------------------------------------------------------------------------
    @property
    def n_faces(self) -> int:
        return len(self.faces)

    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(min, max) corners in absolute coordinates."""
        if not len(self.vertices):
            z = np.zeros(3)
            return z, z
        return self.vertices.min(axis=0) + self.offset, self.vertices.max(axis=0) + self.offset

    @property
    def bvh(self):
        if self._bvh is None:
            self._bvh = accel.mesh_bvh(self.vertices, self.faces)
        return self._bvh

    def face_normals(self) -> np.ndarray:
        A, B, C = (self.vertices[self.faces[:, k]] for k in range(3))
        n = np.cross(B - A, C - A)
        ln = np.linalg.norm(n, axis=1, keepdims=True)
        return n / np.where(ln > 0, ln, 1.0)

    def crop(self, region) -> "MeshIndex":
        """The faces whose centre lies in ``region``: ``(xmin, ymin, xmax, ymax)`` or a polygon ``(N, 2+)``
        (absolute coordinates), or a :class:`topolux.vector.boundary.Boundary`."""
        cen = self.vertices[self.faces].mean(axis=1) + self.offset
        keep = region_mask(region, cen[:, :2])
        return self.subset(np.nonzero(keep)[0])

    def subset(self, faces) -> "MeshIndex":
        sel = np.asarray(faces, np.int64)
        F = self.faces[sel]
        used = np.zeros(len(self.vertices), bool)
        used[F.ravel()] = True
        remap = np.cumsum(used) - 1
        return MeshIndex(self.vertices[used], remap[F], self.offset,
                         uv=None if self.uv is None else self.uv[sel],
                         page=None if self.page is None else self.page[sel], pages=self.pages,
                         colors=None if self.colors is None else self.colors[sel], feature_angle=self.feature_angle)

    # -- rays ------------------------------------------------------------------------------
    def raycast(self, origins, directions, tmax: float = np.inf):
        """First hits of rays (absolute origins, any-length directions): points (n, 3, NaN where
        nothing is hit), faces (-1) and distances along the unit direction."""
        O = np.asarray(origins, np.float64).reshape(-1, 3) - self.offset  # noqa: E741
        D = np.asarray(directions, np.float64).reshape(-1, 3)
        ln = np.linalg.norm(D, axis=1, keepdims=True)
        D = D / np.where(ln > 0, ln, 1.0)
        t, face, _ = self.bvh.intersect(O, D, 1e-9, float(min(tmax, 1e15)))
        pts = O + t[:, None] * D + self.offset
        return pts, face, t

    # -- snapping --------------------------------------------------------------------------
    def _feature_data(self):
        if self._features is None:
            self._features = feature_edges(self.vertices, self.faces, self.feature_angle)
        return self._features

    def corners(self) -> np.ndarray:
        """Absolute coordinates of the mesh corners (where feature edges meet or turn)."""
        _, corner = self._feature_data()
        return self.vertices[corner] + self.offset

    def snap(self, point, radius: float, drawings=()) -> Snap:
        """``point`` moved to the nearest drawn vertex, mesh corner, drawn edge or mesh edge within
        ``radius`` (in that order of preference); ``drawings`` is a list of ``(vertices, closed)``."""
        p = np.asarray(point, np.float64).reshape(3)
        best = _nearest_drawing(p, radius, drawings)
        if best is not None and best.kind == "vertex":
            return best
        q = p - self.offset
        faces = self.bvh.faces_near(q, radius) if radius > 0 and self.n_faces else np.zeros(0, np.int64)
        if len(faces):
            mask, corner = self._feature_data()
            vids = np.unique(self.faces[faces].ravel())
            vids = vids[corner[vids]]
            if len(vids):
                d = np.linalg.norm(self.vertices[vids] - q, axis=1)
                i = int(np.argmin(d))
                if d[i] <= radius:
                    return Snap(self.vertices[vids[i]] + self.offset, "corner", float(d[i]))
        if best is not None:
            return best
        if len(faces):
            mask, _ = self._feature_data()
            segs = []
            for k in range(3):
                sel = faces[(mask[faces] >> k) & 1 == 1]
                if len(sel):
                    segs.append(np.stack([self.faces[sel, k], self.faces[sel, (k + 1) % 3]], axis=1))
            if segs:
                e = np.concatenate(segs)
                a, b = self.vertices[e[:, 0]], self.vertices[e[:, 1]]
                ab = b - a
                ll = np.einsum("ij,ij->i", ab, ab)
                t = np.clip(np.einsum("ij,ij->i", q - a, ab) / np.where(ll > 0, ll, 1.0), 0, 1)
                c = a + t[:, None] * ab
                d = np.linalg.norm(c - q, axis=1)
                i = int(np.argmin(d))
                if d[i] <= radius:
                    return Snap(c[i] + self.offset, "mesh_edge", float(d[i]))
        return Snap(p.copy(), "surface", 0.0)


class _LazyPages:
    """Texture page images, read when first drawn."""

    def __init__(self, files):
        self.files = list(files)
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self):
        return len(self.files)

    def __iter__(self):
        return (self[i] for i in range(len(self)))

    def __getitem__(self, i):
        if i not in self._cache:
            from PIL import Image

            with Image.open(self.files[i]) as im:
                self._cache[i] = np.asarray(im.convert("RGB"))
        return self._cache[i]


def _face_colors(mesh: Mesh) -> np.ndarray:
    return mesh.colors[mesh.faces].astype(np.float64).mean(axis=1).round().astype(np.uint8)


def region_mask(region, xy: np.ndarray) -> np.ndarray:
    """Which points (n, 2) lie in a box ``(xmin, ymin, xmax, ymax)``, polygon or Boundary."""
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    if hasattr(region, "contains"):
        return np.asarray(region.contains(np.c_[xy, np.zeros(len(xy))]), bool)
    r = np.asarray(region, np.float64)
    if r.ndim == 1 and r.size == 4:
        return (xy[:, 0] >= r[0]) & (xy[:, 0] <= r[2]) & (xy[:, 1] >= r[1]) & (xy[:, 1] <= r[3])
    ring = r.reshape(-1, r.shape[-1])[:, :2]
    return accel.points_in_polygon(np.ascontiguousarray(xy), np.ascontiguousarray(ring),
                                   np.array([0, len(ring)], np.int64)).astype(bool)


def feature_edges(V: np.ndarray, F: np.ndarray, angle_deg: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """(per-face bit mask of feature edges, per-vertex corner flag).

    Bit ``k`` of ``mask[f]`` marks edge ``(F[f, k], F[f, (k + 1) % 3])``. An
    edge is a feature edge when its two faces meet at more than ``angle_deg``,
    when it has one face (a border) or more than two. A vertex is a corner
    when one or three or more feature edges meet there, or two that turn by
    more than ``angle_deg``.
    """
    F = np.asarray(F, np.int64)
    nf, nv = len(F), len(V)
    mask = np.zeros(nf, np.uint8)
    corner = np.zeros(nv, bool)
    if nf == 0:
        return mask, corner
    A, B, C = (V[F[:, k]] for k in range(3))
    n = np.cross(B - A, C - A)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = n / np.where(ln > 0, ln, 1.0)
    a = F.reshape(-1)
    b = F[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(a, b) * nv + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    ks = key[order]
    start = np.r_[0, np.nonzero(np.diff(ks))[0] + 1]
    count = np.diff(np.r_[start, len(ks)])
    feat_u = count != 2
    two = np.nonzero(count == 2)[0]
    f0 = order[start[two]] // 3
    f1 = order[start[two] + 1] // 3
    cosang = np.einsum("ij,ij->i", n[f0], n[f1])
    # faces of a closed mesh may face either way at a fold; a crease is a large angle either way
    feat_u[two] = np.abs(cosang) < math.cos(math.radians(angle_deg))
    feat_rows = np.repeat(feat_u, count)
    fe = np.zeros(len(a), bool)
    fe[order] = feat_rows
    mask = (fe.reshape(nf, 3) * np.array([1, 2, 4], np.uint8)).sum(axis=1).astype(np.uint8)
    # corners
    ue = np.nonzero(feat_u)[0]
    if len(ue):
        r = order[start[ue]]
        ea, eb = a[r], b[r]
        ends = np.r_[ea, eb]
        other = np.r_[eb, ea]
        deg = np.bincount(ends, minlength=nv)
        corner = (deg == 1) | (deg >= 3)
        two_v = np.nonzero(deg == 2)[0]
        if len(two_v):
            o = np.argsort(ends, kind="stable")
            es, os_ = ends[o], other[o]
            first = np.searchsorted(es, two_v)
            d1 = V[os_[first]] - V[two_v]
            d2 = V[os_[first + 1]] - V[two_v]
            c = np.einsum("ij,ij->i", d1, d2) / np.maximum(
                np.linalg.norm(d1, axis=1) * np.linalg.norm(d2, axis=1), 1e-30)
            # straight on: the two edges point opposite ways (cos = -1)
            corner[two_v] = c > -math.cos(math.radians(angle_deg))
    return mask, corner


def _nearest_drawing(p: np.ndarray, radius: float, drawings) -> Snap | None:
    best_v = best_e = None
    for verts, closed in drawings or ():
        v = np.asarray(verts, np.float64)
        if v.ndim != 2 or not len(v):
            continue
        if v.shape[1] < 3 or not np.isfinite(v[:, 2]).all():
            v3 = np.c_[v[:, :2], np.full(len(v), p[2])]
        else:
            v3 = v[:, :3]
        d = np.linalg.norm(v3 - p, axis=1)
        i = int(np.argmin(d))
        if d[i] <= radius and (best_v is None or d[i] < best_v.distance):
            best_v = Snap(v3[i].copy(), "vertex", float(d[i]))
        if len(v3) < 2:
            continue
        a = v3 if closed else v3[:-1]
        b = np.roll(v3, -1, axis=0) if closed else v3[1:]
        ab = b - a
        ll = np.einsum("ij,ij->i", ab, ab)
        t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.where(ll > 0, ll, 1.0), 0, 1)
        q = a + t[:, None] * ab
        dq = np.linalg.norm(q - p, axis=1)
        j = int(np.argmin(dq))
        if dq[j] <= radius and (best_e is None or dq[j] < best_e.distance):
            best_e = Snap(q[j].copy(), "edge", float(dq[j]))
    return best_v or best_e


def screen_snap(index: MeshIndex, project, eye, click, pixels: float, drawings=(), tolerance: float | None = None,
                corners=None) -> Snap | None:
    """Snapping as the operator sees it: the drawn vertex or visible mesh corner whose image is
    nearest to ``click`` (within ``pixels``) in a photo or a view.

    ``project`` maps absolute points (n, 3) to pixels (n, 2) and depths (n,);
    ``eye`` is the absolute centre of that camera, used to drop corners that the
    mesh hides. ``corners`` can pass the absolute corner list once for many calls.
    Returns None when nothing is near; the caller then cuts the click ray with
    the mesh and may snap to an edge in 3D.
    """
    c = np.asarray(click, np.float64).reshape(2)
    eye = np.asarray(eye, np.float64).reshape(3)
    pts = [np.asarray(v, np.float64)[:, :3] for v, _ in drawings or () if np.asarray(v).ndim == 2 and len(v)]
    pts = [p for p in pts if p.shape[1] == 3 and np.isfinite(p).all()]
    if pts:
        P = np.concatenate(pts)
        uv, z = project(P)
        d = np.linalg.norm(uv - c, axis=1)
        d[~(z > 0) | ~np.isfinite(d)] = np.inf
        i = int(np.argmin(d))
        if d[i] <= pixels:
            return Snap(P[i].copy(), "vertex", float(np.linalg.norm(P[i] - eye)))
    C = index.corners() if corners is None else corners
    if not len(C):
        return None
    uv, z = project(C)
    d = np.linalg.norm(uv - c, axis=1)
    d[~(z > 0) | ~np.isfinite(d)] = np.inf
    near = np.flatnonzero(d <= pixels)
    if not len(near):
        return None
    near = near[np.argsort(d[near])][:16]
    D = C[near] - eye
    dist = np.linalg.norm(D, axis=1)
    _, face, t = index.raycast(np.repeat(eye[None], len(near), axis=0), D, tmax=float(dist.max()) * 2 + 1)
    tol = (0.05 + 0.002 * dist) if tolerance is None else np.full(len(dist), float(tolerance))
    seen = (face < 0) | ~(t < dist - tol)
    if not seen.any():
        return None
    k = int(np.flatnonzero(seen)[0])
    return Snap(C[near[k]].copy(), "corner", float(dist[k]))
