"""OGC 3D Tiles 1.1 tilesets of the textured mesh and of point clouds.

Both tilesets put their tiles in one local east-north-up frame at the centre of
the data; the root tile's transform places that frame on the Earth (ECEF). Every
vertex and point is taken there exactly through the project's coordinate system
(projected coordinates and heights to latitude, longitude and ellipsoidal
height, then to ECEF), so map projection scale, grid convergence and the
curvature of the Earth are all accounted for. A compound coordinate system with
a vertical datum gives its heights through its geoid model, like every other
product.

Mesh
    The mesh is split into tiles of about ``faces_per_tile`` faces (halves along
    the longest side, by face centre). Every tile above the last level holds a
    simplified copy of all faces below it (vertex clustering on one grid for the
    whole level, so neighbouring tiles meet), and is replaced by its children up
    close (``REPLACE`` refinement). Each tile gets its own texture: the pieces of
    the atlas its faces use are cut out and packed again, at full resolution in
    the last level and smaller above.

Point cloud
    The cloud is sorted into the same octree as the viewers use
    (:mod:`topolux.view.pointlod`): each node holds an even selection of the points
    not in the nodes above it, so tiles are added to their parents (``ADD``
    refinement) and every point is written once.

Tiles are glTF binary files (``.glb``), which 3D Tiles 1.1 viewers such as
CesiumJS and the 3D Tiles support of other web maps and desktop GIS read directly.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from topolux.export.gltf import POINTS, GlbWriter, encode_image, mesh_primitives, to_y_up, unique_rows
from topolux.georef import crs as crsmod

log = logging.getLogger(__name__)

GEOGRAPHIC_3D = "EPSG:4979"
PAD = 2  # pixels kept around each texture piece, so filtering does not bleed across charts
TRANSFORM_CHUNK = 1_000_000


class EarthFrame:
    """A local east-north-up frame at a point of the data, and the way into it."""

    def __init__(self, crs: str, offset=(0.0, 0.0, 0.0), center=(0.0, 0.0, 0.0)):
        self.crs = crs
        self.offset = np.asarray(offset, np.float64).reshape(3)
        llh = crsmod.transform(np.asarray(center, np.float64).reshape(1, 3) + self.offset, crs, GEOGRAPHIC_3D)[0]
        self.lat, self.lon, self.h = (float(x) for x in llh)
        self.origin = crsmod.geodetic_to_ecef(self.lat, self.lon, self.h)
        self.rotation = crsmod.enu_rotation(self.lat, self.lon)  # rows: east, north, up in ECEF

    def to_local(self, xyz: np.ndarray) -> np.ndarray:
        """Coordinates of the data (``offset`` added gives the coordinate system's values) to east, north, up."""
        xyz = np.asarray(xyz, np.float64).reshape(-1, 3)
        out = np.empty_like(xyz)
        for a in range(0, len(xyz), TRANSFORM_CHUNK):
            llh = crsmod.transform(xyz[a:a + TRANSFORM_CHUNK] + self.offset, self.crs, GEOGRAPHIC_3D)
            ecef = crsmod.geodetic_to_ecef(llh[:, 0], llh[:, 1], llh[:, 2]).reshape(-1, 3)
            out[a:a + TRANSFORM_CHUNK] = (ecef - self.origin) @ self.rotation.T
        return out

    def matrix(self) -> list[float]:
        """The root tile's transform: local east-north-up to ECEF, column-major."""
        m = np.eye(4)
        m[:3, :3] = self.rotation.T
        m[:3, 3] = self.origin
        return [float(x) for x in m.T.ravel()]


def usable(crs: str | None) -> bool:
    """Whether a coordinate system can be placed on the Earth (a local frame without one cannot)."""
    if not crs:
        return False
    if crsmod.parse_local_enu(crs):
        return True
    return crsmod.HAVE_PYPROJ


def box_of(lo, hi) -> list[float]:
    c = (np.asarray(lo, np.float64) + np.asarray(hi, np.float64)) / 2
    h = np.maximum((np.asarray(hi, np.float64) - np.asarray(lo, np.float64)) / 2, 1e-3)
    return [float(c[0]), float(c[1]), float(c[2]), float(h[0]), 0.0, 0.0, 0.0, float(h[1]), 0.0, 0.0, 0.0,
            float(h[2])]


def write_tileset(path, root: dict, geometric_error: float, extras: dict | None = None) -> Path:
    doc = {"asset": {"version": "1.1", "generator": "Topolux"}, "geometricError": float(geometric_error),
           "root": root}
    if extras:
        doc["asset"]["extras"] = extras
    path = Path(path)
    path.write_text(json.dumps(doc, separators=(",", ":")))
    return path


# -- textures ----------------------------------------------------------------------------------

def _components(n: int, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Connected components of ``n`` items linked by the pairs (a, b): a label per item."""
    parent = np.arange(n, dtype=np.int64)
    if not len(a):
        return parent
    while True:
        pa, pb = parent[a], parent[b]
        low = np.minimum(pa, pb)
        np.minimum.at(parent, pa, low)
        np.minimum.at(parent, pb, low)
        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
        if np.array_equal(parent[a], parent[b]):
            return parent


class PageSource:
    """The atlas pages of the mesh, read when first needed; the pages kept in memory stay within a
    share of the memory budget (the least recently used go first)."""

    def __init__(self, files, share: float = 0.25):
        from collections import OrderedDict

        from topolux.core import memory

        self.files = [Path(f) for f in files]
        self._pages: OrderedDict[int, np.ndarray] = OrderedDict()
        self._sizes: dict[int, tuple[int, int]] = {}
        self.limit = memory.piece(share)
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self.files)

    def size(self, p: int) -> tuple[int, int]:
        if p not in self._sizes:
            from PIL import Image

            with Image.open(self.files[p]) as im:
                self._sizes[p] = im.size
        return self._sizes[p]

    def get(self, p: int) -> np.ndarray:
        with self._lock:
            if p in self._pages:
                self._pages.move_to_end(p)
                return self._pages[p]
            from PIL import Image

            with Image.open(self.files[p]) as im:
                img = np.asarray(im.convert("RGB"))
            while self._pages and sum(a.nbytes for a in self._pages.values()) + img.nbytes > self.limit:
                self._pages.popitem(last=False)
            self._pages[p] = img
            return img


def repack_texture(faces: np.ndarray, uv: np.ndarray, page: np.ndarray, pages: PageSource, page_size: int,
                   fit_one_page: bool, quality: int) -> tuple[np.ndarray, np.ndarray, list]:
    """Cut the pieces of the atlas that ``faces`` use and pack them on new pages.

    ``uv`` is per face corner in the OBJ convention (v up). Returns new UVs (v down, as glTF),
    the new page of each face and the encoded pages. With ``fit_one_page`` everything is
    scaled down to fit one page (simplified tiles); otherwise the pieces keep their resolution.
    """
    from PIL import Image

    from topolux.mesh.texture import _pack

    n = len(faces)
    sizes = np.array([pages.size(p) for p in range(len(pages))], np.float64).reshape(-1, 2)  # (w, h)
    wh = sizes[page]
    px = uv[:, :, 0] * wh[:, None, 0]
    py = (1.0 - uv[:, :, 1]) * wh[:, None, 1]
    # faces belong to the same piece when they share a corner: the same vertex at the same place
    key = np.stack([np.repeat(page, 3), faces.reshape(-1), np.round(px.reshape(-1) * 8).astype(np.int64),
                    np.round(py.reshape(-1) * 8).astype(np.int64)], axis=1)
    _, corner = unique_rows(key)
    owner = np.repeat(np.arange(n), 3)
    order = np.argsort(corner, kind="stable")
    same = corner[order][1:] == corner[order][:-1]
    label = _components(n, owner[order][:-1][same], owner[order][1:][same])
    isl, inv = np.unique(label, return_inverse=True)
    inv = inv.reshape(-1)
    k = len(isl)
    x0 = np.full(k, np.inf)
    y0 = np.full(k, np.inf)
    x1 = np.full(k, -np.inf)
    y1 = np.full(k, -np.inf)
    np.minimum.at(x0, inv, px.min(axis=1))
    np.minimum.at(y0, inv, py.min(axis=1))
    np.maximum.at(x1, inv, px.max(axis=1))
    np.maximum.at(y1, inv, py.max(axis=1))
    ipage = np.zeros(k, np.int64)
    ipage[inv] = page
    W, H = sizes[ipage, 0], sizes[ipage, 1]
    x0 = np.clip(np.floor(x0) - PAD, 0, W - 1).astype(np.int64)
    y0 = np.clip(np.floor(y0) - PAD, 0, H - 1).astype(np.int64)
    x1 = np.clip(np.ceil(x1) + PAD, x0 + 1, W).astype(np.int64)
    y1 = np.clip(np.ceil(y1) + PAD, y0 + 1, H).astype(np.int64)
    w, h = x1 - x0, y1 - y0
    usable = page_size - 2
    scale = min(1.0, usable / float(max(w.max(), h.max())))
    if fit_one_page:
        scale = min(scale, math.sqrt(0.7 * page_size * page_size / float((w * h).sum())))

    def place(s: float):
        """Pieces on the source pages scaled by about ``s`` (exactly whole pixels per page)."""
        sw = np.maximum(1, np.round(W * s))
        sh = np.maximum(1, np.round(H * s))
        fx, fy = sw / W, sh / H
        sx0 = np.floor(x0 * fx).astype(np.int64)
        sy0 = np.floor(y0 * fy).astype(np.int64)
        nw = np.clip(np.ceil(x1 * fx).astype(np.int64), sx0 + 1, sw.astype(np.int64)) - sx0
        nh = np.clip(np.ceil(y1 * fy).astype(np.int64), sy0 + 1, sh.astype(np.int64)) - sy0
        spots, n_pages = _pack(list(zip(nh.tolist(), nw.tolist())), page_size)
        return fx, fy, sx0, sy0, nw, nh, np.array(spots, np.int64).reshape(-1, 3), n_pages

    fx, fy, sx0, sy0, nw, nh, spots, n_pages = place(scale)
    if fit_one_page and n_pages > 1:  # shelf packing wastes some room: shrink until it fits
        for _ in range(8):
            scale *= 0.85
            fx, fy, sx0, sy0, nw, nh, spots, n_pages = place(scale)
            if n_pages == 1:
                break
    used_w = np.zeros(n_pages, np.int64)
    used_h = np.zeros(n_pages, np.int64)
    np.maximum.at(used_w, spots[:, 0], spots[:, 2] + nw)
    np.maximum.at(used_h, spots[:, 0], spots[:, 1] + nh)
    used_w += -used_w % 4
    used_h += -used_h % 4
    canvases = [np.zeros((int(used_h[p]), int(used_w[p]), 3), np.uint8) for p in range(n_pages)]
    order = np.argsort(ipage, kind="stable")
    for src_page in np.unique(ipage):
        img = pages.get(int(src_page))
        isl = order[ipage[order] == src_page]
        # the region of the page that these pieces use, scaled in one step (not one resize per piece,
        # and not the whole page when the tile needs only a corner of it)
        cx0, cy0 = int(sx0[isl].min()), int(sy0[isl].min())
        cx1, cy1 = int((sx0[isl] + nw[isl]).max()), int((sy0[isl] + nh[isl]).max())
        f_x, f_y = float(fx[isl[0]]), float(fy[isl[0]])
        if f_x != 1.0 or f_y != 1.0:
            box = (cx0 / f_x, cy0 / f_y, min(cx1 / f_x, img.shape[1]), min(cy1 / f_y, img.shape[0]))
            img = np.asarray(Image.fromarray(img).resize((cx1 - cx0, cy1 - cy0), Image.Resampling.BOX, box=box))
        else:
            img = img[cy0:cy1, cx0:cx1]
        for i in isl:
            pg, yy, xx = spots[i]
            ys, xs = sy0[i] - cy0, sx0[i] - cx0
            canvases[pg][yy:yy + nh[i], xx:xx + nw[i]] = img[ys:ys + nh[i], xs:xs + nw[i]]
        del img
    tp = spots[inv, 0]
    cu = (spots[inv, 2][:, None] + px * fx[inv][:, None] - sx0[inv][:, None]) / used_w[tp][:, None]
    cv = (spots[inv, 1][:, None] + py * fy[inv][:, None] - sy0[inv][:, None]) / used_h[tp][:, None]
    new_uv = np.stack([cu, cv], axis=2).astype(np.float32)
    encoded = [encode_image(c, quality) for c in canvases]
    return new_uv, tp.astype(np.int32), encoded


# -- mesh tiles --------------------------------------------------------------------------------

@dataclass
class _Tile:
    faces: np.ndarray  # face indices under this tile
    children: list = field(default_factory=list)
    name: str = ""


def _split(centroids: np.ndarray, idx: np.ndarray, limit: int, name: str = "0", depth: int = 0) -> _Tile:
    tile = _Tile(idx, name=name)
    if len(idx) <= limit or depth >= 30:
        return tile
    c = centroids[idx]
    axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
    half = len(idx) // 2
    part = np.argpartition(c[:, axis], half)
    tile.children = [_split(centroids, idx[part[:half]], limit, name + "0", depth + 1),
                     _split(centroids, idx[part[half:]], limit, name + "1", depth + 1)]
    return tile


def _levels(tile: _Tile, depth: int = 0, out=None) -> dict[int, list[_Tile]]:
    out = {} if out is None else out
    out.setdefault(depth, []).append(tile)
    for ch in tile.children:
        _levels(ch, depth + 1, out)
    return out


def _cluster(V: np.ndarray, F: np.ndarray, lo: np.ndarray, cell: float):
    """Vertex clustering on a grid anchored at ``lo``: new vertices, new faces, kept face indices."""
    used, inv = np.unique(F.ravel(), return_inverse=True)
    g = np.floor((V[used] - lo) / cell).astype(np.int64)
    key = (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]
    uniq, cid = np.unique(key, return_inverse=True)
    cid = cid.reshape(-1)
    cnt = np.bincount(cid, minlength=len(uniq)).astype(np.float64)
    NV = np.stack([np.bincount(cid, V[used][:, k], minlength=len(uniq)) for k in range(3)], axis=1) / cnt[:, None]
    NF = cid[inv.reshape(-1, 3)]
    keep = (NF[:, 0] != NF[:, 1]) & (NF[:, 1] != NF[:, 2]) & (NF[:, 0] != NF[:, 2])
    return NV, NF[keep], np.flatnonzero(keep)


def _level_cell(V, F, tiles: list[_Tile], limit: int) -> float:
    """Grid cell for a level so that its biggest tile keeps about ``limit`` faces."""
    from topolux.view.meshlod import surface_area

    big = max(tiles, key=lambda t: len(t.faces))
    area = surface_area(V, F[big.faces])
    cell = math.sqrt(2.0 * area / max(limit, 1)) or 1e-3
    for _ in range(8):
        n = len(_cluster(V, F[big.faces], V.min(axis=0), cell)[1])
        if n <= limit * 1.15:
            break
        cell *= math.sqrt(n / limit) * 1.05
    return cell


def mesh_tileset(out_dir, vertices: np.ndarray, faces: np.ndarray, frame: EarthFrame, uv=None, page=None,
                 page_files=(), colors=None, faces_per_tile: int = 50_000, page_size: int = 2048,
                 quality: int = 85, progress=None, threads: int = 0) -> dict:
    """Write a 3D Tiles tileset of a mesh (``vertices`` in the data's coordinates) into ``out_dir``.

    Returns a summary (tiles, levels, faces).
    """
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "tiles").mkdir(parents=True)
    report = progress or (lambda f, msg="": None)
    V = frame.to_local(vertices)
    F = np.asarray(faces, np.int64)
    textured = uv is not None and page is not None and len(page_files)
    pages = PageSource(page_files) if textured else None
    root = _split(V[F].mean(axis=1), np.arange(len(F)), max(faces_per_tile, 100))
    levels = _levels(root)
    deepest = max(levels)
    lo = V.min(axis=0)
    errors: dict[int, float] = {deepest: 0.0}
    done, total = 0, sum(len(t) for t in levels.values())
    boxes: dict[str, tuple] = {}
    for depth in range(deepest, -1, -1):
        tiles = levels[depth]
        inner = [t for t in tiles if t.children]
        cell = 0.0
        if inner:
            cell = _level_cell(V, F, inner, faces_per_tile)
            errors[depth] = max(cell, 1.01 * errors.get(depth + 1, 0.0))

        def write(t: _Tile, cell=cell):
            if t.children:
                NV, NF, kept = _cluster(V, F[t.faces], lo, cell)
                fidx = t.faces[kept]
            else:
                NV, NF, fidx = V, F[t.faces], t.faces
            return _write_mesh_tile(out_dir / "tiles" / f"{t.name}.glb", NV, NF, fidx, uv, page, pages,
                                    colors, page_size, bool(t.children), quality)

        # image resizing and encoding run outside the interpreter lock: tiles of one level in parallel
        with ThreadPoolExecutor(max(1, min(threads or os.cpu_count() or 1, len(tiles), 8))) as pool:
            for t, box in zip(tiles, pool.map(write, tiles)):
                boxes[t.name] = box
                done += 1
                report(done / total, f"mesh tiles {done}/{total}")

    def node(t: _Tile, depth: int) -> dict:
        kids = [node(c, depth + 1) for c in t.children]
        lo_, hi_ = boxes[t.name]
        for k in kids:
            b = np.asarray(k["boundingVolume"]["box"])
            lo_ = np.minimum(lo_, b[:3] - b[[3, 7, 11]])
            hi_ = np.maximum(hi_, b[:3] + b[[3, 7, 11]])
        d = {"boundingVolume": {"box": box_of(lo_, hi_)},
             "geometricError": errors.get(depth, 0.0) if t.children else 0.0,
             "content": {"uri": f"tiles/{t.name}.glb"}}
        if kids:
            d["children"] = kids
        return d

    tree = node(root, 0)
    tree["transform"] = frame.matrix()
    tree["refine"] = "REPLACE"
    b = np.asarray(tree["boundingVolume"]["box"])
    diag = float(np.linalg.norm(b[[3, 7, 11]]) * 2)
    write_tileset(out_dir / "tileset.json", tree, max(2.0 * tree["geometricError"], 0.02 * diag),
                  {"crs": frame.crs, "origin": [frame.lat, frame.lon, frame.h]})
    return {"tiles": total, "levels": deepest + 1, "faces": int(len(F))}


def _write_mesh_tile(path, NV, NF, fidx, uv, page, pages, colors, page_size, simplified, quality):
    used, inv = np.unique(NF.ravel(), return_inverse=True)
    P = NV[used]
    f = inv.reshape(-1, 3)
    lo, hi = P.min(axis=0), P.max(axis=0)
    center = (lo + hi) / 2
    gw = GlbWriter()
    pos = to_y_up(P - center).astype(np.float32)
    if pages is not None:
        nuv, npage, enc = repack_texture(f, uv[fidx], page[fidx], pages, page_size, simplified, quality)
        prims = mesh_primitives(gw, pos, f, uv=nuv, page=npage, pages=enc)
    else:
        col = None
        if colors is not None and not simplified:
            col = colors[used] if len(colors) == len(NV) else None
        prims = mesh_primitives(gw, pos, f, colors=col)
    gw.mesh(prims, translation=to_y_up(center))
    gw.write(path)
    return lo, hi


# -- point cloud tiles -------------------------------------------------------------------------

def cloud_tileset(out_dir, source, crs: str, workdir, progress=None) -> dict:
    """Write a 3D Tiles tileset of a point cloud (a :class:`~topolux.io.cloudsource.PointSource`
    in the coordinate system ``crs``) into ``out_dir``. Returns a summary (tiles, points)."""
    from topolux.view import pointlod

    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    (out_dir / "tiles").mkdir(parents=True)
    report = progress or (lambda f, msg="": None)
    octree_dir = Path(workdir) / "octree"
    report(0.0, "sorting the points")
    lod = pointlod.build_from_source(source, octree_dir, progress=lambda f: report(0.4 * f, "sorting the points"))
    try:
        if not len(lod.nodes):
            return {"tiles": 0, "points": 0}
        frame = EarthFrame(crs, (0.0, 0.0, 0.0), lod.center)
        boxes: dict[int, tuple] = {}
        n_nodes = len(lod.nodes)
        for i in range(n_nodes):
            xyz = frame.to_local(lod.read_absolute(i))
            _, rgb, cls = lod.read(i)
            lo, hi = xyz.min(axis=0), xyz.max(axis=0)
            center = (lo + hi) / 2
            gw = GlbWriter()
            extra = {"_CLASSIFICATION": cls.astype(np.uint8)} if lod.has_classes else None
            prim = gw.primitive(to_y_up(xyz - center).astype(np.float32), mode=POINTS,
                                colors=rgb if lod.has_rgb else None, material=gw.material(), extra=extra)
            gw.mesh([prim], translation=to_y_up(center))
            gw.write(out_dir / "tiles" / f"{i}.glb")
            boxes[i] = (lo, hi)
            if i % 16 == 0:
                report(0.4 + 0.6 * (i + 1) / n_nodes, f"point tiles {i + 1}/{n_nodes}")

        def node(i: int) -> dict:
            kids = [node(int(c)) for c in lod.children[i] if c >= 0]
            lo_, hi_ = boxes[i]
            for k in kids:
                b = np.asarray(k["boundingVolume"]["box"])
                lo_ = np.minimum(lo_, b[:3] - b[[3, 7, 11]])
                hi_ = np.maximum(hi_, b[:3] + b[[3, 7, 11]])
            d = {"boundingVolume": {"box": box_of(lo_, hi_)},
                 "geometricError": lod.spacing(i) if kids else 0.0, "content": {"uri": f"tiles/{i}.glb"}}
            if kids:
                d["children"] = kids
            return d

        roots = [int(r) for r in lod.roots]
        if len(roots) == 1:
            tree = node(roots[0])
        else:
            kids = [node(r) for r in roots]
            b = np.array([k["boundingVolume"]["box"] for k in kids])
            ext = b[:, [3, 7, 11]]
            tree = {"boundingVolume": {"box": box_of((b[:, :3] - ext).min(axis=0), (b[:, :3] + ext).max(axis=0))},
                    "geometricError": max(lod.spacing(r) for r in roots), "children": kids}
        tree["transform"] = frame.matrix()
        tree["refine"] = "ADD"
        write_tileset(out_dir / "tileset.json", tree, 2.0 * max(tree["geometricError"], lod.spacing(roots[0])),
                      {"crs": crs, "origin": [frame.lat, frame.lon, frame.h]})
        return {"tiles": n_nodes, "points": int(lod.count)}
    finally:
        lod.close()
        shutil.rmtree(octree_dir, ignore_errors=True)
