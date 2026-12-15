"""Triangle mesh container and file formats (PLY, OBJ with texture atlas)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image


@dataclass
class Mesh:
    vertices: np.ndarray  # (N, 3) float64, stored frame (true coordinates minus the frame offset)
    faces: np.ndarray  # (M, 3) int32, counter-clockwise seen from outside
    colors: np.ndarray | None = None  # (N, 3) uint8

    def __post_init__(self):
        self.vertices = np.ascontiguousarray(self.vertices, dtype=np.float64).reshape(-1, 3)
        self.faces = np.ascontiguousarray(self.faces, dtype=np.int32).reshape(-1, 3)
        if self.colors is not None:
            self.colors = np.ascontiguousarray(self.colors, dtype=np.uint8).reshape(-1, 3)

    @property
    def n_vertices(self) -> int:
        return len(self.vertices)

    @property
    def n_faces(self) -> int:
        return len(self.faces)

    def face_normals(self, unit: bool = True) -> np.ndarray:
        v = self.vertices
        n = np.cross(v[self.faces[:, 1]] - v[self.faces[:, 0]], v[self.faces[:, 2]] - v[self.faces[:, 0]])
        if unit:
            ln = np.linalg.norm(n, axis=1, keepdims=True)
            n = n / np.where(ln > 0, ln, 1)
        return n

    def area(self) -> float:
        return float(0.5 * np.linalg.norm(self.face_normals(unit=False), axis=1).sum())

    def edges_to_faces(self) -> tuple[np.ndarray, np.ndarray]:
        """Pairs of faces that share an edge: (face_a, face_b)."""
        f = self.faces.astype(np.int64)
        e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
        e.sort(axis=1)
        owner = np.tile(np.arange(len(f)), 3)
        key = e[:, 0] * (self.n_vertices + 1) + e[:, 1]
        order = np.argsort(key, kind="stable")
        key, owner = key[order], owner[order]
        same = key[1:] == key[:-1]
        return owner[:-1][same], owner[1:][same]

    def compact(self) -> Mesh:
        """Drop unused vertices and degenerate faces."""
        f = self.faces
        good = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
        f = f[good]
        used = np.zeros(self.n_vertices, bool)
        used[f.ravel()] = True
        remap = np.cumsum(used) - 1
        return Mesh(self.vertices[used], remap[f], None if self.colors is None else self.colors[used])


@dataclass
class Texture:
    """Texture atlas: per face-corner UV coordinates on one of several pages."""

    uv: np.ndarray  # (M, 3, 2) float32, OBJ convention (v = 0 at the bottom)
    page: np.ndarray  # (M,) int32, atlas page of each face
    pages: list[np.ndarray] = field(default_factory=list)  # RGB uint8 images
    info: dict = field(default_factory=dict)


def write_ply(path, mesh: Mesh, comments=()) -> Path:
    """Binary little-endian PLY with vertex colours when the mesh has them."""
    path = Path(path)
    vfields = [("x", "<f8"), ("y", "<f8"), ("z", "<f8")]
    if mesh.colors is not None:
        vfields += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    va = np.empty(mesh.n_vertices, dtype=vfields)
    va["x"], va["y"], va["z"] = mesh.vertices.T
    if mesh.colors is not None:
        va["red"], va["green"], va["blue"] = mesh.colors.T
    fa = np.empty(mesh.n_faces, dtype=[("n", "u1"), ("i", "<i4", (3,))])
    fa["n"] = 3
    fa["i"] = mesh.faces
    head = ["ply", "format binary_little_endian 1.0", *[f"comment {c}" for c in comments],
            f"element vertex {mesh.n_vertices}"]
    names = {"<f8": "double", "u1": "uchar"}
    head += [f"property {names[t]} {n}" for n, t in vfields]
    head += [f"element face {mesh.n_faces}", "property list uchar int vertex_indices", "end_header"]
    with open(path, "wb") as fh:
        fh.write(("\n".join(head) + "\n").encode())
        fh.write(va.tobytes())
        fh.write(fa.tobytes())
    return path


_PLY_TYPES = {"char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1", "short": "<i2", "int16": "<i2",
              "ushort": "<u2", "uint16": "<u2", "int": "<i4", "int32": "<i4", "uint": "<u4", "uint32": "<u4",
              "float": "<f4", "float32": "<f4", "double": "<f8", "float64": "<f8"}


def read_ply(path) -> Mesh:
    """Read vertices, triangle faces and vertex colours of a PLY mesh (binary LE or ASCII)."""
    raw = Path(path).read_bytes()
    end = raw.index(b"end_header") + len(b"end_header")
    end = raw.index(b"\n", end) + 1
    lines = raw[:end].decode("ascii", "replace").splitlines()
    fmt = next(ln.split()[1] for ln in lines if ln.startswith("format"))
    elements: list[tuple[str, int, list]] = []
    for ln in lines:
        p = ln.split()
        if not p:
            continue
        if p[0] == "element":
            elements.append((p[1], int(p[2]), []))
        elif p[0] == "property" and elements:
            elements[-1][2].append(p[1:])
    pos = end
    verts = faces = colors = None
    text = raw[end:].decode("ascii", "replace").split() if fmt == "ascii" else None
    tpos = 0
    for name, count, props in elements:
        if fmt == "ascii":
            if name == "face":
                out = []
                for _ in range(count):
                    n = int(text[tpos])
                    out.append([int(x) for x in text[tpos + 1 : tpos + 1 + n]])
                    tpos += 1 + n
                faces = _triangulate(out)
                continue
            vals = np.array(text[tpos : tpos + count * len(props)], float).reshape(count, len(props))
            tpos += count * len(props)
            cols = {pr[-1]: vals[:, k] for k, pr in enumerate(props)}
        else:
            if any(pr[0] == "list" for pr in props):
                if name != "face" or len(props) != 1:
                    raise ValueError(f"unsupported PLY element {name}")
                ct, it = _PLY_TYPES[props[0][1]], _PLY_TYPES[props[0][2]]
                first = int(np.frombuffer(raw, ct, 1, pos)[0]) if count else 3
                rec = np.dtype([("n", ct), ("i", it, (first,))])
                arr = np.frombuffer(raw, rec, count, pos)
                if count and not (arr["n"] == first).all():
                    raise ValueError("PLY faces with mixed vertex counts are not supported")
                faces = _triangulate(arr["i"]) if first != 3 else np.asarray(arr["i"], np.int64)
                pos += rec.itemsize * count
                continue
            rec = np.dtype([(pr[-1], _PLY_TYPES[pr[0]]) for pr in props])
            arr = np.frombuffer(raw, rec, count, pos)
            pos += rec.itemsize * count
            cols = {n: arr[n] for n in rec.names}
        if name == "vertex":
            verts = np.column_stack([cols["x"], cols["y"], cols["z"]]).astype(np.float64)
            if all(k in cols for k in ("red", "green", "blue")):
                colors = np.column_stack([cols["red"], cols["green"], cols["blue"]]).astype(np.uint8)
    if verts is None:
        raise ValueError(f"{path}: no vertices")
    return Mesh(verts, np.zeros((0, 3), np.int32) if faces is None else faces, colors)


def _triangulate(polys) -> np.ndarray:
    tris = []
    for p in polys:
        p = list(p)
        for k in range(1, len(p) - 1):
            tris.append((p[0], p[k], p[k + 1]))
    return np.asarray(tris, np.int64).reshape(-1, 3)


def write_obj(path, mesh: Mesh, texture: Texture | None = None, offset=None, image_format: str = "jpg",
              quality: int = 92) -> list[Path]:
    """Wavefront OBJ; with a texture also an MTL file and one image per atlas page.

    Coordinates are written in the stored frame; ``offset`` (the frame
    offset) goes to a header comment and to ``<name>_offset.xyz`` so that
    viewers keep full precision and GIS tools can shift the mesh back.
    Returns the written files.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = [path]
    stem = path.stem
    head = ["# Topolux mesh"]
    if offset is not None:
        off = " ".join(repr(float(x)) for x in offset)
        head.append(f"# offset {off}")
        (path.parent / f"{stem}_offset.xyz").write_text(off + "\n")
        written.append(path.parent / f"{stem}_offset.xyz")
    if texture is not None:
        head.append(f"mtllib {stem}.mtl")
    f1 = mesh.faces.astype(np.int64) + 1
    with open(path, "w") as fh:
        fh.write("\n".join(head) + "\n")
        if mesh.colors is not None and texture is None:
            _write_rows(fh, "v %.4f %.4f %.4f %.3f %.3f %.3f\n", np.hstack([mesh.vertices, mesh.colors / 255.0]))
        else:
            _write_rows(fh, "v %.4f %.4f %.4f\n", mesh.vertices)
        if texture is None:
            _write_rows(fh, "f %d %d %d\n", f1)
        else:
            _write_rows(fh, "vt %.6f %.6f\n", texture.uv.reshape(-1, 2))
            mtl = [f"# Topolux texture atlas, {len(texture.pages)} pages"]
            for p, img in enumerate(texture.pages):
                name = f"{stem}_texture_{p}.{image_format}"
                im = Image.fromarray(img)
                if image_format == "jpg":
                    im.save(path.parent / name, quality=quality)
                else:
                    im.save(path.parent / name)
                written.append(path.parent / name)
                mtl += [f"newmtl page{p}", "Ka 1 1 1", "Kd 1 1 1", "Ks 0 0 0", "illum 1", f"map_Kd {name}", ""]
                sel = np.nonzero(texture.page == p)[0]
                if len(sel) == 0:
                    continue
                fh.write(f"usemtl page{p}\n")
                t1 = sel[:, None] * 3 + 1 + np.arange(3)
                rows = np.stack([f1[sel], t1], axis=2).reshape(-1, 6)
                _write_rows(fh, "f %d/%d %d/%d %d/%d\n", rows)
            (path.parent / f"{stem}.mtl").write_text("\n".join(mtl))
            written.append(path.parent / f"{stem}.mtl")
    return written


def _write_rows(fh, fmt: str, arr: np.ndarray, chunk: int = 200_000) -> None:
    """Format rows with one C-level ``%`` per chunk (several times faster than a Python loop)."""
    ints = "%d" in fmt
    for i in range(0, len(arr), chunk):
        part = arr[i : i + chunk]
        vals = part.ravel().tolist() if ints else tuple(part.ravel())
        fh.write((fmt * len(part)) % tuple(vals))


def read_obj(path) -> tuple[Mesh, np.ndarray | None]:
    """Vertices, faces and per face-corner UVs (or None) of an OBJ file written by :func:`write_obj`."""
    vs, vts, fs, fts = [], [], [], []
    for ln in Path(path).read_text().splitlines():
        if ln.startswith("v "):
            vs.append([float(x) for x in ln.split()[1:4]])
        elif ln.startswith("vt "):
            vts.append([float(x) for x in ln.split()[1:3]])
        elif ln.startswith("f "):
            parts = [p.split("/") for p in ln.split()[1:]]
            fs.append([int(p[0]) - 1 for p in parts])
            if len(parts[0]) > 1 and parts[0][1]:
                fts.append([int(p[1]) - 1 for p in parts])
    mesh = Mesh(np.array(vs), np.array(fs))
    uv = np.array(vts, np.float32)[np.array(fts)] if fts else None
    return mesh, uv


def read_obj_textured(path):
    """A mesh written by :func:`write_obj` with its texture: ``(mesh, uv, page, page_files)``.

    ``uv`` (M, 3, 2) and ``page`` (M,) are None without a texture; ``page_files`` lists the
    atlas images in page order. Vertex colours (``v x y z r g b``) come back in ``mesh.colors``.
    """
    path = Path(path)
    vs, vts = [], []
    faces: dict[str, list[str]] = {}
    cur = ""
    mtllib = None
    with open(path) as fh:
        for ln in fh:
            c = ln[:2]
            if c == "v ":
                vs.append(ln[2:])
            elif c == "vt":
                vts.append(ln[3:])
            elif c == "f ":
                faces.setdefault(cur, []).append(ln[2:])
            elif ln.startswith("usemtl "):
                cur = ln[7:].strip()
            elif ln.startswith("mtllib "):
                mtllib = ln[7:].strip()
    vals = np.array(" ".join(vs).split(), np.float64)
    width = len(vs[0].split()) if vs else 3
    V = vals.reshape(-1, width)
    colors = np.clip(np.round(V[:, 3:6] * 255), 0, 255).astype(np.uint8) if width >= 6 else None
    page_files: list[Path] = []
    names: list[str] = []
    if mtllib and (path.parent / mtllib).exists():
        for ln in (path.parent / mtllib).read_text().splitlines():
            if ln.startswith("newmtl "):
                names.append(ln[7:].strip())
            elif ln.startswith("map_Kd ") and names:
                page_files.append(path.parent / ln[7:].strip())
    order = names or sorted(faces)
    fs, fts, pg = [], [], []
    for key in ([k for k in order if k in faces] + [k for k in faces if k not in order]):
        rows = faces[key]
        nums = np.array(" ".join(rows).replace("/", " ").split(), np.int64)
        per = len(rows[0].replace("/", " ").split())
        nums = nums.reshape(len(rows), per)
        if per == 6:
            fs.append(nums[:, 0::2] - 1)
            fts.append(nums[:, 1::2] - 1)
        else:
            fs.append(nums[:, :3] - 1)
        pg.append(np.full(len(rows), order.index(key) if key in order else 0, np.int32))
    F = np.concatenate(fs) if fs else np.zeros((0, 3), np.int64)
    mesh = Mesh(V[:, :3], F, colors)
    if not fts or not vts:
        return mesh, None, None, []
    T = np.array(" ".join(vts).split(), np.float32).reshape(-1, 2)
    return mesh, T[np.concatenate(fts)], np.concatenate(pg), page_files
