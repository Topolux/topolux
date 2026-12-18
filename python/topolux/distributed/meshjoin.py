"""Join the meshes of a block processed in parts into the project's mesh.

Each part's mesh reaches past its core box into the overlap with its neighbours. The
joined mesh keeps, from each part, the faces whose centre lies in that part's core box, so
nothing is doubled; vertices are shifted to one common frame offset. The texture pages are
not read: they are linked into the joined mesh's folder where the file system allows it,
otherwise the material file refers to them where they are. Only one part's geometry is in
memory at a time while the OBJ file is written; the PLY file is written from the kept
faces of all parts.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import numpy as np

from topolux.distributed.partition import Box
from topolux.mesh.mesh import Mesh, read_obj_textured, read_ply, write_ply

log = logging.getLogger(__name__)

MESH_DIR = "mesh"


def part_meshes(workdirs: list[tuple[Path, Box]]) -> list[tuple[Path, Path | None, Box]]:
    """(OBJ, PLY or None, core box) of every part that has a mesh."""
    out = []
    for w, box in workdirs:
        obj = w / "mesh" / "mesh.obj"
        if obj.exists():
            ply = w / "mesh" / "mesh.ply"
            out.append((obj, ply if ply.exists() else None, box))
    return out


def _offset(obj: Path) -> np.ndarray:
    from topolux.draw3d.index import read_offset

    return np.asarray(read_offset(obj), np.float64)


def _keep(V: np.ndarray, F: np.ndarray, off: np.ndarray, box: Box) -> np.ndarray:
    """Indices of the faces whose centre (true coordinates) lies in the core box."""
    if not len(F):
        return np.zeros(0, np.int64)
    cen = V[F].mean(axis=1)
    return np.nonzero(box.contains(cen[:, 0] + off[0], cen[:, 1] + off[1]))[0]


def _compact(F: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """The used vertex indices and the faces renumbered onto them."""
    used = np.zeros(n, bool)
    used[F.ravel()] = True
    remap = np.cumsum(used) - 1
    return np.nonzero(used)[0], remap[F]


def _page_file(src: Path, folder: Path, name: str) -> str:
    """The name the material file gives a part's texture page: a link in ``folder`` when the file
    system allows one, else the page's path relative to ``folder`` (or absolute on another drive)."""
    dst = folder / name
    dst.unlink(missing_ok=True)
    try:
        os.link(src, dst)
        return name
    except OSError:
        pass
    try:
        return os.path.relpath(src, folder).replace("\\", "/")
    except ValueError:  # another drive on Windows
        return str(src).replace("\\", "/")


def _rows(fh, fmt: str, arr: np.ndarray, chunk: int = 200_000) -> None:
    ints = "%d" in fmt
    for i in range(0, len(arr), chunk):
        part = arr[i:i + chunk]
        vals = part.ravel().tolist() if ints else tuple(part.ravel())
        fh.write((fmt * len(part)) % tuple(vals))


def join_meshes(parts: list[tuple[Path, Path | None, Box]], out_dir, crs: str | None = None) -> dict:
    """Write ``mesh.obj`` (with its material file and pages) and ``mesh.ply`` of the parts into
    ``out_dir``; returns what was written."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for old in out.iterdir():  # pages of an earlier join with other parts
        if old.is_file():
            old.unlink()
    if not parts:
        raise ValueError("no part has a mesh")
    off0 = _offset(parts[0][0])
    obj = out / "mesh.obj"
    tmp = out / "mesh.obj.part"  # renamed once complete, so a broken join leaves no mesh behind
    mtl: list[str] = []
    n_pages = n_v = n_vt = n_f = 0
    textured = False
    with open(tmp, "w") as fh:
        off_text = " ".join(repr(float(x)) for x in off0)
        fh.write(f"# Topolux mesh, joined from {len(parts)} parts\n# offset {off_text}\nmtllib mesh.mtl\n")
        for k, (src, _ply, box) in enumerate(parts):
            m, uv, page, files = read_obj_textured(src)
            off = _offset(src)
            keep = _keep(m.vertices, m.faces, off, box)
            vids, F = _compact(m.faces[keep], len(m.vertices))
            V = m.vertices[vids] + (off - off0)
            if m.colors is not None and uv is None:
                _rows(fh, "v %.4f %.4f %.4f %.3f %.3f %.3f\n", np.hstack([V, m.colors[vids] / 255.0]))
            else:
                _rows(fh, "v %.4f %.4f %.4f\n", V)
            F1 = F.astype(np.int64) + 1 + n_v
            if uv is not None and files:
                textured = True
                pg = page[keep]
                _rows(fh, "vt %.6f %.6f\n", uv[keep].reshape(-1, 2))
                T1 = np.arange(len(keep), dtype=np.int64).reshape(-1, 1) * 3 + 1 + n_vt + np.arange(3)
                for p, f in enumerate(files):
                    sel = np.nonzero(pg == p)[0]
                    if not len(sel):
                        continue
                    name = f"page{n_pages}"
                    ref = _page_file(Path(f), out, f"mesh_texture_{n_pages}{Path(f).suffix}")
                    mtl += [f"newmtl {name}", "Ka 1 1 1", "Kd 1 1 1", "Ks 0 0 0", "illum 1", f"map_Kd {ref}", ""]
                    n_pages += 1
                    fh.write(f"usemtl {name}\n")
                    _rows(fh, "f %d/%d %d/%d %d/%d\n", np.stack([F1[sel], T1[sel]], axis=2).reshape(-1, 6))
                n_vt += 3 * len(keep)
            else:
                _rows(fh, "f %d %d %d\n", F1)
            n_v += len(V)
            n_f += len(F)
            log.info("mesh of part %d of %d: %d of %d faces in its core area", k + 1, len(parts), len(F),
                     m.n_faces)
            del m, uv, page, V, F, F1
    (out / "mesh.mtl").write_text("\n".join(mtl) if textured else "")
    (out / "mesh_offset.xyz").write_text(" ".join(repr(float(x)) for x in off0) + "\n")
    os.replace(tmp, obj)
    ply = _join_ply(parts, out / "mesh.ply", off0, crs)
    return {"path": str(obj), "ply": str(ply) if ply else None, "parts": len(parts), "faces": n_f,
            "vertices": n_v, "pages": n_pages}


def _join_ply(parts, path: Path, off0: np.ndarray, crs: str | None) -> Path | None:
    if any(ply is None for _obj, ply, _box in parts):
        return None
    Vs, Fs, Cs = [], [], []
    base = 0
    for obj, ply, box in parts:
        m = read_ply(ply)
        off = _offset(obj)
        vids, F = _compact(m.faces[_keep(m.vertices, m.faces, off, box)], len(m.vertices))
        Vs.append(m.vertices[vids] + (off - off0))
        Fs.append(F + base)
        Cs.append(None if m.colors is None else m.colors[vids])
        base += len(vids)
    colors = np.concatenate(Cs) if all(c is not None for c in Cs) else None
    mesh = Mesh(np.concatenate(Vs), np.concatenate(Fs), colors)
    comments = ([f"crs {crs}"] if crs else []) + ["offset " + " ".join(map(repr, map(float, off0)))]
    return write_ply(path, mesh, comments=comments)
