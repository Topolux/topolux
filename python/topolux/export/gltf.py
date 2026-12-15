"""Writing and reading glTF 2.0 binary files (GLB).

Only what Topolux needs: triangle meshes with a texture or vertex colours, and
point clouds with colours. Materials are unlit (``KHR_materials_unlit``),
since the colours already come from the photos. glTF is y-up; the callers pass
z-up coordinates and :func:`to_y_up` turns them.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np

GLB_MAGIC = 0x46546C67  # "glTF"
CHUNK_JSON = 0x4E4F534A
CHUNK_BIN = 0x004E4942

FLOAT, UBYTE, USHORT, UINT = 5126, 5121, 5123, 5125
ARRAY_BUFFER, ELEMENT_ARRAY_BUFFER = 34962, 34963
POINTS, TRIANGLES = 0, 4
_COMPONENT = {np.dtype(np.float32): FLOAT, np.dtype(np.uint8): UBYTE, np.dtype(np.uint16): USHORT,
              np.dtype(np.uint32): UINT}
_TYPE = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4"}
_NUMPY = {FLOAT: np.float32, UBYTE: np.uint8, USHORT: np.uint16, UINT: np.uint32}
_WIDTH = {v: k for k, v in _TYPE.items()}


def to_y_up(xyz: np.ndarray) -> np.ndarray:
    """z-up (east, north, up) to glTF's y-up: (x, z, -y)."""
    xyz = np.asarray(xyz)
    return np.stack([xyz[..., 0], xyz[..., 2], -xyz[..., 1]], axis=-1)


def from_y_up(xyz: np.ndarray) -> np.ndarray:
    xyz = np.asarray(xyz)
    return np.stack([xyz[..., 0], -xyz[..., 2], xyz[..., 1]], axis=-1)


def encode_image(rgb: np.ndarray, quality: int = 85) -> tuple[bytes, str]:
    """JPEG bytes of an RGB image (PNG for images with an alpha channel)."""
    from PIL import Image

    buf = io.BytesIO()
    im = Image.fromarray(np.ascontiguousarray(rgb))
    if im.mode == "RGBA":
        im.save(buf, "PNG")
        return buf.getvalue(), "image/png"
    im.convert("RGB").save(buf, "JPEG", quality=int(quality))
    return buf.getvalue(), "image/jpeg"


class GlbWriter:
    """Collects buffers, accessors, images, materials and meshes; :meth:`write` makes the GLB."""

    def __init__(self, extras: dict | None = None):
        self.doc: dict = {"asset": {"version": "2.0", "generator": "Topolux"}, "scene": 0,
                          "scenes": [{"nodes": []}], "nodes": [], "meshes": [], "accessors": [],
                          "bufferViews": [], "buffers": [{"byteLength": 0}]}
        if extras:
            self.doc["asset"]["extras"] = extras
        self.bin = bytearray()

    # -- low level -------------------------------------------------------------------------
    def _view(self, data: bytes, target: int | None = None) -> int:
        while len(self.bin) % 4:
            self.bin.append(0)
        view = {"buffer": 0, "byteOffset": len(self.bin), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        self.bin += data
        self.doc["bufferViews"].append(view)
        return len(self.doc["bufferViews"]) - 1

    def accessor(self, arr: np.ndarray, target: int | None = ARRAY_BUFFER, normalized: bool = False,
                 bounds: bool = False) -> int:
        arr = np.ascontiguousarray(arr)
        comp = _COMPONENT[arr.dtype]
        width = 1 if arr.ndim == 1 else arr.shape[1]
        row = arr.dtype.itemsize * width
        if target == ARRAY_BUFFER and row % 4:
            # vertex attributes must start on 4-byte boundaries: pad the rows (e.g. RGB colours)
            stride = row + (-row % 4)
            padded = np.zeros((len(arr), stride), np.uint8)
            padded[:, :row] = arr.reshape(len(arr), -1).view(np.uint8).reshape(len(arr), row)
            view = self._view(padded.tobytes(), target)
            self.doc["bufferViews"][view]["byteStride"] = stride
        else:
            view = self._view(arr.tobytes(), target)
        acc = {"bufferView": view, "componentType": comp, "count": int(len(arr)), "type": _TYPE[width]}
        if normalized:
            acc["normalized"] = True
        if bounds and len(arr):
            acc["min"] = [float(x) for x in np.atleast_1d(arr.min(axis=0))]
            acc["max"] = [float(x) for x in np.atleast_1d(arr.max(axis=0))]
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def _add(self, key: str, item: dict) -> int:
        self.doc.setdefault(key, []).append(item)
        return len(self.doc[key]) - 1

    def _unlit(self):
        used = self.doc.setdefault("extensionsUsed", [])
        if "KHR_materials_unlit" not in used:
            used.append("KHR_materials_unlit")

    # -- content ---------------------------------------------------------------------------
    def texture(self, rgb: np.ndarray | None = None, quality: int = 85,
                encoded: tuple[bytes, str] | None = None) -> int:
        data, mime = encoded if encoded is not None else encode_image(rgb, quality)
        image = self._add("images", {"bufferView": self._view(data), "mimeType": mime})
        if "samplers" not in self.doc:
            # linear filtering, edges clamped: atlas charts must not bleed into each other
            self.doc["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        return self._add("textures", {"sampler": 0, "source": image})

    def material(self, texture: int | None = None, name: str | None = None) -> int:
        self._unlit()
        pbr: dict = {"metallicFactor": 0.0, "roughnessFactor": 1.0}
        if texture is not None:
            pbr["baseColorTexture"] = {"index": texture}
        mat = {"pbrMetallicRoughness": pbr, "doubleSided": True, "extensions": {"KHR_materials_unlit": {}}}
        if name:
            mat["name"] = name
        return self._add("materials", mat)

    def primitive(self, positions: np.ndarray, indices: np.ndarray | None = None, uv: np.ndarray | None = None,
                  colors: np.ndarray | None = None, material: int | None = None, mode: int = TRIANGLES,
                  extra: dict | None = None) -> dict:
        """A primitive (``positions`` y-up float32, ``uv`` with v down, ``colors`` uint8 RGB)."""
        attrs = {"POSITION": self.accessor(np.asarray(positions, np.float32), bounds=True)}
        if uv is not None:
            attrs["TEXCOORD_0"] = self.accessor(np.asarray(uv, np.float32))
        if colors is not None:
            attrs["COLOR_0"] = self.accessor(np.asarray(colors, np.uint8), normalized=True)
        for name, arr in (extra or {}).items():
            attrs[name] = self.accessor(np.asarray(arr))
        prim: dict = {"attributes": attrs, "mode": mode}
        if indices is not None:
            idx = np.asarray(indices).ravel()
            idx = idx.astype(np.uint16 if len(positions) < 65536 else np.uint32)
            prim["indices"] = self.accessor(idx, ELEMENT_ARRAY_BUFFER)
        if material is not None:
            prim["material"] = material
        return prim

    def mesh(self, primitives: list[dict], translation=None, name: str | None = None) -> int:
        m = self._add("meshes", {"primitives": primitives})
        node: dict = {"mesh": m}
        if translation is not None:
            node["translation"] = [float(x) for x in translation]
        if name:
            node["name"] = name
        n = self._add("nodes", node)
        self.doc["scenes"][0]["nodes"].append(n)
        return n

    # -- output ----------------------------------------------------------------------------
    def to_bytes(self) -> bytes:
        while len(self.bin) % 4:
            self.bin.append(0)
        self.doc["buffers"][0]["byteLength"] = len(self.bin)
        for key in ("meshes", "accessors", "bufferViews"):
            if not self.doc[key]:
                del self.doc[key]
        js = json.dumps(self.doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        total = 12 + 8 + len(js) + (8 + len(self.bin) if self.bin else 0)
        out = bytearray(struct.pack("<III", GLB_MAGIC, 2, total))
        out += struct.pack("<II", len(js), CHUNK_JSON) + js
        if self.bin:
            out += struct.pack("<II", len(self.bin), CHUNK_BIN) + self.bin
        return bytes(out)

    def write(self, path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_bytes())
        return path


# -- meshes ------------------------------------------------------------------------------------

def unique_rows(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """First row of each distinct row of an integer array and the group of every row
    (like ``np.unique(axis=0)``, several times faster)."""
    a = np.asarray(a)
    if not len(a):
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    order = np.lexsort(a.T[::-1])
    s = a[order]
    new = np.ones(len(a), bool)
    new[1:] = np.any(s[1:] != s[:-1], axis=1)
    inv = np.empty(len(a), np.int64)
    inv[order] = np.cumsum(new) - 1
    return order[new], inv


def weld_corners(faces: np.ndarray, uv: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """glTF has one UV per vertex: one vertex per distinct (vertex, UV) pair of the face corners.

    Returns the source vertex of each new vertex, the new faces and the new UVs.
    """
    faces = np.asarray(faces, np.int64)
    if uv is None:
        used, inv = np.unique(faces.ravel(), return_inverse=True)
        return used, inv.reshape(-1, 3), None
    uvf = np.ascontiguousarray(uv, np.float32).reshape(-1, 2)
    flat = faces.reshape(-1)
    first, inv = unique_rows(np.c_[flat, uvf.view(np.int32).reshape(-1, 2).astype(np.int64)])
    return flat[first], inv.reshape(-1, 3), uvf[first]


def mesh_primitives(gw: GlbWriter, vertices: np.ndarray, faces: np.ndarray, uv: np.ndarray | None = None,
                    page: np.ndarray | None = None, pages: list | None = None, colors: np.ndarray | None = None,
                    quality: int = 85) -> list[dict]:
    """Primitives of a mesh: one per texture page (``uv`` per face corner, v down), or one with vertex colours.

    ``vertices`` are y-up, relative to the node translation. ``pages`` holds RGB arrays or encoded
    ``(bytes, mime)`` images.
    """
    prims = []
    if uv is not None and pages:
        for p, img in enumerate(pages):
            sel = np.flatnonzero(page == p)
            if not len(sel):
                continue
            src, f, puv = weld_corners(faces[sel], uv[sel])
            tex = gw.texture(encoded=img) if isinstance(img, tuple) else gw.texture(img, quality)
            prims.append(gw.primitive(vertices[src], f, uv=puv, material=gw.material(tex)))
    else:
        src, f, _ = weld_corners(faces, None)
        prims.append(gw.primitive(vertices[src], f, colors=None if colors is None else colors[src],
                                  material=gw.material()))
    return prims


# -- reading (tests and tools) -----------------------------------------------------------------

def read_glb(path_or_bytes) -> tuple[dict, bytes]:
    """The JSON and binary chunk of a GLB file."""
    data = path_or_bytes if isinstance(path_or_bytes, (bytes, bytearray)) else Path(path_or_bytes).read_bytes()
    magic, version, total = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC or version != 2:
        raise ValueError("not a glTF 2.0 binary file")
    jlen, jtype = struct.unpack_from("<II", data, 12)
    doc = json.loads(bytes(data[20:20 + jlen]))
    pos = 20 + jlen
    binary = b""
    if pos < total:
        blen, _ = struct.unpack_from("<II", data, pos)
        binary = bytes(data[pos + 8:pos + 8 + blen])
    return doc, binary


def accessor_array(doc: dict, binary: bytes, index: int) -> np.ndarray:
    acc = doc["accessors"][index]
    view = doc["bufferViews"][acc["bufferView"]]
    width = _WIDTH[acc["type"]]
    dt = np.dtype(_NUMPY[acc["componentType"]])
    stride = view.get("byteStride", dt.itemsize * width)
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    raw = np.frombuffer(binary, np.uint8, count=stride * (acc["count"] - 1) + dt.itemsize * width
                        if acc["count"] else 0, offset=start)
    rows = np.lib.stride_tricks.as_strided(raw, (acc["count"], dt.itemsize * width), (stride, 1))
    out = np.ascontiguousarray(rows).view(dt).reshape(acc["count"], width)
    return out[:, 0] if width == 1 else out
