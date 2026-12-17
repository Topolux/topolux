"""Seamlines of the orthomosaic: which photo each cell comes from, and areas given to a chosen photo.

The orthomosaic step writes ``ortho_sources.tif`` beside ``orthomosaic.tif``:
for every cell the number of the photo that sees it best (0 where no photo
covers it), with the photo names in ``ortho_sources.json``. The borders
between areas of different photos are the seamlines.

A *source edit* is a polygon and a photo: inside the polygon only that photo
colours the orthomosaic, for example to move a seamline off a building or to
take a car park from a photo without cars. Cells the photo does not see (out
of its frame or hidden behind something) keep the usual choice. Edits are
kept in ``ortho_edits.geojson`` beside ``topolux.toml`` (``[ortho] edits``),
in the project's coordinate system; when they change, the next run rebuilds
only the orthomosaic tiles they touch. A later edit wins where two overlap.

>>> from topolux.raster import seams
>>> edits = seams.load_edits(cfg)
>>> edits.append(seams.SourceEdit("DJI_0042.JPG", [(452100, 4280200), (452130, 4280200), (452130, 4280230)]))
>>> seams.save_edits(cfg, edits)
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.core.camera import project
from topolux.core.files import replace_file

EDITS_FILE = "ortho_edits.geojson"
SOURCES_FILE = "ortho_sources.tif"
NAMES_FILE = "ortho_sources.json"


@dataclass
class SourceEdit:
    """Inside ``ring`` (closed polygon, true project coordinates) the orthomosaic takes ``photo``."""

    photo: str
    ring: list[tuple[float, float]]
    holes: list[list[tuple[float, float]]] = field(default_factory=list)

    def __post_init__(self):
        self.photo = str(self.photo).strip()
        if not self.photo:
            raise ValueError("a source edit needs a photo")
        self.ring = _clean_ring(self.ring)
        self.holes = [_clean_ring(h) for h in self.holes]
        if len(self.ring) < 3:
            raise ValueError("a source edit needs a polygon of three or more corners")

    def bounds(self) -> tuple[float, float, float, float]:
        a = np.asarray(self.ring, float)
        return float(a[:, 0].min()), float(a[:, 1].min()), float(a[:, 0].max()), float(a[:, 1].max())

    def key(self) -> str:
        """Identity of the edit (photo and shape), for telling which edits changed."""
        payload = json.dumps([self.photo, self.ring, self.holes], separators=(",", ":"))
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def area(self) -> float:
        def a(r):
            p = np.asarray(r, float)
            return 0.5 * abs(float(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1))))

        return a(self.ring) - sum(a(h) for h in self.holes if len(h) >= 3)


def _clean_ring(pts) -> list[tuple[float, float]]:
    out = []
    for p in pts:
        x, y = float(p[0]), float(p[1])
        if not (np.isfinite(x) and np.isfinite(y)):
            raise ValueError("polygon corners must be numbers")
        if not out or (x, y) != out[-1]:
            out.append((round(x, 4), round(y, 4)))
    if len(out) > 1 and out[0] == out[-1]:
        out.pop()
    return out


# -- edits file -----------------------------------------------------------------------------
def edits_path(cfg) -> Path | None:
    """Where the project keeps its source edits (None when ``[ortho] edits`` is empty)."""
    name = getattr(cfg.ortho, "edits", EDITS_FILE)
    if not name:
        return None
    return cfg.resolve(Path(name))


def read_edits(path) -> tuple[list[SourceEdit], str | None]:
    """Edits and their coordinate system from a GeoJSON file; a missing file has none."""
    p = Path(path)
    if not p.is_file():
        return [], None
    doc = json.loads(p.read_text(encoding="utf-8"))
    crs = ((doc.get("crs") or {}).get("properties") or {}).get("name")
    edits = []
    for f in doc.get("features", []):
        g = f.get("geometry") or {}
        props = f.get("properties") or {}
        photo = props.get("photo")
        if not photo:
            continue
        polys = [g.get("coordinates")] if g.get("type") == "Polygon" else \
            g.get("coordinates", []) if g.get("type") == "MultiPolygon" else []
        for rings in polys:
            if rings:
                edits.append(SourceEdit(photo, [tuple(c[:2]) for c in rings[0]],
                                        [[tuple(c[:2]) for c in h] for h in rings[1:]]))
    return edits, crs


def write_edits(path, edits: list[SourceEdit], crs: str | None = None) -> Path:
    """Write ``edits`` as a GeoJSON polygon layer (``photo`` attribute), in order."""
    feats = []
    for k, e in enumerate(edits, 1):
        rings = [[list(c) for c in e.ring + e.ring[:1]]] + [[list(c) for c in h + h[:1]] for h in e.holes]
        feats.append({"type": "Feature", "properties": {"photo": e.photo, "order": k},
                      "geometry": {"type": "Polygon", "coordinates": rings}})
    doc = {"type": "FeatureCollection", "name": "ortho_edits", "features": feats}
    if crs:
        doc["crs"] = {"type": "name", "properties": {"name": crs}}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    replace_file(tmp, p)
    return p


def load_edits(cfg) -> list[SourceEdit]:
    p = edits_path(cfg)
    return read_edits(p)[0] if p is not None else []


def save_edits(cfg, edits: list[SourceEdit], crs: str | None = None) -> Path:
    p = edits_path(cfg)
    if p is None:
        raise ValueError("source edits are turned off: [ortho] edits is empty")
    return write_edits(p, edits, crs or read_edits(p)[1] or cfg.crs.target)


def signature(cfg) -> str:
    """Hash of the current edits (empty string when there are none); part of the orthomosaic's cache key."""
    edits = load_edits(cfg)
    if not edits:
        return ""
    return hashlib.sha256("|".join(e.key() for e in edits).encode()).hexdigest()[:16]


# -- rasterizing -----------------------------------------------------------------------------
def forced_sources(edits: list[SourceEdit], ids: dict[str, int], x_left: float, y_top: float, res: float,
                   nrows: int, ncols: int) -> np.ndarray | None:
    """int32 grid of the photo id each cell is given to (-1 = free); None when no edit touches the grid.

    ``x_left`` and ``y_top`` are in the same (true) coordinates as the edits. Edits naming photos
    that are not in ``ids`` are skipped.
    """
    x_right, y_bottom = x_left + ncols * res, y_top - nrows * res
    out = None
    for e in edits:
        i = ids.get(e.photo)
        if i is None:
            continue
        x0, y0, x1, y1 = e.bounds()
        if x1 < x_left or x0 > x_right or y1 < y_bottom or y0 > y_top:
            continue
        rings = [e.ring] + [h for h in e.holes if len(h) >= 3]
        xy = np.concatenate([np.asarray(r, float) for r in rings])
        offsets = np.cumsum([0] + [len(r) for r in rings])
        m = accel.polygon_mask(xy, offsets, x_left, y_top, res, nrows, ncols).astype(bool)
        if not m.any():
            continue
        if out is None:
            out = np.full((nrows, ncols), -1, np.int32)
        out[m] = i
    return out


def cells_of(edits: list[SourceEdit], x_left: float, y_top: float, res: float, nrows: int,
             ncols: int) -> list[tuple[int, int, int, int]]:
    """Grid windows (r0, r1, c0, c1) of the edits' bounds, clipped to the grid."""
    out = []
    for e in edits:
        x0, y0, x1, y1 = e.bounds()
        c0, c1 = int(np.floor((x0 - x_left) / res)) - 1, int(np.ceil((x1 - x_left) / res)) + 1
        r0, r1 = int(np.floor((y_top - y1) / res)) - 1, int(np.ceil((y_top - y0) / res)) + 1
        r0, r1, c0, c1 = max(r0, 0), min(r1, nrows), max(c0, 0), min(c1, ncols)
        if r1 > r0 and c1 > c0:
            out.append((r0, r1, c0, c1))
    return out


# -- photos for a place ------------------------------------------------------------------------
@dataclass
class PhotoChoice:
    name: str
    score: float  # 0 at the photo centre, 1 in a corner (the measure the orthomosaic picks by)
    uv: tuple[float, float]  # pixel of the place in the photo


def photos_at(recon, x: float, y: float, z: float, edge_margin: float = 0.02, limit: int | None = None,
              local: bool = False) -> list[PhotoChoice]:
    """Photos that see the ground point (x, y, z), closest to their centre first.

    Coordinates are true project coordinates unless ``local`` (the model frame, offset removed).
    No visibility test: a photo may see the point hidden behind something.
    """
    off = np.zeros(3) if local else np.asarray(recon.frame.offset, float)
    P = (np.array([[x, y, z]], float) - off)
    out = []
    for i in recon.registered_ids:
        rec = recon.images[i]
        cam = recon.cameras[rec.camera_id]
        pose = recon.poses[i]
        uv, depth = project(P, pose.R, pose.t, cam.brown)
        u, v = float(uv[0, 0]), float(uv[0, 1])
        if not (depth[0] > 0 and np.isfinite(u) and np.isfinite(v)):
            continue
        w, h = cam.width, cam.height
        mu, mv = edge_margin * w, edge_margin * h
        if not (mu <= u <= w - mu and mv <= v <= h - mv):
            continue
        du, dv = (u - w / 2) / (w / 2), (v - h / 2) / (h / 2)
        out.append(PhotoChoice(rec.name, float(np.sqrt((du * du + dv * dv) / 2.0)), (u, v)))
    out.sort(key=lambda c: (c.score, c.name))
    return out[:limit] if limit else out


# -- the source map --------------------------------------------------------------------------------
def label_names(recon) -> tuple[dict[int, int], list[str]]:
    """Value of each image id in the source map (1, 2, ...) and the names by value - 1."""
    ids = sorted(recon.registered_ids)
    return {i: k + 1 for k, i in enumerate(ids)}, [recon.images[i].name for i in ids]


def label_dtype(n: int):
    return np.uint16 if n < 65535 else np.uint32


class SourceMap:
    """Read access to ``ortho_sources.tif``: the photo under a point and seamlines of a window."""

    def __init__(self, tif):
        from topolux.raster.geotiff import GeoTiffReader

        self.path = Path(tif)
        self.reader = GeoTiffReader(self.path)
        meta = json.loads((self.path.parent / NAMES_FILE).read_text(encoding="utf-8"))
        self.names: list[str] = list(meta.get("photos", []))
        self.geo = self.reader.geo
        self.rows, self.cols = self.reader.rows, self.reader.cols

    @classmethod
    def beside(cls, ortho_tif) -> "SourceMap | None":
        p = Path(ortho_tif).parent / SOURCES_FILE
        if not p.is_file() or not (p.parent / NAMES_FILE).is_file():
            return None
        try:
            return cls(p)
        except (OSError, ValueError, KeyError):
            return None

    def name(self, value: int) -> str | None:
        return self.names[value - 1] if 0 < value <= len(self.names) else None

    def photo_at(self, x: float, y: float) -> str | None:
        g = self.geo
        c, r = int(np.floor((x - g.x_left) / g.res)), int(np.floor((g.y_top - y) / g.res))
        if not (0 <= r < self.rows and 0 <= c < self.cols):
            return None
        return self.name(int(self.reader.read(r, c, 1, 1)[0, 0, 0]))

    def window(self, r0: int, c0: int, rows: int, cols: int, step: int = 1) -> np.ndarray:
        """Values of a window, every ``step``-th cell (2D)."""
        a = self.reader.read(r0, c0, rows, cols)[:, :, 0]
        return a[::step, ::step] if step > 1 else a


def seam_mask(labels: np.ndarray) -> np.ndarray:
    """True on cells next to a cell from another photo (both sides covered)."""
    a = np.asarray(labels)
    m = np.zeros(a.shape, bool)
    h = (a[:, 1:] != a[:, :-1]) & (a[:, 1:] > 0) & (a[:, :-1] > 0)
    v = (a[1:, :] != a[:-1, :]) & (a[1:, :] > 0) & (a[:-1, :] > 0)
    m[:, 1:] |= h
    m[:, :-1] |= h
    m[1:, :] |= v
    m[:-1, :] |= v
    return m


def photo_colors(n: int) -> np.ndarray:
    """(n + 1, 3) uint8 colours, one per photo value (0 black); neighbouring values differ in hue."""
    k = np.arange(n + 1, dtype=float)
    hue = (k * 0.6180339887) % 1.0
    s, v = 0.65, 0.95
    sector = np.floor(hue * 6).astype(int) % 6
    f = hue * 6 - np.floor(hue * 6)
    p, q, t = np.full_like(f, v * (1 - s)), v * (1 - f * s), v * (1 - (1 - f) * s)
    vv = np.full_like(f, v)
    choices = [(vv, t, p), (q, vv, p), (p, vv, t), (p, q, vv), (t, p, vv), (vv, p, q)]
    rgb = np.zeros((n + 1, 3))
    for j, (r, g, b) in enumerate(choices):
        sel = sector == j
        rgb[sel] = np.stack([r[sel], g[sel], b[sel]], 1)
    out = (rgb * 255).astype(np.uint8)
    out[0] = 0
    return out


__all__ = ["EDITS_FILE", "NAMES_FILE", "SOURCES_FILE", "PhotoChoice", "SourceEdit", "SourceMap", "cells_of",
           "edits_path", "forced_sources", "label_names", "load_edits", "photo_colors", "photos_at", "read_edits",
           "save_edits", "seam_mask", "signature", "write_edits"]
