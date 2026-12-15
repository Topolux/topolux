"""Read project outputs for the viewers, without any Qt import."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# raster products: (artifact key, title, preview file next to the GeoTIFF)
RASTERS = (
    ("ortho", "Orthomosaic", "orthomosaic_preview.png"),
    ("dsm", "Surface model (DSM)", "dsm_preview.png"),
    ("dtm", "Terrain model (DTM)", "dtm_preview.png"),
    ("reflectance", "Reflectance", None),
    ("temperature", "Temperature", None),
)
# point clouds: (artifact key, title)
CLOUDS = (
    ("classified_las", "Classified point cloud"),
    ("dense_las", "Dense point cloud"),
    ("dense_cloud", "Dense point cloud (PLY)"),
    ("ground_las", "Ground points"),
    ("sparse", "Sparse point cloud"),
)
CLASS_COLORS = {0: (150, 150, 150), 1: (150, 150, 150), 2: (166, 120, 72), 3: (140, 200, 90), 4: (70, 160, 60),
                5: (30, 110, 40), 6: (230, 80, 70), 7: (240, 60, 200), 9: (60, 120, 230), 18: (240, 60, 200)}


@dataclass
class RasterLayer:
    key: str
    title: str
    tif: Path
    preview: Path | None


def raster_layers(outputs: dict[str, Path]) -> list[RasterLayer]:
    out = []
    for key, title, prev in RASTERS:
        tif = outputs.get(key)
        if tif is None or Path(tif).suffix.lower() not in (".tif", ".tiff"):
            continue
        p = None
        if prev and (Path(tif).parent / prev).exists():
            p = Path(tif).parent / prev
        else:
            cand = sorted(Path(tif).parent.glob("*preview*.png"))
            p = cand[0] if cand else None
        out.append(RasterLayer(key, title, Path(tif), p))
    return out


def cloud_sources(outputs: dict[str, Path]) -> list[tuple[str, str, Path]]:
    out = []
    for key, title in CLOUDS:
        p = outputs.get(key)
        if p is None:
            continue
        if key == "sparse":
            if (Path(p) / "reconstruction.json").exists():
                out.append((key, title, Path(p)))
        elif Path(p).is_file():
            out.append((key, title, Path(p)))
    return out


def model_dir(outputs: dict[str, Path]) -> Path | None:
    for key in ("oriented", "georef", "sparse"):
        p = outputs.get(key)
        if p is not None and (Path(p) / "reconstruction.json").exists():
            return Path(p)
    return None


def camera_centers(directory: Path) -> tuple[list[str], np.ndarray, str | None]:
    """Image names, world camera centres and the CRS of a saved reconstruction (poses only)."""
    meta = json.loads((Path(directory) / "reconstruction.json").read_text())
    off = np.array(meta.get("frame", {}).get("offset", [0, 0, 0]), float)
    names = {int(im["id"]): im.get("name", str(im["id"])) for im in meta.get("images", [])}
    ids, cs = [], []
    for i, p in meta.get("poses", {}).items():
        R = np.array(p["R"], float).reshape(3, 3)
        t = np.array(p["t"], float)
        cs.append(-R.T @ t)
        ids.append(names.get(int(i), str(i)))
    xyz = np.array(cs).reshape(-1, 3) + off
    return ids, xyz, meta.get("frame", {}).get("crs")


def control_points(workdir: Path) -> list[dict]:
    p = Path(workdir) / "control" / "control.json"
    if not p.exists():
        return []
    try:
        d = json.loads(p.read_text())
    except (OSError, ValueError):
        return []
    return [{"name": q["name"], "xyz": q["xyz"], "role": q.get("role", "gcp"), "crs": d.get("crs")}
            for q in d.get("points", []) if q.get("role") != "mtp" and None not in q["xyz"]]


@dataclass
class Cloud:
    xyz: np.ndarray  # float64, world coordinates
    rgb: np.ndarray | None
    classes: np.ndarray | None
    total: int


def _las_header(path):
    import struct

    with open(path, "rb") as fh:
        head = fh.read(227)
    vals = struct.unpack("<4sHHIHH8sBB32s32sHHHIIBHI5I3d3d6d", head)
    return vals[14], vals[16], vals[17], vals[18], np.array(vals[24:27]), np.array(vals[27:30])


def load_cloud(path: Path, max_points: int = 1_500_000, offset=None) -> Cloud:
    """A point cloud thinned to at most ``max_points`` (memory-mapped, so large files open quickly)."""
    path = Path(path)
    if path.is_dir():  # a saved reconstruction: its sparse points
        meta = json.loads((path / "reconstruction.json").read_text())
        a = np.load(path / "arrays.npz")
        off = np.array(meta.get("frame", {}).get("offset", [0, 0, 0]), float)
        xyz, rgb = a["points"] + off, a["colors"]
        n = len(xyz)
        k = max(1, int(np.ceil(n / max_points)))
        return Cloud(xyz[::k], rgb[::k], None, n)
    if path.suffix.lower() == ".las":
        start, fmt, rec_len, n, scale, off = _las_header(path)
        if fmt != 2:
            raise ValueError("only LAS point format 2 is supported")
        dt = np.dtype([("X", "<i4"), ("Y", "<i4"), ("Z", "<i4"), ("intensity", "<u2"), ("flags", "u1"),
                       ("classification", "u1"), ("rest", f"V{rec_len - 12 - 4 - 6}"),
                       ("red", "<u2"), ("green", "<u2"), ("blue", "<u2")])
        rec = np.memmap(path, dtype=dt, mode="r", offset=start, shape=(n,))
        k = max(1, int(np.ceil(n / max_points)))
        r = np.array(rec[::k])
        xyz = np.stack([r["X"], r["Y"], r["Z"]], axis=1) * scale + off
        rgb = (np.stack([r["red"], r["green"], r["blue"]], axis=1) // 257).astype(np.uint8)
        cls = r["classification"] & 0x1F
        return Cloud(xyz, rgb, cls if cls.any() else None, n)
    from topolux.io.pointcloud import read_ply

    xyz, rgb, _ = read_ply(path)
    n = len(xyz)
    k = max(1, int(np.ceil(n / max_points)))
    xyz = np.asarray(xyz[::k], float)
    if offset is None:
        fr = path.parent / "frame.json"
        if fr.exists():
            try:
                offset = json.loads(fr.read_text()).get("offset")
            except ValueError:
                offset = None
    if offset is not None:
        xyz = xyz + np.asarray(offset, float)
    return Cloud(xyz, None if rgb is None else np.asarray(rgb[::k]), None, n)


def report_data(workdir: Path) -> dict:
    p = Path(workdir) / "report" / "report.json"
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def raster_stats(tif: Path, max_cells: int = 4_000_000) -> tuple[float, float] | None:
    """2nd and 98th percentile of a single-band float raster (from a thinned read)."""
    from topolux.raster.geotiff import GeoTiffReader

    r = GeoTiffReader(tif)
    if r.bands != 1 or r.dtype.kind != "f":
        return None
    if r.rows * r.cols <= max_cells:
        a = r.read()[..., 0]
    else:  # a band of rows through the middle keeps the read small
        h = max(1, max_cells // r.cols)
        a = r.read(r.rows // 2 - h // 2, 0, h, r.cols)[..., 0]
    if r.geo.nodata is not None:
        a = np.where(a == r.geo.nodata, np.nan, a)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    lo, hi = np.percentile(a, [2, 98])
    return float(lo), float(hi)
