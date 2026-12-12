"""Merge submodel products into one set of rasters and one point cloud.

Rasters are resampled (nearest cell) onto one grid that covers every
submodel, aligned to multiples of the finest resolution. Where submodels
overlap, each one is weighted by how deep the cell lies inside its core box,
so seams fade over ``blend`` metres instead of showing a step. Point clouds
keep only the points inside each submodel's core box, so nothing is doubled.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from topolux.distributed.partition import Box
from topolux.raster.geotiff import GeoInfo, GeoTiffReader, GeoTiffWriter
from topolux.raster.preview import colorize_heights, save_png
from topolux.raster.tiles import Subsampler
from topolux.stages._util import read_json, write_json

log = logging.getLogger(__name__)

# product: (path in a submodel workdir, kind)
RASTERS = {
    "dsm": ("dsm/dsm.tif", "height"),
    "dtm": ("dtm/dtm.tif", "height"),
    "orthomosaic": ("ortho/orthomosaic.tif", "rgba"),
}
CLOUDS = ("classify/cloud_classified.las", "dtm/cloud_classified.las", "dense/cloud.las")
WINDOW = 2048


def _split_dir(target) -> Path:
    p = Path(target)
    if p.is_file() or p.suffix == ".toml":
        from topolux.core.config import load_config

        cfg = load_config(p)
        p = cfg.resolve(cfg.project.workdir) / "submodels"
    if not (p / "split.json").exists():
        raise FileNotFoundError(f"no split.json in {p}; run 'topolux split' first")
    return p


def _workdir(sm_dir: Path) -> Path:
    from topolux.core.config import load_config

    cfg = load_config(sm_dir / "topolux.toml")
    return cfg.resolve(cfg.project.workdir)


def _valid(block: np.ndarray, reader: GeoTiffReader, kind: str) -> np.ndarray:
    if kind == "rgba":
        return block[..., 3] > 0
    v = np.isfinite(block[..., 0])
    if reader.geo.nodata is not None:
        v &= block[..., 0] != reader.geo.nodata
    return v


def _merge_raster(sources: list[tuple[GeoTiffReader, Box]], kind: str, path: Path, blend: float,
                  threads: int) -> dict:
    res = min(r.geo.res for r, _ in sources)
    x0 = min(r.geo.x_left for r, _ in sources)
    y1 = max(r.geo.y_top for r, _ in sources)
    x1 = max(r.geo.x_left + r.cols * r.geo.res for r, _ in sources)
    y0 = min(r.geo.y_top - r.rows * r.geo.res for r, _ in sources)
    x0, y1 = math.floor(x0 / res) * res, math.ceil(y1 / res) * res
    cols, rows = int(math.ceil((x1 - x0) / res - 1e-9)), int(math.ceil((y1 - y0) / res - 1e-9))
    crs = next((r.geo.crs for r, _ in sources if r.geo.crs), None)
    rgba = kind == "rgba"
    nodata = None if rgba else -9999.0
    geo = GeoInfo(x0, y1, res, crs, nodata)
    bands, dtype = (4, np.uint8) if rgba else (1, np.float32)
    preview = Subsampler(rows, cols, bands=4 if rgba else None, dtype=np.uint8 if rgba else np.float32,
                         fill=0 if rgba else np.nan)
    covered = 0
    with GeoTiffWriter(path, rows, cols, bands, dtype, geo, threads=threads) as w:
        for r0 in range(0, rows, WINDOW):
            for c0 in range(0, cols, WINDOW):
                nr, nc = min(WINDOW, rows - r0), min(WINDOW, cols - c0)
                xs = x0 + (c0 + np.arange(nc) + 0.5) * res
                ys = y1 - (r0 + np.arange(nr) + 0.5) * res
                acc = np.zeros((nr, nc, bands), np.float64)
                wsum = np.zeros((nr, nc), np.float64)
                for reader, box in sources:
                    g = reader.geo
                    sc = np.floor((xs - g.x_left) / g.res).astype(np.int64)
                    sr = np.floor((g.y_top - ys) / g.res).astype(np.int64)
                    okc, okr = (sc >= 0) & (sc < reader.cols), (sr >= 0) & (sr < reader.rows)
                    if not okc.any() or not okr.any():
                        continue
                    ca, cb = sc[okc].min(), sc[okc].max()
                    ra, rb = sr[okr].min(), sr[okr].max()
                    win = reader.read(int(ra), int(ca), int(rb - ra + 1), int(cb - ca + 1))
                    blk = win[np.clip(sr - ra, 0, rb - ra)][:, np.clip(sc - ca, 0, cb - ca)]
                    valid = _valid(blk, reader, kind) & okr[:, None] & okc[None, :]
                    if not valid.any():
                        continue
                    depth = box.inside(xs[None, :], ys[:, None])
                    wt = np.clip(0.5 + depth / blend, 1e-6, 1.0) * valid
                    acc += blk.astype(np.float64) * wt[..., None]
                    wsum += wt
                have = wsum > 0
                out = acc / np.maximum(wsum, 1e-12)[..., None]
                if rgba:
                    block = np.clip(np.rint(out), 0, 255).astype(np.uint8)
                    block[..., 3] = np.where(have, 255, 0)
                    preview.add(r0, c0, block)
                else:
                    block = np.where(have[..., None], out, nodata).astype(np.float32)
                    preview.add(r0, c0, np.where(have, out[..., 0], np.nan).astype(np.float32))
                covered += int(have.sum())
                w.write(r0, c0, block)
    png = path.with_name(path.stem + "_preview.png")
    save_png(png, preview.array if rgba else colorize_heights(preview.array, res * preview.step))
    return {"path": str(path), "resolution_m": res, "rows": rows, "cols": cols,
            "coverage": covered / max(rows * cols, 1), "submodels": len(sources)}


def _merge_clouds(parts: list[tuple[Path, Box]], path: Path) -> dict:
    xyzs, rgbs, classes = [], [], []
    from topolux.io.pointcloud import read_las, write_las

    for las, box in parts:
        xyz, rgb, cls = read_las(las, with_classification=True)
        keep = box.contains(xyz[:, 0], xyz[:, 1])
        xyzs.append(xyz[keep])
        rgbs.append(rgb[keep])
        classes.append(cls[keep])
    xyz = np.concatenate(xyzs) if xyzs else np.zeros((0, 3))
    off = np.floor(xyz.min(axis=0)) if len(xyz) else np.zeros(3)
    write_las(path, xyz - off, np.concatenate(rgbs) if rgbs else None, offset=off,
              classification=np.concatenate(classes) if classes else None)
    return {"path": str(path), "points": int(len(xyz)), "submodels": len(parts)}


def merge(target, out_dir=None, blend: float | None = None, threads: int = 4) -> dict:
    """Merge the finished submodels of a split; ``target`` is the split folder or the parent project file.

    Returns the merge metrics, also written to ``merged/metrics.json``.
    """
    split_dir = _split_dir(target)
    meta = read_json(split_dir / "split.json")
    out = Path(out_dir) if out_dir else split_dir.parent / "merged"
    out.mkdir(parents=True, exist_ok=True)
    blend = float(blend) if blend else max(float(meta.get("overlap_m", 0.0)) / 2.0, 1e-3)
    done, missing = [], []
    for e in meta["submodels"]:
        d = Path(e["dir"])
        (done if (d / "done.json").exists() else missing).append((d, Box(*e["core"])))
    if missing:
        log.warning("merging without unfinished submodels: %s", ", ".join(d.name for d, _ in missing))
    if not done:
        raise RuntimeError("no finished submodel to merge")
    workdirs = [(_workdir(d), box) for d, box in done]
    metrics: dict = {"submodels": len(done), "missing": [d.name for d, _ in missing], "blend_m": blend}
    for name, (rel, kind) in RASTERS.items():
        sources = [(GeoTiffReader(w / rel), box) for w, box in workdirs if (w / rel).exists()]
        if sources:
            log.info("merging %s from %d submodels", name, len(sources))
            metrics[name] = _merge_raster(sources, kind, out / f"{name}.tif", blend, threads)
    clouds = []
    for w, box in workdirs:
        las = next((w / c for c in CLOUDS if (w / c).exists()), None)
        if las is not None:
            clouds.append((las, box))
    if clouds:
        metrics["cloud"] = _merge_clouds(clouds, out / "cloud.las")
    write_json(out / "metrics.json", metrics)
    return metrics
