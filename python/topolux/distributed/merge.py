"""Merge submodel products into one set of rasters and one point cloud.

Rasters are resampled (nearest cell) onto one grid that covers every
submodel, aligned to multiples of the finest resolution. Where submodels
overlap, each one is weighted by how deep the cell lies inside its core box,
so seams fade over ``blend`` metres instead of showing a step. Point clouds
keep only the points inside each submodel's core box, so nothing is doubled.

A merge whose inputs (the submodels' files, their core boxes and the settings) did not
change since the last one is skipped, and the merged LAS file is removed once its COPC or
LAZ file is written, so the merged cloud is kept once.
"""

from __future__ import annotations

import logging
import math
import shutil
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


def _merge_clouds(parts: list[tuple[Path, Box]], path: Path, crs: str | None = None, formats=(),
                  memory: int | None = None, max_points_per_node: int = 100_000) -> dict:
    """One LAS from the core boxes of the submodel clouds, written one submodel at a time.

    With ``formats``, also a COPC file (when the merged cloud fits in ``memory``) and a LAZ file. A
    merged cloud too large for one COPC file is written as LAZ; the COPC files of the submodels
    (``clouds`` step) stay usable side by side.
    """
    from topolux.core.memory import COPC_BYTES_PER_POINT, budget
    from topolux.io.pointcloud import LasAppender, las_info, read_las

    infos = [las_info(las) for las, _ in parts]
    lows = [i["min"] for i in infos if i["points"]]
    offset = np.floor(np.min(lows, axis=0)) if lows else np.zeros(3)
    with LasAppender(path, offset) as out:
        for las, box in parts:
            xyz, rgb, cls = read_las(las, with_classification=True)
            keep = box.contains(xyz[:, 0], xyz[:, 1])
            out.add(xyz[keep], rgb[keep], cls[keep])
            del xyz, rgb, cls
    n = out.n
    info: dict = {"path": str(path), "points": int(n), "submodels": len(parts)}
    memory = budget() if memory is None else memory
    want_copc = "copc" in formats
    if want_copc and n * COPC_BYTES_PER_POINT <= memory:
        from topolux.io.laz import write_copc

        xyz, rgb, cls = read_las(path, with_classification=True)
        copc = path.with_suffix(".copc.laz")
        write_copc(copc, xyz - offset, rgb, offset, classification=cls, crs=crs,
                   max_points_per_leaf=max_points_per_node)
        info["copc"] = str(copc)
    elif want_copc:
        log.warning("the merged cloud (%d points) needs about %.1f GB for one COPC file, more than the %.1f GB "
                    "allowed; writing LAZ, the submodels keep their own COPC files", n,
                    n * COPC_BYTES_PER_POINT / 2**30, memory / 2**30)
        info["copc_skipped"] = "memory"
    if "laz" in formats or (want_copc and "copc" not in info):
        from topolux.io.laz import las_to_laz

        laz = path.with_suffix(".laz")
        las_to_laz(path, laz, crs)
        info["laz"] = str(laz)
    if "copc" in info or "laz" in info:  # the same points again: the LAS file was only the way there
        path.unlink(missing_ok=True)
        info["las_kept"] = False
    return info


def _parent_config(meta: dict):
    """The parent project's settings, or None when the split folder has no readable parent."""
    parent = meta.get("parent")
    if not parent or not Path(parent).exists():
        return None
    try:
        from topolux.core.config import load_config

        return load_config(parent)
    except Exception:  # noqa: BLE001 - the merge still runs with the defaults
        return None


def merge(target, out_dir=None, blend: float | None = None, threads: int = 4, config=None) -> dict:
    """Merge the finished submodels of a split; ``target`` is the split folder or the parent project file.

    ``config`` is the parent project's :class:`~topolux.core.config.Config`; by default it is read from
    the project file named in ``split.json``.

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
    rasters = {name: [(w / rel, box) for w, box in workdirs if (w / rel).exists()]
               for name, (rel, _kind) in RASTERS.items()}
    clouds = []
    for w, box in workdirs:
        las = next((w / c for c in CLOUDS if (w / c).exists()), None)
        if las is not None:
            clouds.append((las, box))
    cfg = config if config is not None else _parent_config(meta)
    formats = list(cfg.cloud.formats) if cfg is not None else ["copc"]
    points_per_node = cfg.cloud.max_points_per_node if cfg is not None else 100_000
    inputs = _inputs(rasters, clouds, blend, formats, points_per_node)
    last = out / "metrics.json"
    if last.exists():
        try:
            before = read_json(last)
        except (OSError, ValueError):
            before = {}
        if before.get("inputs") == inputs and all(Path(p).exists() for p in _outputs(before)):
            log.info("merged products up to date, skipped")
            _mesh_and_tiles(before, workdirs, out, meta.get("crs"), cfg)
            write_json(last, before)
            return before
    metrics: dict = {"submodels": len(done), "missing": [d.name for d, _ in missing], "blend_m": blend}
    for name, (_rel, kind) in RASTERS.items():
        if rasters[name]:
            log.info("merging %s from %d submodels", name, len(rasters[name]))
            sources = [(GeoTiffReader(p), box) for p, box in rasters[name]]
            metrics[name] = _merge_raster(sources, kind, out / f"{name}.tif", blend, threads)
        else:
            (out / f"{name}.tif").unlink(missing_ok=True)
    if clouds:
        log.info("merging the point cloud from %d submodels", len(clouds))
        mem = None
        if cfg is not None:
            from topolux.core.memory import config_budget

            mem = config_budget(cfg)
        for old in ("cloud.las", "cloud.copc.laz", "cloud.laz"):  # an earlier merge with other formats
            (out / old).unlink(missing_ok=True)
        metrics["cloud"] = _merge_clouds(clouds, out / "cloud.las", meta.get("crs"), formats, mem, points_per_node)
    metrics["inputs"] = inputs
    _mesh_and_tiles(metrics, workdirs, out, meta.get("crs"), cfg)
    write_json(last, metrics)
    return metrics


def _sig(p) -> list:
    st = Path(p).stat()
    return [str(p), st.st_size, st.st_mtime_ns]


def _mesh_and_tiles(metrics: dict, workdirs: list, out: Path, crs: str | None, cfg) -> None:
    """Join the parts' meshes into the project's mesh and write the project's 3D Tiles from the joined
    mesh and the merged cloud; each is skipped when its inputs did not change. Updates ``metrics``."""
    from topolux.distributed.meshjoin import MESH_DIR, join_meshes, part_meshes

    parts = part_meshes(workdirs)
    mesh_dir = out / MESH_DIR
    if parts:
        inputs = [_sig(obj) + [box.to_list()] for obj, _ply, box in parts]
        before = metrics.get("mesh") or {}
        if before.get("inputs") == inputs and Path(before.get("path", "")).exists():
            log.info("joined mesh up to date, skipped")
        else:
            log.info("joining the meshes of %d submodels", len(parts))
            metrics["mesh"] = {**join_meshes(parts, mesh_dir, crs), "inputs": inputs}
    else:
        metrics.pop("mesh", None)
        if mesh_dir.exists():
            shutil.rmtree(mesh_dir)
    tiles_dir = out / "tiles3d"
    t = cfg.tiles3d if cfg is not None else None
    mesh_obj = metrics["mesh"]["path"] if metrics.get("mesh") else None
    cloud = metrics.get("cloud") or {}
    cloud_path = next((cloud[k] for k in ("copc", "laz") if cloud.get(k)), None)
    if cloud_path is None and cloud.get("las_kept", True) and cloud.get("path"):
        cloud_path = cloud["path"]
    if t is None or not t.enabled or not (t.glb or t.mesh or t.cloud) or not (mesh_obj or cloud_path):
        metrics.pop("tiles3d", None)
        return
    settings = {k: getattr(t, k) for k in ("glb", "mesh", "cloud", "faces_per_tile", "page_size", "jpeg_quality")}
    inputs = {"mesh": _sig(mesh_obj) if mesh_obj else None, "cloud": _sig(cloud_path) if cloud_path else None,
              "crs": crs, "settings": settings}
    index = tiles_dir / "tiles3d.json"
    before = metrics.get("tiles3d") or {}
    if before.get("inputs") == inputs and index.exists():
        log.info("3D Tiles of the project up to date, skipped")
        return
    from topolux.export import web

    if tiles_dir.exists():
        shutil.rmtree(tiles_dir)
    log.info("writing the 3D Tiles of the project")
    threads = cfg.compute.threads or 0
    summary = web.export(tiles_dir, crs, mesh_path=mesh_obj, cloud_path=cloud_path, glb=t.glb, mesh=t.mesh,
                         cloud=t.cloud, faces_per_tile=t.faces_per_tile, page_size=t.page_size,
                         jpeg_quality=t.jpeg_quality, threads=threads)
    write_json(index, summary)
    metrics["tiles3d"] = {"path": str(index), "summary": summary, "inputs": inputs}


def _inputs(rasters: dict, clouds: list, blend: float, formats: list, points_per_node: int) -> dict:
    """What a merge depends on: each source file with its size and time, the core boxes and the settings."""
    def sig(p: Path, box: Box) -> list:
        st = p.stat()
        return [str(p), st.st_size, st.st_mtime_ns, box.to_list()]

    return {"rasters": {name: [sig(p, b) for p, b in src] for name, src in rasters.items()},
            "clouds": [sig(p, b) for p, b in clouds], "blend_m": blend, "formats": formats,
            "max_points_per_node": points_per_node}


def _outputs(metrics: dict) -> list[str]:
    """The files a merge wrote, from its metrics."""
    files = [metrics[name]["path"] for name in RASTERS if name in metrics]
    cloud = metrics.get("cloud")
    if cloud:
        files += [cloud[k] for k in ("copc", "laz") if k in cloud]
        if cloud.get("las_kept", True):
            files.append(cloud["path"])
    return files
