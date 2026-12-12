"""Import stage: scan images, read metadata, group cameras, attach positions."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux.core.model import Camera, ImageRecord, ImageSet, PositionPrior
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import STAGES
from topolux.georef import crs as crsmod
from topolux.gnss.trajectory import Trajectory
from topolux.io.exif import ImageMeta, initial_focal_px, prior_sigma, read_many
from topolux.io.positions import read_positions
from topolux.stages._util import file_signature, match_name, name_index, write_json

log = logging.getLogger(__name__)


def scan_images(root: Path, extensions, recursive: bool = False) -> list[Path]:
    exts = {e.lower() for e in extensions}
    it = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in exts)


def project_images(cfg) -> list[Path]:
    """Images of the project: the image folder, limited to ``project.image_list`` when it is set."""
    root = cfg.image_dir
    paths = scan_images(root, cfg.project.image_extensions, cfg.project.recursive) if root.is_dir() else []
    if cfg.project.image_list is not None:
        lst = cfg.resolve(cfg.project.image_list)
        wanted = {ln.strip().replace("\\", "/") for ln in lst.read_text().splitlines() if ln.strip()}
        paths = [p for p in paths if p.relative_to(root).as_posix() in wanted]
    return paths


def build_imageset(metas: list[ImageMeta], root: Path) -> ImageSet:
    """One camera per (make, model, size, focal) group; images in name order."""
    iset = ImageSet(root=str(root))
    groups: dict[tuple, int] = {}
    for i, m in enumerate(metas, start=1):
        f, src = initial_focal_px(m)
        key = (m.make, m.model, m.width, m.height, round(f, 1))
        cid = groups.get(key)
        if cid is None:
            cid = len(groups) + 1
            groups[key] = cid
            cx, cy = m.principal_point or (m.width / 2.0, m.height / 2.0)
            label = " ".join(x for x in (m.make, m.model) if x) or f"camera {cid}"
            iset.cameras[cid] = Camera(cid, "PINHOLE", m.width, m.height, [f, f, cx, cy], label)
        rel = Path(m.path).relative_to(root).as_posix()
        prior = None
        if m.has_gps and m.alt is not None:
            prior = PositionPrior(m.lat, m.lon, m.alt, prior_sigma(m), "exif")
        meta = {"make": m.make, "model": m.model, "focal_source": src, "alt_ref": m.alt_ref}
        if m.rtk_flag is not None:
            meta["rtk_flag"] = m.rtk_flag
        iset.images[i] = ImageRecord(i, rel, rel, cid, m.width, m.height, m.timestamp, prior, m.gimbal, meta)
    return iset


def attach_positions(iset: ImageSet, data, crs: str, time_offset_s: float = 0.0,
                     max_time_gap_s: float = 1.0) -> dict:
    """Replace priors with positions from a table (by name) or a trajectory (by time)."""
    stats = {"matched": 0, "missing": []}
    recs = sorted(iset.images.values(), key=lambda r: r.name)
    if isinstance(data, Trajectory):
        times = np.array([np.nan if r.timestamp is None else r.timestamp + time_offset_s for r in recs])
        coords, sig, ok = data.interpolate(times, max_time_gap_s)
        ok &= np.isfinite(times)
        src_crs = data.crs
        pairs = [(r, coords[k], None if sig is None else sig[k]) for k, r in enumerate(recs) if ok[k]]
        stats["missing"] = [r.name for k, r in enumerate(recs) if not ok[k]]
        source = "trajectory"
    else:
        idx = name_index(data.names)
        lut = data.lookup()
        pairs, src_crs = [], data.crs or crs
        for r in recs:
            n = match_name(r.name, idx)
            if n is None:
                stats["missing"].append(r.name)
                continue
            c, s = lut[n]
            pairs.append((r, c, s))
        source = "file"
    if pairs:
        xyz = np.array([p[1] for p in pairs], float)
        llh = xyz if src_crs == "EPSG:4979" else crsmod.transform(xyz, src_crs, "EPSG:4979")
        for (r, _, s), (lat, lon, h) in zip(pairs, llh):
            sigma = tuple(float(v) for v in s) if s is not None and np.all(np.isfinite(s)) else (
                r.prior.sigma if r.prior is not None else (0.05, 0.05, 0.1))
            r.prior = PositionPrior(float(lat), float(lon), float(h), sigma, source)
    for r in recs:  # images without a file position keep no prior, so one source is used
        if r.name in stats["missing"]:
            r.prior = None
    stats["matched"] = len(pairs)
    return stats


@STAGES.register("import")
class ImportStage(BaseStage):
    name = "import"
    version = "1"
    provides = ("images",)
    optional_requires = ("gnss_positions",)
    config_sections = ("project", "positions", "multispectral", "thermal")

    def input_signature(self, cfg):
        return file_signature(*project_images(cfg), cfg.resolve(cfg.positions.file),
                              cfg.resolve(cfg.project.image_list))

    def run(self, ctx):
        cfg = ctx.config
        root = cfg.image_dir
        if not root.is_dir():
            raise PipelineError(f"image folder {root} does not exist")
        paths = project_images(cfg)
        ms = None
        if cfg.multispectral.enabled:
            from topolux.msi import prepare

            try:
                caps, ref, paths = prepare.select(paths, root, cfg.multispectral.reference_band,
                                                  [cfg.resolve(p) for p in cfg.multispectral.panel_images])
            except ValueError as exc:
                raise PipelineError(str(exc)) from exc
            ms = {"captures": len(caps), "reference_band": ref,
                  "bands": sorted({b for c in caps.values() for b in c.files})}
            log.info("multispectral: %d captures, SfM on the %s band", len(caps), ref)
        if len(paths) < 2:
            raise PipelineError(f"found {len(paths)} images in {root}; at least 2 are needed")
        metas = read_many(paths, ctx.threads)
        bad = [m.path for m in metas if not m.width]
        if bad:
            raise PipelineError(f"cannot read {len(bad)} images, e.g. {bad[0]}")
        iset = build_imageset(metas, root)
        pos = cfg.positions
        metrics = {"images": len(iset.images), "cameras": len(iset.cameras), "position_source": pos.source}
        if pos.source == "none":
            for r in iset.images.values():
                r.prior = None
        elif pos.source == "file":
            if pos.file is None:
                raise PipelineError("positions.source is \"file\" but positions.file is not set")
            data = read_positions(cfg.resolve(pos.file), pos.format, pos.crs)
            st = attach_positions(iset, data, pos.crs, pos.time_offset_s, pos.max_time_gap_s)
            metrics["positions_matched"] = st["matched"]
            metrics["positions_missing"] = st["missing"][:50]
            if st["matched"] == 0:
                raise PipelineError("no image matched a position in the positions file")
        elif pos.source == "gnss":
            data = read_positions(ctx.artifact("gnss_positions"), "csv")
            st = attach_positions(iset, data, "EPSG:4979", pos.time_offset_s, pos.max_time_gap_s)
            metrics["positions_matched"] = st["matched"]
            metrics["positions_missing"] = st["missing"][:50]
            if st["matched"] == 0:
                raise PipelineError("no image matched a GNSS position; check image times or the event files")
        for r in iset.images.values():
            if r.prior is not None and (pos.sigma_h is not None or pos.sigma_v is not None):
                sh = pos.sigma_h if pos.sigma_h is not None else r.prior.sigma[0]
                sv = pos.sigma_v if pos.sigma_v is not None else r.prior.sigma[2]
                r.prior.sigma = (sh, sh, sv)
        with_prior = [r for r in iset.images.values() if r.prior is not None]
        metrics["with_position"] = len(with_prior)
        if pos.source == "exif" and any(r.meta.get("alt_ref") == "msl" for r in with_prior):
            metrics["warning_heights"] = "EXIF heights are above sea level, not ellipsoidal"
        out = ctx.stage_dir(self.name)
        if ms is not None:
            metrics["multispectral"] = ms
            ctx.progress(0.5, "8-bit copies of the reference band")
            iset.root = str(prepare.write_8bit(paths, root, out / "sfm_images"))
        elif cfg.thermal.enabled:
            from topolux.thermal import images as thi

            ctx.progress(0.5, "8-bit temperature images")
            opt = thi.ThermalOptions.from_config(cfg.thermal)
            try:
                lo, hi = thi.stretch_limits(paths, opt)
                iset.root = str(thi.write_8bit(paths, root, out / "sfm_images", opt, (lo, hi)))
            except (ValueError, OSError) as exc:
                raise PipelineError(f"thermal images: {exc}") from exc
            metrics["thermal_stretch_c"] = [round(lo, 2), round(hi, 2)]
        path = out / "images.json"
        iset.save(path)
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        log.info("imported %d images, %d cameras, %d with positions", len(iset.images), len(iset.cameras),
                 len(with_prior))
        return {"images": path}
