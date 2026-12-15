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
from topolux.io import formats
from topolux.io.exif import ImageMeta, initial_focal_px, prior_sigma, read_many
from topolux.io.positions import read_positions
from topolux.stages._util import file_signature, match_name, name_index, write_json

log = logging.getLogger(__name__)


def scan_images(root: Path, extensions, recursive: bool = False) -> list[Path]:
    exts = {e.lower() for e in extensions}
    it = root.rglob("*") if recursive else root.iterdir()
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in exts)


def extra_folders(cfg) -> list[Path]:
    """Sub folders scanned even without ``project.recursive``: image groups and video key frames."""
    from topolux.closerange.video import frames_folder, project_videos

    root = cfg.image_dir
    out = [root / g.folder for g in cfg.project.groups]
    out += [frames_folder(cfg, v) for v in project_videos(cfg)]
    out += rig_folders(cfg)
    return out


def rig_folders(cfg) -> list[Path]:
    """Camera folders of a rig: those of the sensor list, else every sub folder when a rig is asked for."""
    rig = cfg.rig
    root = cfg.image_dir
    if rig.mode == "off" or not root.is_dir():
        return []
    if rig.sensors:
        return [root / (s.folder or s.name) for s in rig.sensors]
    if rig.mode == "on" or rig.preset:
        return sub_folders(root)
    return []


def sub_folders(root: Path) -> list[Path]:
    return sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith((".", "_", "video_")))


def project_images(cfg, keep_excluded: bool = False) -> list[Path]:
    """Images of the project: the image folder, limited to ``project.image_list`` when it is set,
    without the photos in ``project.exclude`` (unless ``keep_excluded``)."""
    root = cfg.image_dir
    exts = cfg.project.image_extensions
    paths = scan_images(root, exts, cfg.project.recursive) if root.is_dir() else []
    if not cfg.project.recursive:
        found = set(paths)
        extra = extra_folders(cfg)
        if not paths and root.is_dir():
            extra += sub_folders(root)  # no photos of its own: one sub folder per camera or flight
        for d in extra:
            if d.is_dir():
                found.update(scan_images(d, exts, True))
        paths = sorted(found)
    if cfg.project.image_list is not None:
        lst = cfg.resolve(cfg.project.image_list)
        wanted = {ln.strip().replace("\\", "/") for ln in lst.read_text().splitlines() if ln.strip()}
        paths = [p for p in paths if p.relative_to(root).as_posix() in wanted]
    if cfg.project.exclude and not keep_excluded:
        drop = {n.strip().replace("\\", "/") for n in cfg.project.exclude}
        paths = [p for p in paths if p.relative_to(root).as_posix() not in drop]
    return formats.drop_duplicates(paths)


CONVERTED_MARK = ".converted"


def converted_root(cfg) -> Path:
    return cfg.workdir / "import" / "sfm_images"


def mirror_images(paths: list[Path], root: Path, out: Path, threads: int = 4, progress=None) -> list[Path]:
    """Images readable by COLMAP under ``out``: HEIC/HEIF and RAW files as JPEG copies, the others as
    hard links (copies where links fail), with the same relative names apart from the suffix."""
    import os
    import shutil
    from concurrent.futures import ThreadPoolExecutor

    out.mkdir(parents=True, exist_ok=True)

    def one(p: Path) -> Path:
        rel = p.relative_to(root).as_posix()
        if formats.needs_conversion(p):
            return formats.convert_to_jpeg(p, out / formats.converted_name(rel))
        dst = out / rel
        if dst.exists():
            st, sd = p.stat(), dst.stat()
            if st.st_size == sd.st_size and sd.st_mtime >= st.st_mtime:
                return dst
            dst.unlink()
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(p, dst)
        except OSError:
            shutil.copy2(p, dst)
        return dst

    res = []
    with ThreadPoolExecutor(max_workers=max(1, threads)) as ex:
        for k, d in enumerate(ex.map(one, paths)):
            res.append(d)
            if progress and k % 20 == 0:
                progress(k / max(1, len(paths)), f"converting images {k} of {len(paths)}")
    (out / CONVERTED_MARK).write_text("HEIC/HEIF and RAW images converted to JPEG\n")
    return res


def build_imageset(metas: list[ImageMeta], root: Path, rig_plan=None) -> ImageSet:
    """One camera per (make, model, size, focal) group, and per rig camera; images in name order.

    With an active ``rig_plan`` each photo carries its rig camera and frame in
    ``meta["rig_sensor"]`` and ``meta["rig_frame"]``.
    """
    iset = ImageSet(root=str(root))
    groups: dict[tuple, int] = {}
    sensor_of = rig_plan.sensor_of if rig_plan is not None and rig_plan.active else {}
    frame_of = rig_plan.frame_of if rig_plan is not None and rig_plan.active else {}
    for i, m in enumerate(metas, start=1):
        f, src = initial_focal_px(m)
        rel = Path(m.path).relative_to(root).as_posix()
        sensor = sensor_of.get(rel, "")
        key = (m.make, m.model, m.width, m.height, round(f, 1), sensor)
        cid = groups.get(key)
        if cid is None:
            cid = len(groups) + 1
            groups[key] = cid
            cx, cy = m.principal_point or (m.width / 2.0, m.height / 2.0)
            label = " ".join(x for x in (m.make, m.model) if x) or f"camera {cid}"
            if sensor:
                label = f"{label} ({sensor})"
            iset.cameras[cid] = Camera(cid, "PINHOLE", m.width, m.height, [f, f, cx, cy], label)
        prior = None
        if m.has_gps and m.alt is not None:
            prior = PositionPrior(m.lat, m.lon, m.alt, prior_sigma(m), "exif")
        meta = {"make": m.make, "model": m.model, "focal_source": src, "alt_ref": m.alt_ref}
        if m.rtk_flag is not None:
            meta["rtk_flag"] = m.rtk_flag
        if m.speed is not None:
            meta["speed_enu"] = list(m.speed)
        if m.relative_alt is not None:
            meta["relative_alt"] = m.relative_alt
        if rel in frame_of:
            meta["rig_sensor"] = sensor
            meta["rig_frame"] = int(frame_of[rel])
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
    version = "2"
    provides = ("images",)
    optional_requires = ("gnss_positions", "frames")
    config_sections = ("project", "positions", "multispectral", "thermal", "rig")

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
        mark = converted_root(cfg) / CONVERTED_MARK
        mark.unlink(missing_ok=True)
        convert = ms is None and not cfg.thermal.enabled and any(formats.needs_conversion(p) for p in paths)
        if convert:
            n_conv = sum(formats.needs_conversion(p) for p in paths)
            try:
                paths = mirror_images(paths, root, converted_root(cfg), ctx.threads,
                                      lambda f, m: ctx.progress(0.4 * f, m))
            except OSError as exc:
                raise PipelineError(f"cannot convert an image: {exc}") from exc
            root = converted_root(cfg)
            log.info("converted %d HEIC/HEIF or RAW images to JPEG", n_conv)
        metas = read_many(paths, ctx.threads)
        bad = [m.path for m in metas if not m.width]
        if bad:
            raise PipelineError(f"cannot read {len(bad)} images, e.g. {bad[0]}")
        rig_plan = None
        if ms is None and not cfg.thermal.enabled:
            from topolux.core import rig as corerig

            names = [Path(m.path).relative_to(root).as_posix() for m in metas]
            try:
                rig_plan = corerig.plan(names, {n: m.timestamp for n, m in zip(names, metas)}, cfg.rig)
            except ValueError as exc:
                raise PipelineError(str(exc)) from exc
            if rig_plan.active:
                log.info("camera rig: %s", rig_plan.reason)
        iset = build_imageset(metas, root, rig_plan)
        pos = cfg.positions
        metrics = {"images": len(iset.images), "cameras": len(iset.cameras), "position_source": pos.source}
        if rig_plan is not None and (rig_plan.active or rig_plan.oblique or cfg.rig.mode == "on"):
            metrics["rig"] = rig_plan.summary()
        if convert:
            metrics["converted"] = n_conv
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
        no_gps = [g.folder.strip("/\\").replace("\\", "/") + "/" for g in cfg.project.groups
                  if g.positions == "none"]
        if no_gps:
            for r in iset.images.values():
                if any(r.name.startswith(f) for f in no_gps):
                    r.prior = None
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
