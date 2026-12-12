"""Reflectance stage: calibrated, band-aligned reflectance map and indices.

Runs for ``[multispectral] enabled = true``. SfM oriented the reference band;
each capture's other bands are aligned to it, converted to reflectance and
rendered with the true-ortho kernel on the surface model, one float band per
spectral band. Index maps (NDVI, NDRE, ...) are computed from the result.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np

from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage, PipelineError
from topolux.core.registry import STAGES
from topolux.msi import align as al
from topolux.msi import radiometry as rad
from topolux.msi.bands import canonical_band, group_captures, pick_reference
from topolux.msi.indices import INDICES, evaluate_index, index_bands
from topolux.msi.prepare import panel_keys
from topolux.raster import tiles
from topolux.raster.geotiff import GeoInfo, GeoTiffWriter
from topolux.raster.ortho import build_ortho
from topolux.raster.preview import save_png
from topolux.stages._util import write_json
from topolux.stages.importer import scan_images

log = logging.getLogger(__name__)

# red - yellow - green colour ramp for index previews, from -0.2 to 1
_RAMP = np.array([[165, 0, 38], [244, 109, 67], [254, 224, 139], [217, 239, 139], [102, 189, 99], [0, 104, 55]],
                 np.float32)


def colourize(index: np.ndarray, lo: float = -0.2, hi: float = 1.0) -> np.ndarray:
    t = np.clip((index - lo) / (hi - lo), 0, 1) * (len(_RAMP) - 1)
    i = np.minimum(np.nan_to_num(t).astype(int), len(_RAMP) - 2)
    f = (np.nan_to_num(t) - i)[..., None]
    rgb = _RAMP[i] * (1 - f) + _RAMP[i + 1] * f
    out = np.zeros(index.shape + (4,), np.uint8)
    ok = np.isfinite(index)
    out[ok, :3] = rgb[ok].astype(np.uint8)
    out[ok, 3] = 255
    return out


class Calibrator:
    """Band images of a capture to aligned reflectance in reference-band geometry."""

    def __init__(self, captures, ref: str, bands: list[str], ms, panels: dict, threads: int = 1):
        self.captures, self.ref, self.bands, self.ms = captures, ref, bands, ms
        self.k = {b: math.pi for b in bands}
        self.k.update(panels)
        self.offsets: dict[str, tuple[float, float]] = {b: (0.0, 0.0) for b in bands}

    def values(self, cap, band) -> tuple[np.ndarray, float | None]:
        dn, bits = rad.read_raw(cap.files[band])
        cal = rad.calibration_from_metadata(cap.files[band], cap.xmp.get(band, {}), self.ms.vignetting)
        v = rad.to_value(dn, bits, cal)
        return v, (cal.irradiance if self.ms.irradiance else None)

    def estimate_offsets(self, sample: int = 12) -> dict:
        if self.ms.align == "none":
            return {}
        caps = list(self.captures.values())
        pick = [caps[i] for i in np.linspace(0, len(caps) - 1, min(sample, len(caps))).astype(int)]
        found: dict[str, list] = {b: [] for b in self.bands if b != self.ref}
        for cap in pick:
            ref, _ = self.values(cap, self.ref)
            for b in found:
                if b in cap.files:
                    found[b].append(al.phase_correlate(ref, self.values(cap, b)[0]))
        for b, s in found.items():
            self.offsets[b] = al.robust_offsets(s)
        return {b: [round(v, 2) for v in self.offsets[b]] for b in found}

    def stack(self, cap, scale: float = 1.0) -> np.ndarray:
        ref_v, ref_e = self.values(cap, self.ref)
        layers = []
        for b in self.bands:
            if b == self.ref:
                v, e = ref_v, ref_e
            elif b not in cap.files:
                layers.append(np.full(ref_v.shape, np.nan, np.float32))
                continue
            else:
                v, e = self.values(cap, b)
                if v.shape != ref_v.shape:
                    raise PipelineError(f"{cap.files[b].name}: size differs from the reference band image")
                dy, dx = self.offsets[b]
                if self.ms.align == "capture":
                    cy, cx, strength = al.phase_correlate(ref_v, v)
                    if strength >= 8.0 and math.hypot(cy - dy, cx - dx) <= 3.0:
                        dy, dx = cy, cx
                if self.ms.align != "none":
                    v = al.shift_image(v, dy, dx)
            layers.append(rad.reflectance(v, self.k[b], e))
        out = np.stack(layers, axis=-1)
        return al.block_mean(out, max(1, int(round(1.0 / scale))))


def panel_factors(captures_all, keys, bands, ms, calib: Calibrator) -> dict[str, float]:
    refl = {canonical_band(k): v for k, v in ms.panel_reflectance.items()}
    out: dict[str, list[float]] = {}
    for key in keys:
        cap = captures_all[key]
        for b in bands:
            if b not in cap.files:
                continue
            if b not in refl:
                raise PipelineError(f"panel images are given but multispectral.panel_reflectance has no {b!r}")
            v, e = calib.values(cap, b)
            out.setdefault(b, []).append(rad.panel_factor(v, refl[b], e))
    return {b: float(np.median(v)) for b, v in out.items()}


@STAGES.register("reflectance")
class ReflectanceStage(BaseStage):
    name = "reflectance"
    version = "1"
    requires = ("oriented", "dsm_grid")
    provides = ("reflectance",)
    config_sections = ("multispectral", "ortho")

    def enabled(self, cfg) -> bool:
        return cfg.multispectral.enabled and cfg.dsm.enabled

    def run(self, ctx):
        cfg = ctx.config
        ms = cfg.multispectral
        root = cfg.image_dir
        paths = scan_images(root, cfg.project.image_extensions, cfg.project.recursive)
        captures_all = group_captures(paths, root)
        pkeys = panel_keys(captures_all, [cfg.resolve(p) for p in ms.panel_images])
        captures = {k: c for k, c in captures_all.items() if k not in pkeys}
        ref = pick_reference(captures, ms.reference_band)
        bands = [canonical_band(b) for b in ms.bands] or sorted({b for c in captures.values() for b in c.files},
                                                               key=_band_order)
        if ref not in bands:
            bands = [ref, *bands]
        recon = Reconstruction.load(ctx.artifact("oriented"))
        by_ref = {Path(c.files[ref]).relative_to(root).as_posix(): c for c in captures.values() if ref in c.files}
        calib = Calibrator(captures, ref, bands, ms, {})
        if pkeys:
            calib.k.update(panel_factors(captures_all, pkeys, bands, ms, calib))
        mode = "panel" if pkeys else ("irradiance" if ms.irradiance else "relative")
        ctx.progress(0.02, "band offsets")
        offsets = calib.estimate_offsets()

        ids = {rec.name: i for i, rec in recon.images.items()}

        def loader(path, scale):
            name = _rel(path, root)
            cap = by_ref.get(name)
            if cap is None or name not in ids:
                raise OSError(f"no band images for {name}")
            arr = calib.stack(cap, scale)
            cam = recon.cameras[recon.images[ids[name]].camera_id]
            return arr, arr.shape[1] / cam.width, arr.shape[0] / cam.height

        grid, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        res_m = ms.resolution or cfg.ortho.resolution
        same = not res_m or abs(res_m - spec.res) < 1e-12
        ospec = spec if same else spec.with_resolution(res_m)
        off = recon.frame.offset
        out = ctx.stage_dir(self.name)
        geo = GeoInfo(ospec.x_left + off[0], ospec.y_top + off[1], ospec.res, recon.frame.crs, nodata=float("nan"))
        names = list(ms.indices) + list(ms.custom_indices)
        formulas = {n: (ms.custom_indices.get(n) or INDICES.get(n.lower())) for n in names}
        for n, f in formulas.items():
            if f is None:
                raise PipelineError(f"unknown index {n!r}; known: {', '.join(INDICES)}; add it to custom_indices")
        usable = {n: f for n, f in formulas.items() if index_bands(f) <= set(bands)}
        for n in set(formulas) - set(usable):
            log.warning("index %s skipped: it needs bands %s", n, sorted(index_bands(formulas[n]) - set(bands)))
        writers, previews = {}, {}
        tif = out / "reflectance.tif"
        writers["_refl"] = GeoTiffWriter(tif, ospec.nrows, ospec.ncols, len(bands), np.float32, geo,
                                         threads=ctx.threads)
        for n in usable:
            writers[n] = GeoTiffWriter(out / f"{n.lower()}.tif", ospec.nrows, ospec.ncols, 1, np.float32, geo,
                                       threads=ctx.threads)
            previews[n] = tiles.Subsampler(ospec.nrows, ospec.ncols)
        stats = {n: [np.inf, -np.inf, 0.0, 0] for n in usable}
        covered = 0
        try:

            def sink(w, refl):
                nonlocal covered
                writers["_refl"].write(w.r0, w.c0, refl)
                covered += int(np.isfinite(refl[:, :, 0]).sum())
                layer = {b: refl[:, :, i] for i, b in enumerate(bands)}
                for n, f in usable.items():
                    idx = evaluate_index(f, layer)
                    writers[n].write(w.r0, w.c0, idx[:, :, None])
                    previews[n].add(w.r0, w.c0, idx)
                    v = idx[np.isfinite(idx)]
                    if len(v):
                        s = stats[n]
                        s[0], s[1] = min(s[0], float(v.min())), max(s[1], float(v.max()))
                        s[2] += float(v.sum())
                        s[3] += len(v)

            res = build_ortho(recon, grid, spec, res_m, root, ms.image_scale, cfg.ortho.edge_margin,
                              prefetch=min(ctx.threads, 4), loader=loader, visibility=cfg.ortho.true_ortho,
                              blend=cfg.ortho.blend, occlusion_tol=cfg.ortho.occlusion_tol,
                              tile=cfg.compute.tile_size, sink=sink, bands=len(bands), floating=True,
                              cache_images=8)
        except BaseException:
            for wr in writers.values():
                wr.abort()
            raise
        for wr in writers.values():
            wr.close()
        for n, p in previews.items():
            save_png(out / f"{n.lower()}_preview.png", colourize(p.array))
        s_ = res.spec
        metrics = {
            "bands": bands, "reference_band": ref, "calibration": mode, "panel_factors": calib.k if pkeys else {},
            "band_offsets_px": offsets, "captures": len(captures), "images_used": len(res.used),
            "resolution_m": s_.res, "coverage": covered / max(s_.nrows * s_.ncols, 1),
            "indices": {n: {"min": v[0], "max": v[1], "mean": v[2] / v[3]} for n, v in stats.items() if v[3]},
        }
        write_json(out / "metrics.json", metrics)
        ctx.metrics[self.name] = metrics
        return {"reflectance": tif}


_ORDER = ["Blue", "Green", "Red", "RedEdge", "NIR", "Panchro", "LWIR"]


def _band_order(b: str):
    return (_ORDER.index(b) if b in _ORDER else len(_ORDER), b)


def _rel(path, root: Path) -> str:
    p = Path(path)
    if p.is_absolute():
        try:
            return p.relative_to(root).as_posix()
        except ValueError:
            return p.as_posix()
    return p.as_posix()
