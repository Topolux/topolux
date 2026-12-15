"""Orthomosaic stage."""

from __future__ import annotations

import hashlib
import json
import logging

import numpy as np

from topolux.core.events import Cancelled
from topolux.core.model import Reconstruction
from topolux.core.pipeline import BaseStage
from topolux.core.registry import STAGES
from topolux.raster import seams, tiles
from topolux.raster.geotiff import GeoInfo, GeoTiffReader, GeoTiffWriter
from topolux.raster.ortho import build_ortho
from topolux.raster.preview import save_png
from topolux.stages._util import file_signature, image_root

log = logging.getLogger(__name__)
STATE_FILE = "ortho_state.json"


@STAGES.register("ortho")
class OrthoStage(BaseStage):
    name = "ortho"
    version = "4"
    requires = ("oriented", "dsm_grid")
    provides = ("ortho", "ortho_sources")
    config_sections = ("ortho",)

    def enabled(self, cfg) -> bool:
        return cfg.ortho.enabled and cfg.dsm.enabled

    def input_signature(self, cfg):
        return seams.signature(cfg)

    def _key(self, ctx) -> str:
        """Everything but the edits that the orthomosaic depends on; tiles of a run with the same key can be kept."""
        cfg = ctx.config
        o = {k: v for k, v in cfg.section("ortho").items() if k != "edits"}
        dsm = ctx.artifact("dsm_grid")
        payload = [self.version, o, cfg.compute.tile_size, str(image_root(cfg)),
                   file_signature(ctx.artifact("oriented"), dsm, dsm.with_suffix(".json"))]
        return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()[:16]

    @staticmethod
    def _previous(out, key, tif, src, rows, cols, geo, names):
        """Readers of the last orthomosaic and source map, and the last edits, when they can be reused."""
        try:
            state = json.loads((out / STATE_FILE).read_text())
            if state.get("key") != key or not tif.is_file() or not src.is_file():
                return None
            if json.loads((out / seams.NAMES_FILE).read_text()).get("photos") != names:
                return None
            old, olds = GeoTiffReader(tif), GeoTiffReader(src)
            for r, bands in ((old, 4), (olds, 1)):
                g = r.geo
                if (r.rows, r.cols, r.bands) != (rows, cols, bands) or abs(g.res - geo.res) > 1e-9 or \
                        abs(g.x_left - geo.x_left) > 1e-6 or abs(g.y_top - geo.y_top) > 1e-6:
                    return None
            return old, olds, list(state.get("edits", [])), dict(state.get("bounds", {}))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def run(self, ctx):
        cfg = ctx.config
        recon = Reconstruction.load(ctx.artifact("oriented"))
        grid, spec = tiles.open_grid(ctx.artifact("dsm_grid"))
        o = cfg.ortho
        off = recon.frame.offset
        out = ctx.stage_dir(self.name)
        tif = out / "orthomosaic.tif"
        src = out / seams.SOURCES_FILE
        same = not o.resolution or abs(o.resolution - spec.res) < 1e-12
        ospec = spec if same else spec.with_resolution(o.resolution)
        geo = GeoInfo(ospec.x_left + off[0], ospec.y_top + off[1], ospec.res, recon.frame.crs)

        values, names = seams.label_names(recon)
        ids_by_name = {recon.images[i].name: i for i in values}
        dt = seams.label_dtype(len(names))
        lut = np.zeros(max(values, default=0) + 2, dt)  # image id + 1 -> value in the source map
        for i, v in values.items():
            lut[i + 1] = v
        edits = seams.load_edits(cfg)
        unknown = sorted({e.photo for e in edits if e.photo not in ids_by_name})
        if unknown:
            log.warning("source edits name photos that are not in the model: %s", ", ".join(unknown))

        key = self._key(ctx)
        keys = [e.key() for e in edits]
        bounds = {e.key(): list(e.bounds()) for e in edits}
        prev = self._previous(out, key, tif, src, ospec.nrows, ospec.ncols, geo, names)
        regions = None
        old = olds = None
        if prev is not None:
            old, olds, old_keys, old_bounds = prev
            changed = set(keys) ^ set(old_keys)
            common = set(keys) & set(old_keys)
            if [k for k in keys if k in common] != [k for k in old_keys if k in common]:
                changed |= common  # the order decides where edits overlap
            # with the edits unchanged the run was asked for (forced): build everything again
            regions = [] if changed else None
            changed = changed if regions is not None else set()
            for k in changed:
                b = bounds.get(k) or old_bounds.get(k)
                if b is None:  # an edit we cannot place: rebuild everything
                    regions = None
                    break
                box = seams.SourceEdit("box", [(b[0], b[1]), (b[2], b[1]), (b[2], b[3]), (b[0], b[3])])
                regions += seams.cells_of([box], geo.x_left, geo.y_top, geo.res, ospec.nrows, ospec.ncols)

        def forced(x_left, y_top, res, nrows, ncols):
            return seams.forced_sources(edits, ids_by_name, x_left + off[0], y_top + off[1], res, nrows, ncols)

        def todo(w, regions):
            return any(r0 < w.r1 and r1 > w.r0 and c0 < w.c1 and c1 > w.c0 for r0, r1, c0, c1 in regions)

        def build(regions):
            preview = tiles.Subsampler(ospec.nrows, ospec.ncols, bands=4, dtype=np.uint8, fill=0)
            counts = np.zeros(len(names) + 1, np.int64)
            covered = rebuilt = 0
            labels = {}
            with GeoTiffWriter(tif, ospec.nrows, ospec.ncols, 4, np.uint8, geo, threads=ctx.threads) as writer, \
                    GeoTiffWriter(src, ospec.nrows, ospec.ncols, 1, dt, geo, threads=ctx.threads) as swriter:

                def put(w, rgba, lab):
                    nonlocal covered
                    writer.write(w.r0, w.c0, rgba)
                    swriter.write(w.r0, w.c0, lab)
                    preview.add(w.r0, w.c0, rgba)
                    covered += int((rgba[:, :, 3] > 0).sum())
                    counts[:] += np.bincount(lab.ravel().astype(np.int64), minlength=len(counts))[: len(counts)]

                def label_sink(w, ids):
                    labels[(w.r0, w.c0)] = lut[ids + 1]

                def sink(w, rgba):
                    nonlocal rebuilt
                    rebuilt += 1
                    put(w, rgba, labels.pop((w.r0, w.c0)))

                def skip(w):
                    rows, cols = w.r1 - w.r0, w.c1 - w.c0
                    put(w, old.read(w.r0, w.c0, rows, cols), olds.read(w.r0, w.c0, rows, cols)[:, :, 0].astype(dt))

                res = build_ortho(recon, grid, spec, o.resolution, image_root(cfg), o.image_scale, o.edge_margin,
                                  prefetch=min(ctx.threads, 8), visibility=o.true_ortho, blend=o.blend,
                                  occlusion_tol=o.occlusion_tol, tile=cfg.compute.tile_size, sink=sink,
                                  label_sink=label_sink, forced=forced if edits else None,
                                  todo=(lambda w: todo(w, regions)) if regions is not None else None, skip=skip)
            return res, preview, counts, covered, rebuilt

        try:
            res, preview, counts, covered, rebuilt = build(regions)
        except Cancelled:
            raise
        except Exception as exc:  # noqa: BLE001 - a broken earlier result must not stop the run
            if regions is None:
                raise
            log.warning("could not reuse the earlier orthomosaic (%s); building it again", exc)
            regions = None
            res, preview, counts, covered, rebuilt = build(None)
        (out / seams.NAMES_FILE).write_text(json.dumps({"photos": names}, indent=1))
        (out / STATE_FILE).write_text(json.dumps({"key": key, "edits": keys, "bounds": bounds}))
        save_png(tif.parent / "orthomosaic_preview.png", preview.array)
        s = res.spec
        ctx.metrics[self.name] = {
            "resolution_m": s.res, "rows": s.nrows, "cols": s.ncols, "images_used": int((counts[1:] > 0).sum()),
            "coverage": covered / max(s.nrows * s.ncols, 1),
            "edited_areas": sum(e.photo in ids_by_name for e in edits), "tiles_rebuilt": rebuilt,
            "incremental": regions is not None}
        if regions is not None:
            log.info("orthomosaic: %d tiles rebuilt for changed source edits, the rest kept", rebuilt)
        return {"ortho": tif, "ortho_sources": src}
