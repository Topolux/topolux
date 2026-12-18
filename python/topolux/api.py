"""High-level Python API.

Example::

    import topolux

    project = topolux.Project("survey/topolux.toml")
    ctx = project.run()                 # whole pipeline, cached stages are skipped
    project.run(until="georef")         # stop after georeferencing
    print(ctx.artifacts["ortho"])
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from topolux import accel
from topolux.core.config import Config, default_config_toml, load_config
from topolux.core.pipeline import Context, Pipeline

log = logging.getLogger("topolux")

PAUSE_AFTER = "georef"  # a run that waits for the control point marks stops after this stage



# why there is no mesh to open (the GUI shows these in the user's language)
NO_MESH_OFF = "the mesh step is turned off in the project settings; turn it on and run the project"
NO_MESH_YET = "the project has no 3D mesh yet; it is made when the project runs with the mesh step on"
NO_MESH_PARTS = "the project's mesh is made once every part of the block has finished"
NO_MESH_FILES = "the files of the project's 3D mesh were not found in its output folder"

class Project:
    def __init__(self, config: str | Path | Config):
        if isinstance(config, Config):
            self.config = config
            self.path = None
        else:
            path = Path(config)
            if path.is_dir():
                path = path / "topolux.toml"
            self.path = path
            self.config = load_config(path)
        self._pipeline: Pipeline | None = None

    @classmethod
    def create(cls, directory: str | Path, **kwargs) -> "Project":
        """Write a starter ``topolux.toml`` in ``directory`` and open it."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        path = d / "topolux.toml"
        if path.exists():
            raise FileExistsError(path)
        path.write_text(default_config_toml(**kwargs))
        return cls(path)

    @property
    def pipeline(self) -> Pipeline:
        if self._pipeline is None:
            self._pipeline = Pipeline(self.config)
        return self._pipeline

    def run(self, targets=None, force=(), until: str | None = None, stages: list | None = None,
            on_event=None, cancel=None, pause: bool = True) -> Context:
        """Run the pipeline; see :meth:`topolux.core.pipeline.Pipeline.run`.

        A whole run (no ``targets``, ``until`` or ``stages``) stops after the photos are aligned
        when the control points still have to be marked (see :meth:`pause_reason`); the context
        then has ``metrics["paused"]``. ``pause=False`` runs through.

        A whole run of a block that needs more memory than ``[compute] max_memory_gb`` allows runs in
        parts (``compute.split = "auto"``, see :mod:`topolux.distributed.auto`); the context then holds
        the merged products.
        """
        c = self.config.compute
        accel.set_native(c.native)
        if c.threads:
            accel.set_threads(c.threads)
        if stages is None:
            problems = self.check_inputs(targets, until)
            if problems:
                from topolux.core.pipeline import InputError

                raise InputError(problems)
        reason = None
        whole = not targets and until is None and stages is None
        if pause and targets is None and until is None and stages is None:
            reason = self.pause_reason()
        if whole and c.split == "auto":
            from topolux.distributed.auto import plan, run_in_parts

            parts = plan(self.config)
            est, bud = parts.estimate / 2**30, parts.budget / 2**30
            if reason:
                # the control points are marked on one alignment of the whole block; the parts reuse it
                log.info("the whole block of %d photos is aligned as one model so the control points can be "
                         "marked; the run stops after the alignment", parts.images)
                if parts.per_part:
                    log.info("after the marking the later steps run in parts of about %d photos (%s: about "
                             "%.1f GB needed, %.1f GB allowed); the whole block is first adjusted on all control "
                             "points together and the parts start at the dense cloud", parts.per_part,
                             parts.reason, est, bud)
            elif parts.per_part:
                log.info("the block of %d photos runs in parts of about %d photos (%s: about %.1f GB needed, "
                         "%.1f GB allowed)", parts.images, parts.per_part, parts.reason, est, bud)
                ctx = run_in_parts(self, parts, on_event, cancel, force)
                _log_disk_use(self.config.workdir)
                return ctx
            else:
                log.info("the block of %d photos runs in one piece (%s: about %.1f GB needed, %.1f GB allowed)",
                         parts.images, parts.reason, est, bud)
        if reason:
            until = PAUSE_AFTER
        pipe = Pipeline(self.config, stages) if stages is not None else self.pipeline
        ctx = pipe.run(targets, force, until, on_event=on_event, cancel=cancel)
        if whole:
            _log_disk_use(self.config.workdir)
        if reason:
            ctx.metrics["paused"] = {"after": PAUSE_AFTER, "reason": reason}
            if on_event is not None:
                from topolux.core.events import Event

                on_event(Event("log", PAUSE_AFTER, None, reason, data={"paused": True, "after": PAUSE_AFTER}))
        return ctx

    def check_inputs(self, targets=None, until: str | None = None) -> list[str]:
        """Problems with the project's input files (control points, positions, measurements...) that
        would stop a run, found without processing anything; empty when the run can start. Every run
        checks this first, so a bad file never fails after the photos are aligned."""
        pipe = self.pipeline
        if until:
            targets = [until]
        return pipe.check_inputs(pipe.upstream(targets) if targets else None)

    def pause_reason(self) -> str | None:
        """Why a whole run stops after the alignment, or None: the project has control or check points
        and none of them is marked in two photos yet (``[control] pause``)."""
        cfg = self.config
        c = cfg.control
        if c.pause == "never" or c.file is None or cfg.scale.targets != "none":
            return None
        try:
            from topolux.io.control import read_project_control

            cs = read_project_control(cfg)
        except Exception:  # noqa: BLE001 - a broken file stops the control stage with its own message
            return None
        points = [n for n, p in cs.points.items() if p.role in ("gcp", "cp")]
        if not points:
            return None
        photos: dict[str, set] = {}
        for o in cs.observations:
            photos.setdefault(o.point, set()).add(o.image)
        if any(len(photos.get(n, ())) >= 2 for n in points):
            return None
        return (f"photos aligned; mark the {len(points)} control and check points in the photos, then run "
                "again to adjust the model on them and continue")

    def start(self, targets=None, force=(), until: str | None = None, on_event=None, pause: bool = True):
        """Run in a background thread; returns a :class:`~topolux.core.jobs.Job` (progress, cancel)."""
        from topolux.core.jobs import Job

        return Job(self, targets, force, until, on_event, pause=pause).start()

    def reload(self) -> None:
        """Read ``topolux.toml`` again (after it was edited)."""
        if self.path is not None:
            self.config = load_config(self.path)
            self._pipeline = None

    def save(self, path: str | Path | None = None) -> Path:
        """Write the current configuration as ``topolux.toml``."""
        from topolux.core.config import dump_config

        target = Path(path) if path else self.path
        if target is None:
            raise ValueError("this project has no file yet; pass a path")
        target.write_text(dump_config(self.config))
        self.path = target
        return target

    def outputs(self) -> dict[str, Path]:
        """Artifacts of finished stages that still exist."""
        from topolux.distributed.auto import merged_outputs

        stages = self.pipeline.load_manifest().get("stages", {})
        out = {}
        for st in stages.values():
            for k, v in st.get("artifacts", {}).items():
                if Path(v).exists():
                    out[k] = Path(v)
        # products of a run in parts, where they are newer than those of a run in one piece
        for k, p in merged_outputs(self.config).items():
            if k not in out or p.stat().st_mtime > out[k].stat().st_mtime:
                out[k] = p
        return out

    def runs_in_parts(self) -> bool:
        """True when a whole run of this project would be processed in parts (see :meth:`run`)."""
        if self.config.compute.split != "auto":
            return False
        from topolux.distributed.auto import plan

        try:
            return plan(self.config).per_part > 0
        except OSError:
            return False

    def status(self) -> list[dict]:
        """Stages of the pipeline with their state, or the three steps of a run in parts."""
        if self.runs_in_parts():
            from topolux.distributed.auto import parts_status

            return parts_status(self.config)
        return self.pipeline.status()

    def check(self, progress=None, threads: int = 0):
        """Check the photos before processing: blur, exposure, copies, GPS, overlap.

        Returns a :class:`topolux.check.CheckResult`; nothing is changed. See
        :meth:`exclude` to leave photos out.
        """
        from topolux.check import check_project

        return check_project(self.config, progress=progress, threads=threads or self.config.compute.threads)

    def exclude(self, names, add: bool = True) -> list[str]:
        """Leave photos out of processing (names relative to the image folder).

        With ``add`` the names join those already left out; otherwise they
        replace them (an empty list takes every photo back). The project file
        is updated when the project has one. Returns the new list.
        """
        from topolux.check.exclude import set_excluded
        from topolux.gui.fields import with_value

        new = sorted(set(self.config.project.exclude if add else ()) | {str(n).replace("\\", "/") for n in names})
        base = self.config.base_dir
        self.config = with_value(self.config, "project.exclude", new)
        self.config.base_dir = base
        self._pipeline = None
        if self.path is not None:
            set_excluded(self.path, new)
        return new

    def volume(self, polygons, surface: str | Path = "dsm", base: str = "triangulated", *,
               base_z: float | None = None, base_surface: str | Path | None = None,
               use_polygon_z: bool = False, sigma: float | None = None) -> list[dict]:
        """Cut and fill volumes inside each polygon of a vector file.

        ``polygons`` is a GeoPackage, GeoJSON, KML/KMZ or DXF file (DXF in the
        project's coordinate system). ``surface`` and ``base_surface`` are
        ``"dsm"``, ``"dtm"`` or a height GeoTIFF, e.g. the DSM of another date.
        See :func:`topolux.raster.volume.polygon_volume` for the bases.
        """
        from topolux.raster.volume import polygon_volume
        from topolux.vector.read import read_polygons, to_stored

        recon, frame = self._frame()
        meas = self._surface(surface, recon)
        ref = self._surface(base_surface, recon) if base_surface is not None else None
        if base == "surface" and ref is None:
            raise ValueError("base 'surface' needs base_surface (dsm, dtm or a GeoTIFF)")
        feats, crs = read_polygons(polygons)
        feats = to_stored(feats, crs, frame)
        if sigma is None:  # height accuracy of a photogrammetric surface: about one ground sampling distance
            sigma = self.pipeline.load_manifest().get("stages", {}).get("dsm", {}).get("metrics", {}).get("gsd_m")
        out = []
        for i, f in enumerate(feats, 1):
            r = {"polygon": f.props.get("name") or f.props.get("Name") or f"polygon {i}"}
            r.update(polygon_volume(meas, f, base, base_z=base_z, base_surface=ref,
                                    use_polygon_z=use_polygon_z, sigma=sigma))
            out.append(r)
        return out

    # -- measuring -------------------------------------------------------------------
    def measurements(self):
        """The measurements kept with the project (:class:`topolux.measure.MeasurementStore`)."""
        from topolux.measure import MeasurementStore

        crs = None
        try:
            crs = self._measure_frame()[1]
        except RuntimeError:
            pass
        return MeasurementStore(self.config.workdir / "measure" / "measurements.json", crs)

    def surfaces(self) -> dict:
        """The project's height models by name (``"DSM"``, ``"DTM"``) in absolute coordinates."""
        from topolux.raster.volume import HeightSurface

        offset, _ = self._measure_frame()
        outs = self.outputs()
        out = {}
        for name in ("dsm", "dtm"):
            grid = outs.get(f"{name}_grid")
            if grid is not None:
                out[name.upper()] = HeightSurface.from_grid(grid, offset, name.upper())
        if not out:
            raise RuntimeError("the project has no surface model yet; run it first")
        return out

    def measure(self, kind: str, coords, *, surface: str = "dsm", name: str = "", save: bool = False,
                source: str = "api", **options):
        """Measure on the project's height models.

        ``kind`` is ``point``, ``distance``, ``area``, ``profile``,
        ``sections`` or ``volume``; ``coords`` are the vertices as
        ``(x, y)`` or ``(x, y, z)`` in the project's coordinate system.
        ``surface`` (``dsm`` or ``dtm``) is the model a distance, area or
        volume is measured on; profiles and sections show both. Options:
        ``step`` (distance, profile, sections), ``interval``, ``width`` and
        ``start`` (sections), and ``base``, ``base_z``, ``base_surface``
        (``dsm``, ``dtm`` or a GeoTIFF), ``use_polygon_z`` and ``sigma``
        (volume, as in :meth:`volume`).

        Returns a :class:`topolux.measure.Measurement` whose ``result`` holds
        the figures and ``details`` the full results (the samples of a
        profile or sections). With ``save`` it is kept with the project.
        """
        from topolux.measure import Measurement, compute, summary

        surfaces = self.surfaces()
        opts = dict(options)
        if kind == "volume":
            bs = opts.get("base_surface")
            if bs is not None and str(bs).lower() not in ("dsm", "dtm"):
                from topolux.raster.volume import HeightSurface

                opts["base_surface"] = HeightSurface.from_geotiff(self.config.resolve(Path(bs)))
            if opts.get("sigma") is None:
                gsd = self.pipeline.load_manifest().get("stages", {}).get("dsm", {}).get("metrics", {}).get("gsd_m")
                opts["sigma"] = gsd
        full = compute(kind, coords, surfaces, surface=surface, **opts)
        stored = {k: (str(v) if k == "base_surface" and v is not None else v) for k, v in options.items()}
        if kind in ("distance", "area", "volume"):
            stored["surface"] = surface.upper()
        m = Measurement(kind, coords, name, stored, summary(full), source=source)
        m.details = full
        if save:
            self.measurements().add(m)
        return m

    def export_measurements(self, path: str | Path, ids=None) -> Path:
        """Write saved measurements (all, or those in ``ids``) to GeoPackage, CSV, GeoJSON or DXF."""
        from topolux.measure import export

        store = self.measurements()
        items = list(store) if ids is None else [store.get(i) for i in ids]
        return export(path, items, store.crs)

    # -- vector digitizing ------------------------------------------------------------
    def vectors(self):
        """The project's vector layers (:class:`topolux.digitize.VectorStore`), in the project's coordinates."""
        from topolux.digitize import VectorStore

        path = self.config.workdir / "vectors" / "layers.json"
        cached = getattr(self, "_vectors", None)  # one store per project, read again if the file changed
        if cached is not None and cached.path == path and cached.stamp == cached.file_stamp():
            return cached
        crs = None
        try:
            crs = self._measure_frame()[1]
        except RuntimeError:
            pass
        self._vectors = VectorStore(path, crs)
        return self._vectors

    def _vector_frame(self, store=None):
        from types import SimpleNamespace

        try:
            crs = self._measure_frame()[1]
        except RuntimeError:
            crs = (store or self.vectors()).crs
        return SimpleNamespace(crs=crs, offset=(0.0, 0.0, 0.0))

    def add_vector(self, layer: str, coords, props: dict | None = None, *, height: str | None = None,
                   step: float | None = None):
        """Add a point, line or polygon to a layer of the project; returns the new feature.

        ``coords`` are the vertices as ``(x, y)`` or ``(x, y, z)`` (a polygon
        with holes: a list of rings). With ``height`` ``"dsm"`` or ``"dtm"``
        the heights come from that model; lines and rings first get a vertex
        every ``step`` metres when ``step`` is given, so they follow the ground.
        """
        store = self.vectors()
        parts = coords
        if height:
            from topolux.digitize import drape

            surf = self.surfaces().get(str(height).upper())
            if surf is None:
                raise RuntimeError(f"the project has no {str(height).upper()} yet")
            geom = store.layer(layer).geometry
            first = coords[0] if len(coords) else None
            rings = geom == "Polygon" and first is not None and len(first) and hasattr(first[0], "__len__")
            parts = drape(list(coords) if rings else [coords], surf, step if geom != "Point" else None)
        return store.add_feature(layer, parts, props)

    def import_vectors(self, path: str | Path, name: str | None = None) -> list[str]:
        """Add the features of a GeoPackage, GeoJSON, KML/KMZ, DXF or shapefile as layers; returns their names.

        Files with a coordinate system are converted to the project's; DXF
        files are taken to be in it.
        """
        store = self.vectors()
        return store.import_file(self.config.resolve(Path(path)), self._vector_frame(store), name)

    def export_vectors(self, path: str | Path, layers=None):
        """Write layers (all, or the names in ``layers``) to .gpkg, .dxf, .geojson or .shp."""
        return self.vectors().export(Path(path), list(layers) if layers else None)

    # -- 3D drawing ------------------------------------------------------------------------
    def mesh_index(self, region=None, textured: bool = True):
        """The project's 3D mesh, ready to draw on (:class:`topolux.draw3d.MeshIndex`).

        ``region`` opens part of it: ``"boundary"`` (the processing area),
        ``(xmin, ymin, xmax, ymax)`` or a polygon in the project's coordinates.
        The textured OBJ is used when there is one, otherwise the PLY.
        """
        from topolux.draw3d import MeshIndex

        outs = self.outputs()
        path = outs.get("mesh") if textured else None
        path = path or outs.get("mesh_ply") or outs.get("mesh")
        if path is None:
            raise RuntimeError(self._no_mesh())
        reg = self.boundary_region() if isinstance(region, str) and region == "boundary" else region
        if isinstance(region, str) and region != "boundary":
            raise ValueError("region is 'boundary', a box (xmin, ymin, xmax, ymax) or a polygon")
        if isinstance(region, str) and reg is None:
            raise RuntimeError("the project has no processing boundary ([project] boundary)")
        cacheable = region is None or isinstance(region, str)
        key = (str(path), path.stat().st_mtime_ns, textured, region)
        cached = getattr(self, "_mesh_cache", None)
        if cacheable and cached is not None and cached[0] == key:
            return cached[1]
        index = MeshIndex.load(path, reg, textured=textured)
        if cacheable:
            self._mesh_cache = (key, index)
        return index

    def _no_mesh(self) -> str:
        """Why the project has no mesh to open, without asking for a step that already ran."""
        if not self.config.mesh.enabled:
            return NO_MESH_OFF
        try:
            ran = "mesh" in self.pipeline.load_manifest().get("stages", {})
        except Exception:  # noqa: BLE001 - no manifest yet
            ran = False
        split = self.config.workdir / "submodels" / "split.json"
        if split.exists():
            from topolux.stages._util import read_json

            try:
                parts = read_json(split)["submodels"]
                if not all((Path(e["dir"]) / "done.json").exists() for e in parts):
                    return NO_MESH_PARTS
            except (OSError, KeyError, ValueError, TypeError):
                pass
            return NO_MESH_FILES
        return NO_MESH_FILES if ran else NO_MESH_YET

    def boundary_region(self):
        """The processing area in the project's coordinates (a Boundary), or None."""
        from types import SimpleNamespace

        from topolux.vector.boundary import project_boundary

        try:
            crs = self._measure_frame()[1]
        except RuntimeError:
            crs = None
        return project_boundary(self.config, SimpleNamespace(crs=crs, offset=(0.0, 0.0, 0.0)))

    def photo_rays(self, region=None):
        """Drawing on the oriented photos (:class:`topolux.draw3d.PhotoRays`) against the 3D mesh."""
        from topolux.draw3d import PhotoRays

        recon, _ = self._frame()
        return PhotoRays(recon, self.mesh_index(region))

    def drawings(self, layers=None) -> list:
        """The drawn vertices as ``(vertices, closed)`` pairs, for snapping."""
        store = self.vectors()
        out = []
        for name in layers or store.names():
            lay = store.layer(name)
            for f in lay.features:
                for p in f.parts:
                    out.append((p, lay.geometry == "Polygon"))
        return out

    def pick(self, image, u: float, v: float, snap_px: float = 8.0, region=None):
        """The 3D point (project coordinates) at pixel (u, v) of a photo, cut with the mesh.

        With ``snap_px`` a drawn vertex or a visible mesh corner within that
        many pixels of the click is taken, otherwise a drawn or mesh edge
        nearby. Returns a :class:`topolux.draw3d.Pick` or None (no mesh there).
        """
        return self.photo_rays(region).pick(image, u, v, snap_px=snap_px, drawings=self.drawings())

    def views(self, xyz, hidden: bool = False, region=None) -> list:
        """The photos that see a 3D point, best first (:class:`topolux.draw3d.View`, pixel in each)."""
        return self.photo_rays(region).views(xyz, hidden=hidden)

    def add_cadastre_layers(self, language: str = "en") -> list[str]:
        """Add the cadastre layers (buildings, parcels, walls, fences, roads, points) that are missing.

        ``language`` ``"tr"`` gives the Turkish names (BINA, PARSEL, ...);
        returns the names of the layers that were added.
        """
        from topolux.draw3d import add_template

        return add_template(self.vectors(), language)

    def draw(self, layer: str, coords, props: dict | None = None, *, square: bool = False, snap: float = 0.0,
             share: float = 0.0, height: str | None = None):
        """Add a 3D feature drawn on the mesh or the photos to a vector layer.

        ``coords`` are ``(x, y, z)`` vertices in the project's coordinates.
        ``snap`` (m) moves each vertex to a drawn vertex, mesh corner or edge
        within that distance; ``square`` makes the corners of a polygon right
        angles (three corners get the fourth that makes a rectangle); ``share``
        (m) gives corners within that distance of another polygon of the layer
        that polygon's corner, so neighbours share the wall; ``height``
        (``"dsm"`` or ``"dtm"``) takes the heights from a surface model, e.g.
        ``"dtm"`` for a building footprint.
        """
        from topolux.draw3d import tools

        store = self.vectors()
        lay = store.layer(layer)
        v = np.asarray(coords, np.float64)
        v = v[None] if v.ndim == 1 else v
        if lay.geometry == "Polygon" and len(v) > 3 and np.allclose(v[0], v[-1], rtol=0.0, atol=1e-9):
            v = v[:-1]
        if snap > 0:
            index = self.mesh_index()
            drawn = self.drawings()
            v = np.array([index.snap(p, snap, drawn).point if p.shape[0] >= 3 else p for p in v])
        if lay.geometry == "Polygon":
            if square and len(v) == 3:  # three corners: the fourth completes a rectangle
                v = tools.rectangle_through(v[0], v[1], v[2])
            elif square:
                sq = tools.square(v)
                v = sq if len(sq) >= 3 else v
            if share > 0:
                others = [f.parts[0] for f in lay.features]
                v = tools.share_walls(v, others, share)
        if height:
            surf = self.surfaces().get(str(height).upper())
            if surf is None:
                raise RuntimeError(f"the project has no {str(height).upper()} yet")
            v = tools.set_heights(v, surf)
        return store.add_feature(layer, [v] if lay.geometry != "Point" else v[:1], props)

    # -- semi-automatic building extraction ---------------------------------------------
    def building_candidates(self):
        """The building candidates found so far (:class:`topolux.extract.CandidateStore`)."""
        from topolux.extract import CandidateStore

        crs = None
        try:
            crs = self._measure_frame()[1]
        except RuntimeError:
            pass
        return CandidateStore(self.config.workdir / "extract" / "candidates.json", crs)

    def _extract_points(self, bounds=None, pad: float = 5.0):
        """(xyz, classes or None) of the classified or dense cloud, in project coordinates.

        Only the points within ``pad`` of ``bounds`` are kept; the cloud is read piece by piece.
        """
        from topolux.io.cloudsource import PointSource, read_region

        outs = self.outputs()
        for key in ("classified_las", "dense_las"):
            if outs.get(key):
                return read_region(PointSource.open(outs[key]), bounds, pad, what="Building extraction")
        if outs.get("dense_cloud"):
            offset, _ = self._measure_frame()
            xyz, _ = read_region(PointSource.open(outs["dense_cloud"]), None if bounds is None else
                                 bounds, pad, offset=offset, what="Building extraction")
            return xyz, None
        return None, None

    def extract_buildings(self, region=None, *, min_height: float = 2.5, min_area: float = 20.0,
                          walls: bool = True, res: float | None = None, settings=None) -> list:
        """Find building candidates; returns the new ones (they wait as ``pending``).

        Footprints come from the DSM, the DTM and the classified cloud; facade
        points from oblique photos move each edge from the roof outline onto
        the wall, and roof planes give an LOD2 solid. ``region`` is
        ``"boundary"`` (the processing area), ``(xmin, ymin, xmax, ymax)`` or
        None (the whole DSM). Candidates already accepted or rejected are not
        offered again; pending ones found again are replaced and keep their number.
        """
        from topolux import extract

        surf = self.surfaces()
        if "DSM" not in surf or "DTM" not in surf:
            raise RuntimeError("building extraction needs both the DSM and the DTM; run the project first")
        boundary = None
        bounds = None
        if isinstance(region, str):
            if region != "boundary":
                raise ValueError("region is 'boundary' or a box (xmin, ymin, xmax, ymax)")
            boundary = self.boundary_region()
            if boundary is None:
                raise RuntimeError("the project has no processing boundary ([project] boundary)")
            bounds = boundary.bounds
        elif region is not None:
            bounds = tuple(float(v) for v in region)
            if len(bounds) != 4:
                raise ValueError("region is 'boundary' or a box (xmin, ymin, xmax, ymax)")
        xyz, cls = self._extract_points(bounds)
        found = extract.find(surf["DSM"], surf["DTM"], xyz, cls, bounds, walls=walls, settings=settings,
                             min_height=min_height, min_area=min_area, res=res)
        if boundary is not None:
            mids = np.array([c.ring[:, :2].mean(axis=0) for c in found]).reshape(-1, 2)
            inside = boundary.contains(np.c_[mids, np.zeros(len(mids))]) if len(mids) else []
            found = [c for c, ok in zip(found, inside) if ok]
        return self.building_candidates().merge(found)

    def _building_layer(self, store, layer: str | None):
        from topolux.draw3d.cadastre import TEMPLATES

        if layer:
            return store.layer(layer).name
        names = {n.lower(): n for n in store.names()}
        for want in ("building", "bina"):
            if want in names:
                return names[want]
        name, geom, color, fields = TEMPLATES["en"][0]
        store.add_layer(name, geom, color, fields)
        return name

    def accept_buildings(self, ids=None, *, min_score: float | None = None, layer: str | None = None) -> list:
        """Accept candidates (by number, or all pending ones with at least ``min_score``) into a
        building layer (``layer``, else BUILDING or BINA, made when missing); returns the new features."""
        cands = self.building_candidates()
        if ids is None and min_score is None:
            raise ValueError("give the candidate numbers or a minimum score")
        pick = [cands.get(i) for i in ids] if ids is not None else \
            [c for c in cands.by_status("pending") if c.score >= float(min_score)]
        store = self.vectors()
        name = self._building_layer(store, layer)
        fields = store.layer(name).fields
        hkey = "yukseklik_m" if "yukseklik_m" in fields else "height_m"
        out = []
        for c in pick:
            if c.status == "accepted":
                continue
            props = {hkey: round(c.height, 2), "roof": c.roof_type, "candidate": c.id, "score": c.score}
            out.append(store.add_feature(name, [c.ring], props, save=False))
            c.status = "accepted"
        store.save()
        cands.save()
        return out

    def reject_buildings(self, ids) -> list:
        """Mark candidates as rejected; they are kept so that a new search leaves them out."""
        return self.building_candidates().set_status(list(ids), "rejected")

    def export_buildings(self, path: str | Path, status: str | None = "accepted") -> Path:
        """LOD2 buildings to CityJSON (``.json``), OBJ or 3D DXF; ``status`` None writes every candidate."""
        from topolux.extract import write

        cands = self.building_candidates()
        pick = cands.by_status(status)
        if not pick:
            raise RuntimeError(f"no {status or ''} building candidates to write".replace("  ", " "))
        items = [{"id": c.id, "faces": c.faces, "lod": c.lod,
                  "attributes": {"roof_type": c.roof_type, "height_m": round(c.height, 2), "score": c.score,
                                 "status": c.status}} for c in pick]
        return write(self.config.resolve(Path(path)), items, cands.crs)

    def index_rasters(self) -> dict[str, Path]:
        """GeoTIFFs that statistics can be taken from, by name.

        The index maps of a multispectral project (``ndvi``, ``ndre`` ...),
        ``reflectance`` (one band per spectral band), ``temperature``,
        ``dsm`` and ``dtm``.
        """
        outs = self.outputs()
        found = {}
        refl = outs.get("reflectance")
        if refl is not None:
            for p in sorted(Path(refl).parent.glob("*.tif")):
                if p.name != Path(refl).name:
                    found[p.stem.lower()] = p
            found["reflectance"] = Path(refl)
        for key in ("temperature", "dsm", "dtm"):
            if outs.get(key) is not None and str(outs[key]).lower().endswith((".tif", ".tiff")):
                found[key] = outs[key]
        return found

    def _raster(self, raster) -> Path:
        rasters = self.index_rasters()
        if str(raster).lower() in rasters:
            return rasters[str(raster).lower()]
        p = self.config.resolve(Path(raster))
        if not p.exists():
            raise FileNotFoundError(f"no raster {raster!r} (the project has: {', '.join(rasters) or 'none yet'})")
        return p

    def _polygons(self, source, store):
        """(features, layer or None) of a project polygon layer or of a vector file."""
        if str(source).lower() in {n.lower() for n in store.names()}:
            lay = store.layer(source)
            if lay.geometry != "Polygon":
                raise ValueError(f"layer {lay.name!r} has no polygons")
            return lay.to_layer(store.crs).features, lay
        from topolux.vector.read import read_polygons, to_stored

        feats, crs = read_polygons(self.config.resolve(Path(source)))
        return to_stored(feats, crs, self._vector_frame(store)), None

    def vector_stats(self, layer, raster: str | Path = "ndvi", *, band: int = 1, ids=None,
                     save: bool = False) -> list[dict]:
        """Statistics of a raster inside each polygon of a layer (or of a vector file).

        ``raster`` is an index name (``ndvi``, ``ndre`` ..., see
        :meth:`index_rasters`) or a GeoTIFF; ``band`` counts from 1. With
        ``save`` (project layers only) the mean, minimum, maximum and
        standard deviation become the fields ``<raster>_mean`` and so on.
        Returns one dict per polygon: ``id`` (a layer) or ``name`` (a file)
        and the figures of :func:`topolux.digitize.zonal_stats`.
        """
        from topolux.digitize import zonal_stats

        path = self._raster(raster)
        store = self.vectors()
        feats, lay = self._polygons(layer, store)
        if lay is not None:
            feats = [f for f in feats if ids is None or f.props["fid"] in ids]
            keys = [f.props["fid"] for f in feats]
        elif save:
            raise ValueError("save works on the project's own layers; import the file first")
        else:
            keys = [str(f.props.get("name") or f.props.get("Name") or i) for i, f in enumerate(feats, 1)]
        stats = zonal_stats(path, feats, band - 1)
        out = [{("id" if lay is not None else "name"): k, **s} for k, s in zip(keys, stats)]
        if save:
            tag = Path(str(raster)).stem.lower().replace(" ", "_") + (f"_b{band}" if band != 1 else "")
            names = [f"{tag}_{m}" for m in ("mean", "min", "max", "std")]
            values = {k: {n: s.get(n.rsplit("_", 1)[1]) for n in names} for k, s in zip(keys, stats)}
            store.set_values(lay.name, values, dict.fromkeys(names, "REAL"))
        return out

    def prescription_map(self, fields, raster: str | Path = "ndvi", *, cell: float = 10.0, zones: int = 3,
                         method: str = "quantile", rates=None, band: int = 1, out: str | Path | None = None,
                         layer: str | None = None, min_cover: float = 0.5) -> dict:
        """A grid application (prescription) map over field polygons from an index map.

        ``fields`` is a polygon layer of the project or a vector file. The
        fields are cut into ``cell`` metre squares, each square's mean index
        is put into one of ``zones`` classes (``quantile``: equal numbers of
        squares, ``equal``: equal index ranges; zone 1 is the lowest index)
        and ``rates`` (one per zone, lowest index zone first, e.g. kg/ha)
        become each square's ``rate``. ``out`` writes the map to .shp (what
        most spreader and sprayer terminals read), .gpkg, .geojson or .dxf;
        ``layer`` also keeps it as a project layer. Returns ``features``,
        ``breaks`` (the class limits), ``zones`` (per zone: squares, area,
        mean index, rate and ``amount`` = rate x hectares) and ``path`` /
        ``layer`` when written.
        """
        import numpy as np

        from topolux.digitize import prescription
        from topolux.vector.model import Layer

        store = self.vectors()
        feats, lay = self._polygons(fields, store)
        if lay is not None:
            for f in feats:
                f.props["name"] = f.props.get("name") or f"{lay.name} {f.props['fid']}"
        squares, breaks = prescription(self._raster(raster), feats, cell=cell, zones=zones, method=method,
                                       rates=rates, band=band - 1, min_cover=min_cover)
        summary = []
        for z in range(1, zones + 1):
            sq = [f for f in squares if f.props["zone"] == z]
            area = float(sum(f.props["area_m2"] for f in sq))
            rate = float(rates[z - 1]) if rates is not None else None
            summary.append({"zone": z, "squares": len(sq), "area_m2": area,
                            "index_mean": float(np.mean([f.props["index_mean"] for f in sq])) if sq else None,
                            "rate": rate, "amount": rate * area / 10000.0 if rate is not None else None})
        result = {"features": squares, "breaks": [float(b) for b in breaks], "zones": summary}
        types = {"field": "TEXT", "zone": "INTEGER", "index_mean": "REAL", "rate": "REAL", "area_m2": "REAL"}
        if out is not None:
            from topolux.vector import write_dxf, write_geojson, write_gpkg
            from topolux.vector.shapefile import write_shapefile

            out = Path(out)
            lay_out = Layer(layer or out.stem, squares, store.crs, types)
            suffix = out.suffix.lower()
            if suffix == ".gpkg":
                result["path"] = write_gpkg(out, [lay_out])
            elif suffix == ".shp":
                result["path"] = write_shapefile(out, lay_out)
            elif suffix in (".geojson", ".json"):
                result["path"] = write_geojson(out, lay_out)
            elif suffix == ".dxf":
                from topolux.digitize import zone_color

                colors = {f"zone_{z}": zone_color(z, zones) for z in range(1, zones + 1)}
                result["path"] = write_dxf(out, [lay_out], layer_of=lambda f: f"zone_{f.props['zone']}",
                                           colors=colors)
            else:
                raise ValueError(f"{out.name}: use .shp, .gpkg, .geojson or .dxf")
        if layer:
            name = store.unique_name(layer)
            store.add_layer(name, "Polygon", fields=types, save=False)
            for f in squares:
                store.add_feature(name, f.parts, f.props, save=False)
            store.save()
            result["layer"] = name
        return result

    # -- seamline editing -------------------------------------------------------------------
    def source_edits(self) -> list:
        """Areas of the orthomosaic given to a chosen photo (:class:`topolux.raster.seams.SourceEdit`), in order."""
        from topolux.raster import seams

        return seams.load_edits(self.config)

    def set_source_edits(self, edits) -> Path:
        """Replace the source edits; the next run of the orthomosaic rebuilds only the tiles that change."""
        from topolux.raster import seams

        crs = None
        if self.outputs().get("oriented"):
            crs = self._measure_frame()[1]
        return seams.save_edits(self.config, list(edits), crs)

    def add_source_edit(self, photo: str, polygon) -> list:
        """Give the area inside ``polygon`` [(x, y), ...] (project coordinates) to ``photo``; returns all edits.

        The photo must be one of the aligned photos. A later edit wins where two overlap.
        """
        from topolux.raster import seams

        names = set(self.photo_names())
        if names and photo not in names:
            raise ValueError(f"{photo!r} is not one of the aligned photos")
        edits = self.source_edits() + [seams.SourceEdit(photo, [tuple(p[:2]) for p in polygon])]
        self.set_source_edits(edits)
        return edits

    def remove_source_edit(self, index: int) -> list:
        """Remove the edit at ``index`` (0 is the first); returns the edits left."""
        edits = self.source_edits()
        if not -len(edits) <= index < len(edits):
            raise IndexError(f"there is no source edit {index}")
        del edits[index]
        self.set_source_edits(edits)
        return edits

    def clear_source_edits(self) -> None:
        self.set_source_edits([])

    def photo_names(self) -> list[str]:
        """Names of the aligned photos (empty before alignment)."""
        oriented = self.outputs().get("oriented")
        if oriented is None:
            return []
        from topolux.core.model import Reconstruction

        recon = Reconstruction.load(oriented)
        return sorted(recon.images[i].name for i in recon.registered_ids)

    def photos_at(self, x: float, y: float, z: float | None = None, limit: int | None = None) -> list:
        """Photos that see the point (x, y[, z]) in project coordinates, nearest to their centre first.

        Without ``z`` the height comes from the DSM. Returns :class:`topolux.raster.seams.PhotoChoice` items.
        """
        from topolux.raster import seams

        recon, _ = self._frame()
        if z is None:
            z = self._height_at(x, y, recon)
        return seams.photos_at(recon, float(x), float(y), float(z), self.config.ortho.edge_margin, limit)

    def source_photo_at(self, x: float, y: float) -> str | None:
        """The photo the orthomosaic takes at (x, y), from its source map; None where there is none."""
        from topolux.raster import seams

        ortho = self.outputs().get("ortho")
        sm = seams.SourceMap.beside(ortho) if ortho else None
        return sm.photo_at(float(x), float(y)) if sm else None

    def _height_at(self, x, y, recon) -> float:
        grid = self.outputs().get("dsm_grid")
        if grid is not None:
            from topolux.raster.volume import HeightSurface

            surf = HeightSurface.from_grid(grid, recon.frame.offset, "DSM")
            r = surf.spec.res
            z, _ = surf.window(x - r, y - r, x + r, y + r, margin=1)
            z = z[np.isfinite(z)]
            if len(z):
                return float(np.median(z))
        pts = getattr(recon, "points", None)
        if pts is not None and len(pts):
            return float(np.median(np.asarray(pts)[:, 2])) + float(recon.frame.offset[2])
        return float(recon.frame.offset[2])

    def _measure_frame(self):
        """(frame offset, CRS) of the reconstruction, cached while the oriented model is unchanged."""
        oriented = self.outputs().get("oriented")
        if oriented is None:
            raise RuntimeError("the project has no oriented images yet; run it first")
        key = (str(oriented), Path(oriented).stat().st_mtime_ns)
        cached = getattr(self, "_frame_cache", None)
        if cached is None or cached[0] != key:
            recon, _ = self._frame()
            cached = (key, (tuple(float(v) for v in recon.frame.offset), recon.frame.crs))
            self._frame_cache = cached
        return cached[1]

    def _frame(self):
        from types import SimpleNamespace

        from topolux.core.model import Reconstruction

        oriented = self.outputs().get("oriented")
        if oriented is None:
            raise RuntimeError("the project has no oriented images yet; run it first")
        recon = Reconstruction.load(oriented)
        return recon, SimpleNamespace(crs=recon.frame.crs, offset=(0.0, 0.0, 0.0))

    def _surface(self, which, recon):
        from topolux.raster.volume import HeightSurface

        if str(which).lower() in ("dsm", "dtm"):
            key = f"{str(which).lower()}_grid"
            grid = self.outputs().get(key)
            if grid is None:
                raise RuntimeError(f"the project has no {str(which).upper()} yet")
            return HeightSurface.from_grid(grid, recon.frame.offset, str(which).upper())
        return HeightSurface.from_geotiff(self.config.resolve(Path(which)))


def _log_disk_use(workdir: Path) -> None:
    """Log how much disk the project's results take, with the largest folders."""
    from topolux.core.files import disk_use, format_bytes

    rows = disk_use(workdir)
    if rows:
        log.info("disk use of %s: %s (%s)", workdir, format_bytes(sum(b for _, b in rows)),
                 ", ".join(f"{name} {format_bytes(b)}" for name, b in rows[:5]))


def run(config: str | Path, **kwargs) -> Context:
    """Run a project file; keyword arguments go to :meth:`Project.run`."""
    return Project(config).run(**kwargs)
