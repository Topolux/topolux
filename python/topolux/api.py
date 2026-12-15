"""High-level Python API.

Example::

    import topolux

    project = topolux.Project("survey/topolux.toml")
    ctx = project.run()                 # whole pipeline, cached stages are skipped
    project.run(until="georef")         # stop after georeferencing
    print(ctx.artifacts["ortho"])
"""

from __future__ import annotations

from pathlib import Path

from topolux import accel
from topolux.core.config import Config, default_config_toml, load_config
from topolux.core.pipeline import Context, Pipeline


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
            on_event=None, cancel=None) -> Context:
        """Run the pipeline; see :meth:`topolux.core.pipeline.Pipeline.run`."""
        c = self.config.compute
        accel.set_native(c.native)
        if c.threads:
            accel.set_threads(c.threads)
        pipe = Pipeline(self.config, stages) if stages is not None else self.pipeline
        return pipe.run(targets, force, until, on_event=on_event, cancel=cancel)

    def start(self, targets=None, force=(), until: str | None = None, on_event=None):
        """Run in a background thread; returns a :class:`~topolux.core.jobs.Job` (progress, cancel)."""
        from topolux.core.jobs import Job

        return Job(self, targets, force, until, on_event).start()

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
        stages = self.pipeline.load_manifest().get("stages", {})
        out = {}
        for st in stages.values():
            for k, v in st.get("artifacts", {}).items():
                if Path(v).exists():
                    out[k] = Path(v)
        return out

    def status(self) -> list[dict]:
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


def run(config: str | Path, **kwargs) -> Context:
    """Run a project file; keyword arguments go to :meth:`Project.run`."""
    return Project(config).run(**kwargs)
