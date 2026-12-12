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


def run(config: str | Path, **kwargs) -> Context:
    """Run a project file; keyword arguments go to :meth:`Project.run`."""
    return Project(config).run(**kwargs)
