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

    def run(self, targets=None, force=(), until: str | None = None, stages: list | None = None) -> Context:
        c = self.config.compute
        accel.set_native(c.native)
        if c.threads:
            accel.set_threads(c.threads)
        pipe = Pipeline(self.config, stages) if stages is not None else self.pipeline
        return pipe.run(targets, force, until)

    def status(self) -> list[dict]:
        return self.pipeline.status()


def run(config: str | Path, **kwargs) -> Context:
    """Run a project file; keyword arguments go to :meth:`Project.run`."""
    return Project(config).run(**kwargs)
