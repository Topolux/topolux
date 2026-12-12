"""Plugin registries.

Each extension point is a :class:`Registry`. Built-in implementations
register themselves with the ``register`` decorator. Third-party packages
add implementations through Python entry points, for example in their
``pyproject.toml``::

    [project.entry-points."topolux.sfm"]
    mybackend = "mypkg.sfm:MyBackend"

Entry points are loaded lazily, the first time a name is not found, so
startup stays fast. Modules named in the ``TOPOLUX_PLUGINS`` environment
variable (comma separated) are imported at the same moment, for plugins that
are not installed as a package; worker processes inherit the variable.
"""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import Callable, Iterator
from importlib import metadata
from typing import Generic, TypeVar

log = logging.getLogger(__name__)

T = TypeVar("T")


class PluginNotFound(KeyError):
    pass


_env_imported: set[str] = set()


def _import_env_plugins() -> None:
    for mod in filter(None, (m.strip() for m in os.environ.get("TOPOLUX_PLUGINS", "").split(","))):
        if mod in _env_imported:
            continue
        _env_imported.add(mod)
        try:
            importlib.import_module(mod)
        except Exception as exc:
            log.warning("plugin module %s failed to load: %s", mod, exc)


class Registry(Generic[T]):
    def __init__(self, group: str, description: str = ""):
        self.group = group
        self.description = description
        self._items: dict[str, T] = {}
        self._entry_points_loaded = False

    def register(self, name: str, obj: T | None = None):
        """Register ``obj`` under ``name``; usable as a decorator."""

        def deco(o: T) -> T:
            if name in self._items and self._items[name] is not o:
                raise ValueError(f"{self.group}: {name!r} is already registered")
            self._items[name] = o
            return o

        return deco(obj) if obj is not None else deco

    def _load_entry_points(self) -> None:
        if self._entry_points_loaded:
            return
        self._entry_points_loaded = True
        _import_env_plugins()
        try:
            eps = metadata.entry_points(group=self.group)
        except Exception:  # pragma: no cover - broken environment
            return
        for ep in eps:
            if ep.name in self._items:
                continue
            try:
                self._items[ep.name] = ep.load()
            except Exception as exc:
                log.warning("plugin %s:%s failed to load: %s", self.group, ep.name, exc)

    def get(self, name: str) -> T:
        if name not in self._items:
            self._load_entry_points()
        try:
            return self._items[name]
        except KeyError:
            raise PluginNotFound(
                f"no {self.group} plugin named {name!r}; available: {', '.join(self.names()) or 'none'}"
            ) from None

    def names(self) -> list[str]:
        self._load_entry_points()
        return sorted(self._items)

    def __contains__(self, name: str) -> bool:
        try:
            self.get(name)
            return True
        except PluginNotFound:
            return False

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())


STAGES: Registry = Registry("topolux.stages", "pipeline stages")
SFM_BACKENDS: Registry = Registry("topolux.sfm", "structure-from-motion engines")
DENSE_BACKENDS: Registry = Registry("topolux.dense", "dense matching engines")
POSITION_READERS: Registry[Callable] = Registry("topolux.position_readers", "camera position file readers")
CONTROL_READERS: Registry[Callable] = Registry("topolux.control_readers", "ground control file readers")
GNSS_SOLVERS: Registry = Registry("topolux.gnss_solvers", "GNSS solver plugins")
MESH_BACKENDS: Registry = Registry("topolux.mesh", "surface meshing engines")
SPLAT_BACKENDS: Registry = Registry("topolux.splat", "Gaussian splatting trainers")

ALL_REGISTRIES = (STAGES, SFM_BACKENDS, DENSE_BACKENDS, POSITION_READERS, CONTROL_READERS, GNSS_SOLVERS,
                  MESH_BACKENDS, SPLAT_BACKENDS)
