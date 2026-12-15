"""Measuring tools: coordinates, distances, areas, profiles, cross-sections and volumes on the height models.

:func:`compute` works on any :class:`~topolux.raster.volume.HeightSurface`;
:meth:`topolux.Project.measure` runs it on the project's DSM and DTM and
keeps the result with the project (:class:`MeasurementStore`). The map and
3D pages of the desktop app draw into the same store.
"""

from __future__ import annotations

from topolux.measure.geometry import (
    area,
    as_points,
    chainage_text,
    cross_sections,
    distance,
    heights,
    point,
    profile,
    sample_line,
)
from topolux.measure.output import write_profile_csv, write_sections_csv, write_sections_dxf
from topolux.measure.store import KINDS, Measurement, MeasurementStore, export, summary
from topolux.raster.volume import HeightSurface

__all__ = ["KINDS", "HeightSurface", "Measurement", "MeasurementStore", "area", "chainage_text", "compute",
           "cross_sections", "distance", "export", "heights", "point", "profile", "sample_line", "summary",
           "write_profile_csv", "write_sections_csv", "write_sections_dxf"]

# options each kind takes (the rest are refused, so a typo does not pass silently)
OPTIONS = {
    "point": set(),
    "distance": {"step"},
    "area": set(),
    "profile": {"step"},
    "sections": {"interval", "width", "step", "start"},
    "volume": {"base", "base_z", "base_surface", "use_polygon_z", "sigma"},
}


def compute(kind: str, coords, surfaces: dict[str, HeightSurface], surface: str | None = None, **options) -> dict:
    """Full results of one measurement.

    ``surfaces`` maps names (``"DSM"``, ``"DTM"``) to height models;
    ``surface`` names the one a distance, area or volume is measured on (the
    first by default). Profiles and sections use all of them. For a volume
    ``base_surface`` is a :class:`HeightSurface` or the name of one in
    ``surfaces``.
    """
    from topolux.raster.volume import polygon_volume
    from topolux.vector.model import Feature, close_ring

    if kind not in OPTIONS:
        raise ValueError(f"unknown measurement {kind!r} (use {', '.join(OPTIONS)})")
    extra = set(options) - OPTIONS[kind]
    if extra:
        raise ValueError(f"{kind} does not take {', '.join(sorted(extra))}")
    main = None
    if surfaces:
        key = surface if surface is not None else next(iter(surfaces))
        lookup = {k.lower(): v for k, v in surfaces.items()}
        if str(key).lower() not in lookup:
            raise ValueError(f"no {str(key).upper()} surface (have {', '.join(surfaces)})")
        main = lookup[str(key).lower()]
    if kind == "point":
        return point(coords, surfaces)
    if kind == "distance":
        return distance(coords, main, options.get("step"))
    if kind == "area":
        return area(coords, main)
    if kind == "profile":
        return profile(coords, surfaces, options.get("step"))
    if kind == "sections":
        return cross_sections(coords, surfaces, float(options.get("interval", 10.0)),
                              float(options.get("width", 20.0)), options.get("step"), float(options.get("start", 0.0)))
    if main is None:
        raise ValueError("a volume needs a surface")
    base_surface = options.get("base_surface")
    if isinstance(base_surface, str):
        lookup = {k.lower(): v for k, v in surfaces.items()}
        if base_surface.lower() not in lookup:
            raise ValueError(f"no {base_surface} surface for the base")
        base_surface = lookup[base_surface.lower()]
    base = options.get("base", "surface" if base_surface is not None else "triangulated")
    ring = close_ring(as_points(coords, 3))
    return polygon_volume(main, Feature("Polygon", [ring]), base, base_z=options.get("base_z"),
                          base_surface=base_surface, use_polygon_z=bool(options.get("use_polygon_z", False)),
                          sigma=options.get("sigma"))
