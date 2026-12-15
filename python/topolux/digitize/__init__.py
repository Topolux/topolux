"""Vector digitizing: point, line and polygon layers drawn on the orthomosaic.

:class:`VectorStore` keeps the layers with the project; :func:`snap`,
:func:`drape`, :func:`zonal_stats` and :func:`prescription` are the tools
around it (snapping, heights from the DSM or DTM, index statistics per
polygon, grid application maps).
"""

from __future__ import annotations

from topolux.digitize.analysis import drape, prescription, snap, zonal_stats, zone_breaks, zone_color
from topolux.digitize.store import (
    EXPORT_SUFFIXES,
    FIELD_TYPES,
    GEOMETRIES,
    PALETTE,
    VectorFeature,
    VectorLayer,
    VectorStore,
    geometry_name,
)

__all__ = ["EXPORT_SUFFIXES", "FIELD_TYPES", "GEOMETRIES", "PALETTE", "VectorFeature", "VectorLayer", "VectorStore",
           "drape", "geometry_name", "prescription", "snap", "zone_breaks", "zone_color",
           "zonal_stats"]
