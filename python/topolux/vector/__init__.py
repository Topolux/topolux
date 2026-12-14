"""Vector data: points, lines and polygons read from and written to GIS and CAD files.

GeoPackage is read and written with Python's own ``sqlite3`` module, GeoJSON
and KML/KMZ with the standard library, DXF with ezdxf. Coordinates are always
``(x, y[, z])``: easting and northing, or longitude and latitude for
geographic systems.
"""

from __future__ import annotations

from topolux.vector.model import Feature, Layer, polygon_rings
from topolux.vector.read import read_polygons, read_vector
from topolux.vector.write import write_dxf, write_geojson, write_gpkg

__all__ = ["Feature", "Layer", "polygon_rings", "read_polygons", "read_vector", "write_dxf", "write_geojson",
           "write_gpkg"]
