"""Contour lines, volumes, the processing-area polygon and the vector formats."""

import json
import math
import sqlite3
import zipfile

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy
from topolux.core.config import Config
from topolux.raster.contours import ContourParams, auto_interval, block_mean, build_contours, chaikin
from topolux.raster.grid import GridSpec
from topolux.raster.volume import HeightSurface, polygon_volume, triangulate
from topolux.vector import Feature, Layer, read_polygons, read_vector, write_dxf, write_geojson, write_gpkg
from topolux.vector.boundary import Boundary
from topolux.vector.model import polygon_area, ring_area

native = pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")


def _grid(seed, shape=(37, 53)):
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 1, shape).cumsum(0).cumsum(1).astype(np.float32)
    g[rng.random(shape) < 0.05] = np.nan
    return g


# --- kernels ---------------------------------------------------------------


@native
def test_contour_kernels_native_match_numpy():
    from topolux import _core

    for seed in range(8):
        g = _grid(seed)
        levels = np.linspace(np.nanmin(g), np.nanmax(g), 9)[1:-1]
        a, b = _core.contour_lines(g, levels), _numpy.contour_lines(g, levels)
        for x, y in zip(a, b, strict=True):
            np.testing.assert_array_equal(x, y)
        ring = np.array([[3.3, 2.1], [40.7, 5.2], [30.1, 33.9], [20.0, 12.0], [6.2, 30.4]])
        hole = np.array([[25.0, 10.0], [30.0, 10.0], [28.0, 16.0]])
        xy = np.vstack([ring, hole])
        off = np.array([0, 5, 8], np.int64)
        np.testing.assert_array_equal(_core.polygon_mask(xy, off, 0.0, 37.0, 1.0, 37, 53),
                                      _numpy.polygon_mask(xy, off, 0.0, 37.0, 1.0, 37, 53))
        pts = np.random.default_rng(seed).uniform(0, 45, (500, 2))
        np.testing.assert_array_equal(_core.points_in_polygon(pts, xy, off), _numpy.points_in_polygon(pts, xy, off))


def test_polygon_mask_and_points_agree():
    ring = np.array([[1.0, 1.0], [9.0, 1.5], [8.0, 9.0], [5.0, 4.0], [1.5, 8.5]])
    off = np.array([0, 5], np.int64)
    spec = GridSpec(0.0, 10.0, 0.5, 20, 20)
    mask = accel.polygon_mask(ring, off, spec.x_left, spec.y_top, spec.res, spec.nrows, spec.ncols)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    inside = accel.points_in_polygon(np.column_stack([X.ravel(), Y.ravel()]), ring, off).reshape(mask.shape)
    np.testing.assert_array_equal(mask, inside)
    # the cells cover the polygon's area
    assert abs(mask.sum() * 0.25 - abs(ring_area(ring))) < 0.1 * abs(ring_area(ring))


# --- contours --------------------------------------------------------------


def test_contours_on_inclined_plane():
    spec = GridSpec(0.0, 100.0, 1.0, 100, 100)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    z = (0.3 * X + 0.1 * Y + 7.0).astype(np.float32)
    layer, info = build_contours(z, spec, ContourParams(interval=2.0, resolution=1.0, major_every=5))
    assert info["interval_m"] == 2.0 and info["lines"] == len(layer.features) > 10
    slope = math.hypot(0.3, 0.1)
    for f in layer.features:
        c = f.parts[0]
        assert np.all(c[:, 2] == f.props["elevation"])
        dist = np.abs(0.3 * c[:, 0] + 0.1 * c[:, 1] + 7.0 - f.props["elevation"]) / slope
        assert dist.max() < 0.1  # cells
        assert f.props["type"] == ("major" if round(f.props["elevation"] / 2.0) % 5 == 0 else "minor")
        # higher ground on the right of the line (seen from above)
        d = c[-1, :2] - c[0, :2]
        assert 0.3 * d[1] - 0.1 * d[0] > 0


def test_contour_closed_rings_and_offsets():
    spec = GridSpec(-50.0, 50.0, 0.5, 200, 200)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    hill = (10.0 - np.hypot(X, Y) * 0.2).astype(np.float32)
    layer, info = build_contours(hill, spec, ContourParams(interval=1.0, resolution=0.5), z_offset=100.0,
                                 xy_offset=(500000.0, 4000000.0), crs="EPSG:32635")
    closed = [f for f in layer.features if np.array_equal(f.parts[0][0], f.parts[0][-1])]
    assert closed
    for f in closed:
        c = f.parts[0]
        r = np.hypot(c[:, 0] - 500000.0, c[:, 1] - 4000000.0)
        assert np.allclose(r, (110.0 - f.props["elevation"]) / 0.2, atol=0.1)


def test_contour_helpers():
    assert auto_interval(0, 15) == 0.5 and auto_interval(0, 30) == 1.0 and auto_interval(0, 150) == 5.0
    g = np.arange(16, dtype=np.float32).reshape(4, 4)
    np.testing.assert_allclose(block_mean(g, 2), [[2.5, 4.5], [10.5, 12.5]])
    g[0, :2] = np.nan
    assert block_mean(g, 2)[0, 0] == 4.5  # two of four cells are enough
    g[1, 0] = np.nan
    assert np.isnan(block_mean(g, 2)[0, 0])
    line = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    s = chaikin(line, False, 2)
    assert np.allclose(s[0], line[0]) and np.allclose(s[-1], line[-1]) and len(s) > len(line)
    ring = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.0]])
    s = chaikin(ring, True, 1)
    assert np.allclose(s[0], s[-1])


# --- volume ----------------------------------------------------------------


def _surface(fn, res=0.05, n=600, x0=1000.0, y0=2030.0, z_off=90.0):
    spec = GridSpec(x0, y0, res, n, n)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    return HeightSurface((fn(X, Y) - z_off).astype(np.float32), spec, z_off)


CX, CY = 1015.0, 2015.0


def _circle(r, n=72):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return Feature("Polygon", [np.column_stack([CX + r * np.cos(a), CY + r * np.sin(a)])])


def test_volume_cone_on_sloping_ground():
    R, H = 10.0, 4.0
    s = _surface(lambda x, y: 100.0 + 0.02 * (x - CX) + np.clip(H * (1 - np.hypot(x - CX, y - CY) / R), 0, None))
    v = polygon_volume(s, _circle(12.5))
    exact = math.pi * R * R * H / 3
    assert abs(v["net_m3"] - exact) / exact < 0.005
    assert v["fill_m3"] < 1e-3 * exact and v["void_area_m2"] == 0
    assert abs(v["area_m2"] - polygon_area(_circle(12.5))) < 1e-6


def test_volume_pyramid_bases():
    a, H = 8.0, 4.0
    s = _surface(lambda x, y: 100.0 + np.clip(H * (1 - np.maximum(abs(x - CX), abs(y - CY)) / (a / 2)), 0, None))
    sq = Feature("Polygon", [np.array([[CX - 6, CY - 6], [CX + 6, CY - 6], [CX + 6, CY + 6], [CX - 6, CY + 6]])])
    exact = a * a * H / 3
    for base in ("triangulated", "lowest", "mean"):
        v = polygon_volume(s, sq, base)
        assert abs(v["net_m3"] - exact) / exact < 0.005, base
    v = polygon_volume(s, sq, "fixed", base_z=99.0)
    assert v["base_height_m"] == 99.0
    assert abs(v["net_m3"] - (exact + 144.0)) / (exact + 144.0) < 0.005
    v = polygon_volume(s, sq, "fixed", base_z=101.0)
    assert v["fill_m3"] > 80.0  # at least the flat ground around the pyramid, 80 m2 x 1 m
    assert abs(v["net_m3"] - (exact - 144.0)) / exact < 0.01


def test_volume_two_dates():
    r1 = lambda x, y: np.hypot(x - CX, y - CY)  # noqa: E731
    before = _surface(lambda x, y: 100.0 + np.clip(4.0 * (1 - r1(x, y) / 10.0), 0, None))
    after = _surface(lambda x, y: 100.0 + np.clip(5.0 * (1 - r1(x, y) / 11.0), 0, None))
    v = polygon_volume(after, _circle(12.5), "surface", base_surface=before)
    exact = math.pi * (11 * 11 * 5 - 10 * 10 * 4) / 3
    assert abs(v["net_m3"] - exact) / exact < 0.005
    assert v["fill_m3"] < 1e-3 * exact
    assert v["uncertainty_m3"] == pytest.approx(math.sqrt(2) * 0.05 * v["cells"] * 0.0025)


def test_volume_with_polygon_heights_and_voids():
    s = _surface(lambda x, y: 100.0 + 0.0 * x + 2.0 * ((abs(x - CX) < 3) & (abs(y - CY) < 3)))
    s.grid[300:310, 300:310] = np.nan  # a hole in the middle of the block
    ring = np.array([[CX - 6, CY - 6, 99.0], [CX + 6, CY - 6, 99.0], [CX + 6, CY + 6, 99.0], [CX - 6, CY + 6, 99.0]])
    v = polygon_volume(s, Feature("Polygon", [ring]), use_polygon_z=True)
    assert v["void_area_m2"] == pytest.approx(100 * 0.0025)
    assert abs(v["net_m3"] - (144.0 + 2.0 * 36.0)) < 1.0


def test_triangulate_concave_and_collinear():
    ring = np.array([[0, 0], [4, 0], [4, 4], [2, 1], [0, 4], [0, 2]], float)
    tris = triangulate(ring)
    area = sum(abs(ring_area(ring[t])) for t in tris)
    assert len(tris) == 4 and area == pytest.approx(abs(ring_area(ring)))


# --- vector files ----------------------------------------------------------


def _layer():
    return Layer("contours", [
        Feature("LineString", [np.array([[500000.0, 4e6, 10.0], [500001.0, 4e6 + 2, 10.0], [500003.0, 4e6 + 3, 10.0]])],
                {"elevation": 10.0, "type": "major"}),
        Feature("Polygon", [np.array([[0, 0, 1], [4, 0, 1], [4, 4, 1], [0, 4, 1]], float),
                            np.array([[1, 1, 1], [2, 1, 1], [2, 2, 1]], float)], {"elevation": 1.0, "type": "minor"}),
        Feature("Point", [[[5.0, 6.0, 7.0]]], {"elevation": 7.0, "type": "spot"}),
    ], crs="EPSG:32635")


def test_geopackage_roundtrip(tmp_path):
    path = write_gpkg(tmp_path / "a.gpkg", [_layer(), Layer("area", [Feature("Polygon", [[[0, 0], [1, 0], [1, 1]]])])])
    con = sqlite3.connect(path)
    assert con.execute("PRAGMA application_id").fetchone()[0] == 0x47504B47
    assert con.execute("PRAGMA user_version").fetchone()[0] == 10300
    assert con.execute("SELECT geometry_type_name, z FROM gpkg_geometry_columns WHERE table_name='contours'"
                       ).fetchone() == ("GEOMETRY", 1)
    con.close()
    layers = {lyr.name: lyr for lyr in read_vector(path)}
    a = layers["contours"]
    assert a.crs == "EPSG:32635" and [f.kind for f in a.features] == ["LineString", "Polygon", "Point"]
    np.testing.assert_allclose(a.features[0].parts[0], _layer().features[0].parts[0])
    assert len(a.features[1].parts) == 2 and a.features[1].props == {"elevation": 1.0, "type": "minor"}
    assert layers["area"].crs is None


def test_geojson_kml_dxf(tmp_path):
    lyr = _layer()
    g = read_vector(write_geojson(tmp_path / "a.geojson", lyr))[0]
    assert g.crs == "EPSG:32635" and len(g.features) == 3 and g.features[1].parts[1].shape == (3, 3)
    plain = tmp_path / "b.geojson"
    plain.write_text(json.dumps({"type": "Feature", "properties": {"name": "pile"}, "geometry": {
        "type": "MultiPolygon", "coordinates": [[[[29, 41], [29.1, 41], [29.1, 41.1], [29, 41]]],
                                                [[[30, 41], [30.1, 41], [30.1, 41.1]]]]}}))
    feats, crs = read_polygons(plain)
    assert crs == "EPSG:4326" and len(feats) == 2 and feats[0].props["name"] == "pile"
    kml = """<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark><name>Pile 1</name>
      <Polygon><outerBoundaryIs><LinearRing><coordinates>29.0,41.0,0 29.001,41.0,0 29.001,41.001,0 29.0,41.0,0
      </coordinates></LinearRing></outerBoundaryIs></Polygon></Placemark></Document></kml>"""
    (tmp_path / "c.kml").write_text(kml)
    with zipfile.ZipFile(tmp_path / "c.kmz", "w") as z:
        z.writestr("doc.kml", kml)
    for name in ("c.kml", "c.kmz"):
        feats, crs = read_polygons(tmp_path / name)
        assert crs == "EPSG:4326" and feats[0].props["name"] == "Pile 1" and feats[0].parts[0].shape == (3, 3)
    pytest.importorskip("ezdxf")
    d = read_vector(write_dxf(tmp_path / "a.dxf", lyr, layer_of=lambda f: f.props["type"].upper()))[0]
    assert d.crs is None
    kinds = sorted(f.kind for f in d.features)
    assert kinds == ["LineString", "Point", "Polygon", "Polygon"]  # DXF has no holes: two closed polylines
    line = next(f for f in d.features if f.kind == "LineString")
    np.testing.assert_allclose(line.parts[0], lyr.features[0].parts[0])
    assert line.props["layer"] == "MAJOR"


# --- processing area -------------------------------------------------------


def test_boundary_clips_points_and_grid(tmp_path):
    path = tmp_path / "area.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "crs": {"type": "name", "properties": {
        "name": "urn:ogc:def:crs:EPSG::32635"}}, "features": [{"type": "Feature", "properties": {}, "geometry": {
            "type": "Polygon", "coordinates": [[[500010, 4e6 + 10], [500030, 4e6 + 10], [500030, 4e6 + 30],
                                                [500010, 4e6 + 30], [500010, 4e6 + 10]]]}}]}))

    class Frame:
        crs = "EPSG:32635"
        offset = (500000.0, 4e6, 0.0)

    b = Boundary.load(path, Frame)
    assert b.bounds == (10.0, 10.0, 30.0, 30.0)
    pts = np.array([[15.0, 15.0, 0], [5.0, 15.0, 0], [29.9, 29.9, 0], [31, 20, 0]])
    np.testing.assert_array_equal(b.contains(pts), [True, False, True, False])
    spec = GridSpec(0.0, 40.0, 1.0, 40, 40)
    g = np.ones((40, 40), np.float32)
    cut = b.mask_grid(g, spec, rows_per_block=7)
    assert np.isfinite(g).sum() == 400 and cut == 1200
    assert np.isfinite(g[10:30, 10:30]).all()


def test_boundary_does_not_change_alignment_fingerprint():
    a = Config.model_validate({}).section("project")
    b = Config.model_validate({"project": {"boundary": "area.gpkg"}}).section("project")
    assert a == b and "boundary" not in a
