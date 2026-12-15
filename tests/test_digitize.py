"""Vector digitizing: layers and attributes, file round trips, snapping, heights, zonal statistics, application maps."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
from topolux.digitize import VectorStore, drape, prescription, snap, zonal_stats, zone_breaks, zone_color
from topolux.raster.geotiff import GeoInfo, write_geotiff
from topolux.raster.grid import GridSpec
from topolux.raster.volume import HeightSurface
from topolux.vector.model import Feature, Layer, ring_area
from topolux.vector.shapefile import read_shapefile, write_shapefile

CRS = "EPSG:32635"
X0, Y0 = 500000.0, 4500000.0  # lower-left corner of the test area
FRAME = SimpleNamespace(crs=CRS, offset=(0.0, 0.0, 0.0))


def P(x, y, *z):
    return [X0 + x, Y0 + y, *z]


def square(x0, y0, x1, y1):
    return [P(x0, y0), P(x1, y0), P(x1, y1), P(x0, y1)]


def same_ring(a, b):
    """The same ring, whichever vertex it starts at and whichever way round it runs."""
    a, b = np.asarray(a, float)[:, :2], np.asarray(b, float)[:, :2]
    if len(a) != len(b):
        return False
    return any(np.allclose(np.roll(r, k, axis=0), b) for r in (a, a[::-1]) for k in range(len(a)))


def make_store(path):
    s = VectorStore(path, CRS)
    s.add_layer("Parcels", "polygon", "#ff8800", {"owner": "text", "rate": "real"})
    s.add_feature("Parcels", [square(0, 0, 40, 30), square(10, 10, 20, 20)], {"owner": "Ayşe", "rate": 120.5})
    s.add_feature("Parcels", square(50, 0, 80, 30), {"owner": "Can", "visits": 3})
    s.add_layer("Road", "line")
    s.add_feature("Road", [P(0, 35, 101.5), P(40, 36, 102.0), P(80, 35, 103.25)], {"name": "köy yolu"})
    s.add_layer("Trees", "point", "#00c000")
    s.add_feature("Trees", P(5, 5, 99.0), {"height_m": 4.5})
    s.add_feature("Trees", P(25, 5, 99.5), {"height_m": 6})
    return s


# -- store ---------------------------------------------------------------------------------
def test_store_layers_features_and_attributes(tmp_path):
    path = tmp_path / "vectors" / "layers.json"
    s = make_store(path)
    assert s.names() == ["Parcels", "Road", "Trees"]
    lay = s.layer("parcels")  # case does not matter
    assert lay.fields == {"owner": "TEXT", "rate": "REAL", "visits": "INTEGER"}
    a, b = lay.features
    assert (a.id, b.id) == (1, 2) and len(a.parts) == 2 and a.props == {"owner": "Ayşe", "rate": 120.5}
    s.set_value("Parcels", 2, "rate", "95,5")  # a decimal comma is fine
    s.set_value("Parcels", 2, "visits", "4")
    s.set_value("Parcels", 1, "owner", "")
    with pytest.raises(ValueError):
        s.set_value("Parcels", 1, "visits", "2.5")
    s.add_field("Trees", "species", "text")
    s.set_value("Trees", 2, "species", "ceviz")
    with pytest.raises(ValueError):
        s.add_field("Trees", "Species")
    with pytest.raises(ValueError):
        s.add_layer("ROAD", "line")
    with pytest.raises(ValueError):
        s.add_feature("Road", [P(0, 0)])  # a line needs two vertices
    with pytest.raises(ValueError):
        s.add_layer("Blobs", "blob")
    s.remove_feature("Trees", 1)
    s.rename_layer("Road", "Roads")
    assert s.unique_name("Roads") == "Roads 2"

    again = VectorStore(path)  # everything was saved
    assert again.crs == CRS and again.names() == ["Parcels", "Roads", "Trees"]
    a, b = again.layer("Parcels").features
    assert a.props["owner"] is None and b.props == {"owner": "Can", "visits": 4, "rate": 95.5}
    road = again.layer("Roads").features[0]
    assert road.has_z and road.coords[2].tolist() == P(80, 35, 103.25)
    assert [(f.id, f.props) for f in again.layer("Trees").features] == [(2, {"height_m": 6.0, "species": "ceviz"})]
    assert again.layer("Trees").fields["height_m"] == "REAL"
    # polygons are stored without the repeated closing vertex
    assert len(a.parts[0]) == 4
    again.remove_layer("Roads")
    assert VectorStore(path).names() == ["Parcels", "Trees"]


@pytest.mark.parametrize("suffix", [".gpkg", ".geojson", ".shp", ".dxf"])
def test_export_and_import_round_trip(tmp_path, suffix):
    s = make_store(tmp_path / "a.json")
    out = s.export(tmp_path / f"out{suffix}")
    files = out if isinstance(out, list) else [out]
    assert all(p.exists() for p in files)
    back = VectorStore(tmp_path / "b.json", CRS)
    names = [n for p in files for n in back.import_file(p, FRAME)]
    assert len(names) == 3
    parcels, road, trees = (back.layer(n) for n in names)
    assert (parcels.geometry, road.geometry, trees.geometry) == ("Polygon", "LineString", "Point")
    if suffix == ".dxf":  # DXF has no holes: the hole comes back as a polygon of its own
        p1, hole, p2 = parcels.features
        rings = [p1.parts[0], hole.parts[0]]
    else:
        p1, p2 = parcels.features
        rings = p1.parts
    assert same_ring(rings[0], square(0, 0, 40, 30)) and same_ring(rings[1], square(10, 10, 20, 20))
    assert same_ring(p2.parts[0], square(50, 0, 80, 30)) and not p1.has_z
    assert road.features[0].has_z and np.allclose(road.features[0].coords, [P(0, 35, 101.5), P(40, 36, 102.0),
                                                                           P(80, 35, 103.25)])
    assert np.allclose([f.coords[0] for f in trees.features], [P(5, 5, 99.0), P(25, 5, 99.5)])
    if suffix != ".dxf":  # DXF keeps layers and colours, not attributes
        assert p1.props["owner"] == "Ayşe" and p1.props["rate"] == pytest.approx(120.5)
        assert p2.props["visits"] == 3 and road.features[0].props["name"] == "köy yolu"
        assert trees.features[1].props["height_m"] == pytest.approx(6.0)
    else:
        assert names == ["Parcels", "Road", "Trees"]
    if suffix in (".geojson", ".shp"):
        assert [p.name for p in files] == [f"out_Parcels{suffix}", f"out_Road{suffix}", f"out_Trees{suffix}"]


def test_import_converts_coordinate_systems(tmp_path):
    pyproj = pytest.importorskip("pyproj")
    lon, lat = pyproj.Transformer.from_crs(CRS, "EPSG:4326", always_xy=True).transform(X0 + 10.0, Y0 + 20.0)
    kml = tmp_path / "pts.kml"
    kml.write_text(f"""<?xml version="1.0"?><kml xmlns="http://www.opengis.net/kml/2.2"><Document><Placemark>
<name>well</name><Point><coordinates>{lon:.10f},{lat:.10f},0</coordinates></Point></Placemark></Document></kml>""")
    s = VectorStore(tmp_path / "s.json", CRS)
    (name,) = s.import_file(kml, FRAME)
    (f,) = s.layer(name).features
    assert f.coords[0, :2] == pytest.approx(P(10, 20), abs=1e-3) and f.props.get("name") == "well"


# -- files ---------------------------------------------------------------------------------
def test_shapefile_round_trip(tmp_path):
    poly = Feature("Polygon", [np.array(square(0, 0, 10, 10), float), np.array(square(2, 2, 4, 4), float)],
                   {"zone": 1, "rate": 120.5, "name": "çiftlik"})
    path = write_shapefile(tmp_path / "rx.shp", Layer("rx", [poly], CRS, {"zone": "INTEGER", "rate": "REAL",
                                                                         "name": "TEXT"}))
    for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
        assert path.with_suffix(ext).exists()
    (lay,) = read_shapefile(path)
    assert lay.crs == CRS
    (f,) = lay.features
    assert f.props == {"zone": 1, "rate": 120.5, "name": "çiftlik"}
    outer, hole = f.parts
    assert same_ring(outer, square(0, 0, 10, 10)) and same_ring(hole, square(2, 2, 4, 4))
    assert ring_area(outer) < 0 < ring_area(hole)  # as stored: outer ring clockwise, holes counter-clockwise
    head = path.read_bytes()[:36]
    assert int.from_bytes(head[32:36], "little") == 5
    line = Feature("LineString", [np.array([P(0, 0, 1.0), P(5, 5, 2.0)])], {"id": 7})
    (lay,) = read_shapefile(write_shapefile(tmp_path / "l.shp", Layer("l", [line], None, {"id": "INTEGER"})))
    assert lay.crs is None and np.allclose(lay.features[0].parts[0], [P(0, 0, 1.0), P(5, 5, 2.0)])
    assert not (tmp_path / "l.prj").exists()
    with pytest.raises(ValueError):
        write_shapefile(tmp_path / "mix.shp", Layer("m", [poly, line], CRS))


def test_dxf_layer_colours(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    s = make_store(tmp_path / "a.json")
    s.add_layer("Empty", "point", "#3fa7ff")
    doc = ezdxf.readfile(s.export(tmp_path / "out.dxf"))
    lays = {ly.dxf.name: ly for ly in doc.layers}
    assert lays["Parcels"].rgb == (255, 136, 0) and lays["Parcels"].color == 30  # nearest standard colour
    assert lays["Trees"].rgb == (0, 192, 0) and "Empty" in lays
    msp = doc.modelspace()
    assert len(msp.query("POINT[layer=='Trees']")) == 2
    assert len(msp.query("POLYLINE[layer=='Road']")) == 1  # a 3D line
    assert len(msp.query("LWPOLYLINE[layer=='Parcels']")) == 3  # outer rings and the hole
    from topolux.vector import write_dxf

    f = Feature("LineString", [np.array([P(0, 0), P(1, 1)])], {})
    doc = ezdxf.readfile(write_dxf(tmp_path / "c.dxf", Layer("x", [f]), color_of=lambda _: "#00ff00"))
    (e,) = doc.modelspace().query("LWPOLYLINE")
    assert e.rgb == (0, 255, 0)


# -- snapping and heights ------------------------------------------------------------------
def test_snap_prefers_vertices_then_edges():
    ring = (np.array(square(0, 0, 10, 10)), True)
    line = (np.array([P(20, 0), P(20, 10)]), False)
    assert snap(X0 + 10.4, Y0 + 9.7, 1.0, [ring, line]) == (X0 + 10, Y0 + 10, "vertex")
    x, y, kind = snap(X0 + 5.0, Y0 - 0.3, 1.0, [ring, line])
    assert kind == "edge" and (x, y) == pytest.approx((X0 + 5.0, Y0))
    x, y, kind = snap(X0 + 0.4, Y0 + 5.0, 1.0, [ring])  # the closing edge of a ring counts
    assert kind == "edge" and (x, y) == pytest.approx((X0, Y0 + 5.0))
    x, y, kind = snap(X0 + 20.5, Y0 + 5.0, 1.0, [line])
    assert (x, y) == pytest.approx((X0 + 20, Y0 + 5))
    assert snap(X0 + 15.0, Y0 + 5.0, 1.0, [ring, line]) is None
    assert snap(X0 + 20.0, Y0 + 10.6, 1.0, [(np.array([P(20, 10)]), False)])[2] == "vertex"


def plane_surface(res=0.5, n=200):
    spec = GridSpec(X0, Y0 + n * res, res, n, n)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs - X0, ys - Y0)
    return HeightSurface((100.0 + 0.2 * X - 0.1 * Y - 50.0).astype(np.float32), spec, 50.0, "DTM")


def test_drape_on_a_plane():
    surf = plane_surface()
    (line,) = drape([[P(10, 10), P(30, 50)]], surf)
    assert line[:, 2] == pytest.approx([100 + 2 - 1, 100 + 6 - 5], abs=1e-4)
    (dense,) = drape([np.array([P(10, 10), P(30, 10)])], surf, step=5.0)
    assert len(dense) == 5 and dense[:, 0] - X0 == pytest.approx([10, 15, 20, 25, 30])
    assert dense[:, 2] == pytest.approx(100 + 0.2 * (dense[:, 0] - X0) - 1.0, abs=1e-4)
    (off,) = drape([[P(-50, 10)]], surf)
    assert np.isnan(off[0, 2])


# -- statistics and application maps -------------------------------------------------------
@pytest.fixture
def index_map(tmp_path):
    """A 1 m index raster over 0..60 x 0..40 m: index = x / 100 + y / 1000, with a hole and nodata."""
    nrows, ncols = 40, 60
    cx = np.arange(ncols) + 0.5
    cy = nrows - (np.arange(nrows) + 0.5)
    a = (cx[None, :] / 100.0 + cy[:, None] / 1000.0).astype(np.float32)
    a[30:32, 5:7] = np.nan  # rows 30-31 are y 8..10, cols 5-6 x 5..7
    a[0, :] = -9999.0  # the top row (y 39..40) has no data
    path = write_geotiff(tmp_path / "ndvi.tif", a[:, :, None], GeoInfo(X0, Y0 + nrows, 1.0, CRS, -9999.0))
    return path, a


def hand_stats(a, x0, y0, x1, y1, hole=None):
    """Cells of the index map whose centres fall in a rectangle (minus a hole), with data."""
    cx = np.arange(a.shape[1]) + 0.5
    cy = a.shape[0] - (np.arange(a.shape[0]) + 0.5)
    inside = (cx[None, :] > x0) & (cx[None, :] < x1) & (cy[:, None] > y0) & (cy[:, None] < y1)
    if hole:
        hx0, hy0, hx1, hy1 = hole
        inside &= ~((cx[None, :] > hx0) & (cx[None, :] < hx1) & (cy[:, None] > hy0) & (cy[:, None] < hy1))
    v = a[inside & np.isfinite(a) & (a != -9999.0)].astype(np.float64)
    return v


def test_zonal_stats_match_hand_computed(index_map):
    path, a = index_map
    f1 = Feature("Polygon", [np.array(square(2, 3, 12, 15), float)], {})
    f2 = Feature("Polygon", [np.array(square(30, 20, 50, 40), float), np.array(square(35, 25, 40, 30), float)], {})
    f3 = Feature("Polygon", [np.array(square(200, 200, 210, 210), float)], {})
    s1, s2, s3 = zonal_stats(path, [f1, f2, f3])
    for s, v in ((s1, hand_stats(a, 2, 3, 12, 15)), (s2, hand_stats(a, 30, 20, 50, 40, (35, 25, 40, 30)))):
        assert s["count"] == v.size
        assert s["mean"] == pytest.approx(v.mean(), rel=1e-9) and s["std"] == pytest.approx(v.std(), rel=1e-6)
        assert s["min"] == pytest.approx(v.min()) and s["max"] == pytest.approx(v.max())
        assert s["median"] == pytest.approx(np.median(v))
    assert s1["count"] == 10 * 12 - 4  # four cells of the NaN hole are inside
    assert s2["count"] == 20 * 19 - 25  # the nodata row and the polygon's hole are left out
    assert s2["area_m2"] == pytest.approx(20 * 20 - 25) and s2["covered_m2"] == pytest.approx(s2["count"])
    assert s3["count"] == 0 and s3["mean"] is None
    with pytest.raises(ValueError):
        zonal_stats(path, [f1], band=1)


def test_zone_breaks():
    v = np.arange(1, 101, dtype=float)
    assert zone_breaks(v, 4, "quantile") == pytest.approx(np.quantile(v, [0.25, 0.5, 0.75]))
    assert zone_breaks(v, 3, "equal") == pytest.approx([34.0, 67.0])
    assert zone_breaks(v, 1).size == 0
    with pytest.raises(ValueError):
        zone_breaks(v, 3, "jenks")
    assert zone_color(1, 3) == "#d73027" and zone_color(3, 3).startswith("#1a")


def test_prescription_zones_and_rates(index_map):
    path, a = index_map
    field = Feature("Polygon", [np.array(square(0, 0, 60, 30), float)], {"name": "north"})
    squares, breaks = prescription(path, [field], cell=10.0, zones=3, method="equal", rates=[120, 100, 80])
    assert len(squares) == 6 * 3  # 10 m squares over 60 x 30 m
    means = {}
    for sq in squares:
        x0, y0 = sq.parts[0][0] - [X0, Y0]
        v = hand_stats(a, x0, y0, x0 + 10, y0 + 10)
        assert sq.props["index_mean"] == pytest.approx(v.mean(), abs=1e-6)
        means[(x0, y0)] = sq.props["index_mean"]
        assert sq.props["field"] == "north" and sq.props["area_m2"] == 100.0
    lo, hi = min(means.values()), max(means.values())
    assert breaks == pytest.approx([lo + (hi - lo) / 3, lo + 2 * (hi - lo) / 3])
    for sq in squares:
        z = 1 + int(np.searchsorted(breaks, sq.props["index_mean"], side="right"))
        assert sq.props["zone"] == z and sq.props["rate"] == [120, 100, 80][z - 1]
    # index rises with x: the west column is zone 1, the east column zone 3
    assert {sq.props["zone"] for sq in squares if sq.parts[0][0][0] == X0} == {1}
    assert {sq.props["zone"] for sq in squares if sq.parts[0][0][0] == X0 + 50} == {3}
    q, qb = prescription(path, [field], cell=10.0, zones=3)
    counts = np.bincount([s.props["zone"] for s in q])[1:]
    assert counts.tolist() == [6, 6, 6] and q[0].props["rate"] is None
    # a square whose centre is outside the field is left out; one mostly without data too
    tri = Feature("Polygon", [np.array([P(0, 0), P(30, 0), P(0, 30)], float)], {})
    t, _ = prescription(path, [tri], cell=10.0, zones=1)
    assert len(t) == 3  # the three squares on the diagonal have their centres on the edge
    top = Feature("Polygon", [np.array(square(0, 30, 10, 40), float)], {})
    (one,), _ = prescription(path, [top], cell=10.0, zones=1)  # 9 of 10 rows have data
    with pytest.raises(ValueError):
        prescription(path, [top], cell=10.0, zones=1, min_cover=0.95)
    with pytest.raises(ValueError):
        prescription(path, [field], zones=3, rates=[1, 2])
    assert json.dumps([s.props for s in squares])  # plain values only
