"""Measuring tools on analytic surfaces: distances, areas, profiles, cross-sections, storage and export."""

import json
import math

import numpy as np
import pytest
from topolux.measure import (
    Measurement,
    MeasurementStore,
    area,
    chainage_text,
    compute,
    cross_sections,
    distance,
    export,
    heights,
    point,
    profile,
    sample_line,
    summary,
    write_profile_csv,
    write_sections_csv,
    write_sections_dxf,
)
from topolux.raster.grid import GridSpec
from topolux.raster.volume import HeightSurface

X0, Y0 = 500000.0, 4400100.0  # top-left corner, map coordinates


def surface(fn, res=0.1, n=1000, z_off=100.0, name="DSM"):
    spec = GridSpec(X0, Y0, res, n, n)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    return HeightSurface((fn(X - X0, Y - (Y0 - 100.0)) - z_off).astype(np.float32), spec, z_off, name)


def plane(x, y):
    return 120.0 + 0.1 * x + 0.05 * y


def P(x, y, z=None):
    """Local (0..100 m) to map coordinates."""
    return [X0 + x, Y0 - 100.0 + y] + ([] if z is None else [z])


def test_heights_bilinear_and_holes():
    s = surface(plane)
    x = np.array([X0 + 10.03, X0 + 55.55, X0 + 99.9])
    y = np.array([Y0 - 40.07, Y0 - 20.21, Y0 - 99.9])
    assert heights(s, x, y) == pytest.approx(plane(x - X0, y - Y0 + 100.0), abs=2e-3)
    assert np.isnan(heights(s, [X0 - 5], [Y0 - 5])[0])
    # a hole: the remaining neighbours carry the height
    s.grid[500, 500] = np.nan
    xc, yc = X0 + 50.05, Y0 - 50.05  # centre of cell (500, 500)
    z = heights(s, [xc + 0.03], [yc])[0]
    assert np.isfinite(z) and abs(z - plane(50.08, 49.95)) < 0.02
    s.grid[499:502, 499:502] = np.nan
    assert np.isnan(heights(s, [xc], [yc])[0])


def test_point_heights_from_every_surface():
    dsm, dtm = surface(plane), surface(lambda x, y: plane(x, y) - 2.0, name="DTM")
    r = point(P(30.0, 40.0), {"DSM": dsm, "DTM": dtm})
    assert r["x"] == X0 + 30.0 and r["z"] is None
    assert r["z_dsm"] == pytest.approx(plane(30.0, 40.0), abs=1e-3)
    assert r["z_dsm"] - r["z_dtm"] == pytest.approx(2.0, abs=1e-3)
    assert point(P(1.0, 2.0, 7.5))["z"] == 7.5


def test_distance_on_a_plane():
    s = surface(plane)
    a, b, c = P(10, 10), P(70, 10), P(70, 90)
    r = distance([a, b, c], s)
    assert r["length_2d_m"] == pytest.approx(140.0)
    d1 = math.hypot(60.0, 6.0)  # dz = 0.1 * 60
    d2 = math.hypot(80.0, 4.0)  # dz = 0.05 * 80
    assert r["length_3d_m"] == pytest.approx(d1 + d2, rel=1e-6)
    assert r["surface_length_m"] == pytest.approx(d1 + d2, rel=1e-6)
    assert r["dz_m"] == pytest.approx(10.0, abs=1e-3)
    assert r["slope_pct"] == pytest.approx(100 * 10.0 / 140.0, rel=1e-4)
    assert r["void_length_m"] == 0.0
    # heights picked in the 3D view win over the surface for the straight 3D length
    r3 = distance([P(0, 0, 0.0), P(3, 4, 12.0)])
    assert r3 == {"length_2d_m": 5.0, "segments": 1, "length_3d_m": 13.0, "z_start": 0.0, "z_end": 12.0,
                  "dz_m": 12.0, "slope_pct": 240.0}


def test_distance_follows_a_wavy_surface():
    k, amp = 2 * math.pi / 20.0, 1.5
    s = surface(lambda x, y: 110.0 + amp * np.sin(k * x), res=0.05, n=2000)
    r = distance([P(0, 50), P(100, 50)], s, step=0.05)
    t = np.linspace(0, 100, 200001)
    exact = float(np.trapezoid(np.sqrt(1 + (amp * k * np.cos(k * t)) ** 2), t)) if hasattr(np, "trapezoid") else \
        float(np.trapz(np.sqrt(1 + (amp * k * np.cos(k * t)) ** 2), t))
    assert r["surface_length_m"] == pytest.approx(exact, rel=2e-3)
    assert r["length_3d_m"] == pytest.approx(100.0, rel=1e-4)  # both ends at the same height


def test_distance_over_a_hole_and_off_the_model():
    s = surface(plane)
    s.grid[:, 300:400] = np.nan
    r = distance([P(10, 50), P(60, 50)], s)
    assert 9.5 < r["void_length_m"] < 10.5
    r = distance([P(-20, 50), P(10, 50)], s)
    assert "length_3d_m" not in r and r["void_length_m"] > 19.0


def test_area_planar_and_surface():
    s = surface(plane)
    ring = [P(20, 20), P(80, 20), P(80, 60), P(20, 60)]
    r = area(ring, s)
    assert r["area_2d_m2"] == pytest.approx(2400.0)
    assert r["perimeter_m"] == pytest.approx(200.0)
    assert r["surface_area_m2"] == pytest.approx(2400.0 * math.sqrt(1 + 0.1**2 + 0.05**2), rel=1e-6)
    assert r["z_min"] == pytest.approx(plane(20, 20), abs=0.02)
    assert r["z_max"] == pytest.approx(plane(80, 60), abs=0.02)
    assert r["void_area_m2"] == 0.0
    # closed rings and 3D vertices
    r = area(ring + [ring[0]])
    assert r == {"area_2d_m2": pytest.approx(2400.0), "perimeter_m": pytest.approx(200.0)}
    tilted = [P(0, 0, 0.0), P(10, 0, 0.0), P(10, 10, 10.0), P(0, 10, 10.0)]
    assert area(tilted)["area_3d_m2"] == pytest.approx(100.0 * math.sqrt(2.0))


def test_area_on_a_dome():
    R = 30.0
    s = surface(lambda x, y: 100.0 + np.sqrt(np.maximum(R * R - (x - 50) ** 2 - (y - 50) ** 2, 0.0)), res=0.05,
                n=2000)
    a = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    r0 = 20.0
    ring = np.column_stack([X0 + 50 + r0 * np.cos(a), Y0 - 50 + r0 * np.sin(a)])
    r = area(ring, s)
    cap = 2 * math.pi * R * (R - math.sqrt(R * R - r0 * r0))  # spherical cap over radius r0
    assert r["area_2d_m2"] == pytest.approx(math.pi * r0 * r0, rel=1e-3)
    assert r["surface_area_m2"] == pytest.approx(cap, rel=5e-3)


def test_profile_matches_both_surfaces():
    dsm = surface(lambda x, y: plane(x, y) + np.where((x > 40) & (x < 50), 3.0, 0.0))
    dtm = surface(plane, name="DTM")
    line = [P(10, 30), P(90, 30)]
    pr = profile(line, {"DSM": dsm, "DTM": dtm}, step=0.5)
    c = pr["chainage"]
    assert c[0] == 0.0 and c[-1] == pytest.approx(80.0) and np.diff(c).max() <= 0.5 + 1e-9
    assert pr["z"]["DTM"] == pytest.approx(plane(10 + c, 30.0), abs=2e-3)
    bump = (pr["z"]["DSM"] - pr["z"]["DTM"])[(c > 31) & (c < 39)]
    assert bump == pytest.approx(3.0, abs=1e-3)
    st = pr["stats"]["DTM"]
    assert st["climb_m"] == pytest.approx(8.0, abs=1e-3) and st["descent_m"] == pytest.approx(0.0, abs=1e-6)
    sd = pr["stats"]["DSM"]
    assert 2.8 < sd["descent_m"] <= 3.0 and sd["climb_m"] - sd["descent_m"] == pytest.approx(8.0, abs=1e-3)
    assert list(pr["vertex_chainage"]) == [0.0, 80.0]
    c2, x2, y2 = sample_line(np.array([P(0, 0), P(0, 0), P(3, 4)]), 2.0)
    assert list(c2) == [0.0, pytest.approx(5 / 3), pytest.approx(10 / 3), 5.0]


def test_cross_sections_between_two_surfaces():
    dsm = surface(lambda x, y: plane(x, y) + 2.0)
    dtm = surface(plane, name="DTM")
    axis = [P(20, 20), P(60, 20), P(60, 70)]  # 40 m east, then 50 m north
    res = cross_sections(axis, {"DSM": dsm, "DTM": dtm}, interval=10.0, width=20.0, step=0.5)
    st = [s["station_m"] for s in res["sections"]]
    assert st == pytest.approx([0, 10, 20, 30, 40, 50, 60, 70, 80, 90])
    s1 = res["sections"][1]  # 10 m along the first leg, looking east: right is south
    assert s1["label"] == "0+010.00" and s1["bearing_deg"] == pytest.approx(90.0)
    assert s1["xs"][0] == pytest.approx(X0 + 30.0) and s1["ys"][0] == pytest.approx(Y0 - 70.0)
    assert s1["ys"][-1] == pytest.approx(Y0 - 90.0)
    assert s1["offset"][0] == -10.0 and s1["offset"][-1] == 10.0
    assert s1["z"]["DTM"] == pytest.approx(plane(30.0, 20.0 - s1["offset"]), abs=2e-3)
    assert s1["area_between_m2"] == pytest.approx(40.0, abs=0.01)
    assert res["sections"][6]["bearing_deg"] == pytest.approx(0.0)
    assert res["volume_between_m3"] == pytest.approx(40.0 * 90.0, rel=1e-3)
    # the end is always a station
    res = cross_sections([P(0, 50), P(25, 50)], {"DTM": dtm}, 10.0, 6.0)
    assert [s["station_m"] for s in res["sections"]] == pytest.approx([0, 10, 20, 25])
    assert "volume_between_m3" not in res
    assert chainage_text(1234.5) == "1+234.50"


def test_section_files(tmp_path):
    ezdxf = pytest.importorskip("ezdxf")
    dsm = surface(lambda x, y: plane(x, y) + 2.0)
    dtm = surface(plane, name="DTM")
    res = cross_sections([P(20, 20), P(60, 20)], {"DSM": dsm, "DTM": dtm}, 10.0, 20.0, step=1.0)
    out = write_sections_dxf(tmp_path / "sections.dxf", res)
    msp = ezdxf.readfile(out).modelspace()
    assert len(msp.query('POLYLINE[layer=="SECTION_DSM"]')) == 5
    assert len(msp.query('TEXT[layer=="STATION"]')) == 5
    poly = msp.query('POLYLINE[layer=="SECTION_DTM"]')[0]
    z = [v.dxf.location.z for v in poly.vertices]
    assert z[0] == pytest.approx(plane(20.0, 30.0), abs=2e-3)
    sheet = ezdxf.readfile(tmp_path / "sections_sheet.dxf").modelspace()
    assert len(sheet.query('LWPOLYLINE[layer=="SECTION_DTM"]')) == 5
    assert len(sheet.query("TEXT")) == 5
    rows = (write_sections_csv(tmp_path / "s.csv", res)).read_text().splitlines()
    assert rows[0] == "station,station_m,offset_m,x,y,z_dsm,z_dtm" and len(rows) == 1 + 5 * 21
    pr = profile([P(10, 30), P(20, 30)], {"DTM": dtm}, step=1.0)
    rows = write_profile_csv(tmp_path / "p.csv", pr).read_text().splitlines()
    assert rows[0] == "chainage_m,x,y,z_dtm" and len(rows) == 12


def test_compute_dispatch_and_volume():
    dsm = surface(lambda x, y: plane(x, y) + np.where((np.abs(x - 50) < 10) & (np.abs(y - 50) < 10), 4.0, 0.0))
    dtm = surface(plane, name="DTM")
    surfaces = {"DSM": dsm, "DTM": dtm}
    ring = [P(35, 35), P(65, 35), P(65, 65), P(35, 65)]
    v = compute("volume", ring, surfaces, base_surface="DTM")
    assert v["base"] == "surface" and v["net_m3"] == pytest.approx(1600.0, rel=0.01)
    v = compute("volume", ring, surfaces)  # surface through the corners = the plane
    assert v["net_m3"] == pytest.approx(1600.0, rel=0.01)
    assert compute("area", ring, surfaces, surface="dtm")["surface_area_m2"] == pytest.approx(
        900.0 * math.sqrt(1.0125), rel=1e-6)
    with pytest.raises(ValueError, match="does not take"):
        compute("area", ring, surfaces, interval=3)
    with pytest.raises(ValueError, match="no XYZ"):
        compute("area", ring, surfaces, surface="xyz")
    with pytest.raises(ValueError, match="unknown"):
        compute("angle", ring, surfaces)
    full = compute("profile", ring[:2], surfaces, step=1.0)
    s = summary(full)
    assert s["length_m"] == 30.0 and "chainage" not in s and s["climb_m_dtm"] == pytest.approx(3.0, abs=1e-3)


def test_store_roundtrip_and_export(tmp_path):
    from topolux.vector import read_vector

    path = tmp_path / "measure" / "measurements.json"
    st = MeasurementStore(path, "EPSG:32635")
    a = st.add(Measurement("distance", [P(0, 0, 101.0), P(3, 4, 102.0)], result={"length_2d_m": 5.0}, source="3d"))
    b = st.add(Measurement("area", [P(0, 0), P(10, 0), P(10, 10)], name="field", result={"area_2d_m2": 50.0}))
    c = st.add(Measurement("point", [P(1, 1)], result={"x": X0 + 1, "z_dsm": None}))
    assert (a.id, b.id, c.id) == (1, 2, 3) and a.name == "Distance 1" and b.name == "field" and a.created
    again = MeasurementStore(path)
    assert again.crs == "EPSG:32635" and [m.id for m in again] == [1, 2, 3]
    assert again.get(1).coords[1, 2] == 102.0 and again.get(1).source == "3d"
    assert again.get(3).result == {"x": X0 + 1, "z_dsm": None}
    again.remove(2)
    assert [m.id for m in MeasurementStore(path)] == [1, 3]
    with pytest.raises(KeyError):
        again.remove(2)
    assert again.add(Measurement("profile", [P(0, 0), P(5, 5)])).id == 4
    items = list(MeasurementStore(path))
    gp = export(tmp_path / "m.gpkg", items, "EPSG:32635")
    layers = {ly.name: ly for ly in read_vector(gp)}
    assert set(layers) == {"measure_points", "measure_lines"} and layers["measure_lines"].crs == "EPSG:32635"
    line = layers["measure_lines"].features[0]
    assert line.props["name"] == "Distance 1" and line.props["length_2d_m"] == 5.0
    assert not line.has_z  # the profile has no heights, so the layer is flat
    (only3d,) = read_vector(export(tmp_path / "d.gpkg", items[:1], None))
    assert only3d.features[0].has_z and only3d.features[0].parts[0][1, 2] == 102.0
    rows = export(tmp_path / "m.csv", items, None).read_text().splitlines()
    assert rows[0].startswith("id,name,kind,x,y,") and rows[0].endswith(",wkt")
    assert "LINESTRING Z (" in rows[1] and "POINT (" in rows[2]
    gj = json.loads(export(tmp_path / "m.geojson", items, "EPSG:32635").read_text())
    assert len(gj["features"]) == 3
    if pytest.importorskip("ezdxf"):
        export(tmp_path / "m.dxf", items, None)
    with pytest.raises(ValueError, match="use one of"):
        export(tmp_path / "m.shp", items, None)
    with pytest.raises(ValueError, match="needs at least"):
        Measurement("area", [P(0, 0), P(1, 1)])
