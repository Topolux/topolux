"""Control points that do not fit the others: found from the marks, named in the report and the predictions."""

import numpy as np
import pytest
from synthetic import CRS, rolling_shutter_block
from topolux.core.model import ControlPoint, ControlSet
from topolux.georef.solve import check_control, georeference
from topolux.io.control import crs_from_name

LAYOUT = np.array([[560.0, 20.0, 44.0], [384.0, 108.0, 35.0], [194.0, 63.0, 16.0], [0.0, 0.0, 0.0],
                   [234.0, -47.0, 16.0], [430.0, 22.0, 35.0]])
NAMES = ["1", "2", "3", "4", "7", "8"]


def _model(surveyed, rng):
    """The points in a model frame: rotated, scaled and shifted, with a little noise."""
    a = np.radians(37.0)
    R = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    return 0.3 * surveyed @ R.T + np.array([5.0, 2.0, 1.0]) + rng.normal(0, 0.01, surveyed.shape)


def test_check_control_names_the_point_on_another_target():
    rng = np.random.default_rng(0)
    model = _model(LAYOUT, rng)
    ok = check_control(NAMES, model, LAYOUT, np.full((6, 3), 0.02))
    assert ok["agree"] and ok["suspects"] == [] and max(ok["errors"].values()) < 0.5

    wrong = model.copy()
    wrong[0] = _model(LAYOUT[5:6], rng)[0]  # point 1 marked on the target of point 8
    chk = check_control(NAMES, wrong, LAYOUT, np.full((6, 3), 0.02))
    assert chk["suspects"] == ["1"] and chk["errors"]["1"] > 100 and chk["errors"]["2"] < 0.5

    two = wrong.copy()
    two[4] += np.array([3.0, 0.0, 0.0])  # and point 7 ten metres off
    assert check_control(NAMES, two, LAYOUT)["suspects"] == ["1", "7"]

    three = two.copy()
    three[2] += np.array([0.0, 3.6, 0.0])
    chk = check_control(NAMES, three, LAYOUT)
    assert chk["agree"] is False and chk["suspects"] == []  # half of them off: no point can be named
    assert check_control(NAMES[:3], model[:3], LAYOUT[:3]) == {"n": 3}


def test_georeference_reports_the_point_that_does_not_fit():
    recon, control, _ = rolling_shutter_block()
    pts = {n: ControlPoint(n, p.xyz, p.sigma, "gcp") for n, p in control.points.items()}
    good = georeference(recon, ControlSet(CRS, pts, control.observations), CRS)
    chk = good.report["gcp_check"]
    assert chk["n"] >= 5 and chk["agree"] and chk["suspects"] == []

    bad = dict(pts)
    bad["G2"] = ControlPoint("G2", pts["G2"].xyz + np.array([12.0, -9.0, 0.0]), pts["G2"].sigma, "gcp")
    res = georeference(recon, ControlSet(CRS, bad, control.observations), CRS)
    chk = res.report["gcp_check"]
    assert chk["suspects"] == ["G2"] and 13.0 < chk["errors"]["G2"] < 17.0
    rows = {r["name"]: r for r in res.report["gcp_residuals"]}
    assert max(np.hypot(r["dx"], r["dy"]) for n, r in rows.items() if n != "G2") > 1.0  # spread over the others


@pytest.mark.parametrize("name,code", [("points_EPSG4484_PENZ.csv", "EPSG:4484"), ("gcp-epsg_32635.txt", "EPSG:32635"),
                                       ("x_EPSG:4326.csv", "EPSG:4326"), ("gcp.csv", None),
                                       ("myepsg12345678.csv", None), ("gcp_epsg9999999.csv", None)])
def test_crs_from_file_name(name, code):
    pytest.importorskip("pyproj")
    assert crs_from_name(name) == code


def test_ground_height_offset_and_fit_log(caplog):
    """Before any mark the model's ground against the surveyed heights shows a height offset of the photo GPS."""
    import logging

    recon, control, _ = rolling_shutter_block()
    pts = {n: ControlPoint(n, p.xyz, p.sigma, "cp") for n, p in control.points.items()}
    cs = ControlSet(CRS, pts, [])  # no marks yet
    with caplog.at_level(logging.INFO, logger="topolux.georef.solve"):
        res = georeference(recon, cs, CRS)
    g = res.report["control_ground"]
    assert res.method == "positions" and len(g) >= 3 and abs(np.median(list(g.values()))) < 0.5
    assert "camera positions:" in caplog.text and "model ground minus surveyed height" in caplog.text
    for im in recon.images.values():
        im.prior.h += 30.0  # photo heights 30 m too high, as with heights above sea level
    g = georeference(recon, cs, CRS).report["control_ground"]
    assert 28.0 < np.median(list(g.values())) < 32.0
