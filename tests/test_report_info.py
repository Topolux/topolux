"""Coordinate system and processing parameters in the quality report."""

from __future__ import annotations

import pytest
from topolux.core.config import Config
from topolux.report import info

pytest.importorskip("pyproj")


def rows(d):
    return dict(d["rows"])


def test_projected_system_is_described():
    d = describe = info.describe_crs("EPSG:5256")  # TUREF / TM36
    r = rows(describe)
    assert r["Name"] == "TUREF / TM36" and r["Code"] == "EPSG:5256"
    assert r["Horizontal datum"] == "Turkish National Reference Frame"
    assert r["Projection"] == "Transverse Mercator"
    assert r["Central meridian"] == "36°" and r["Scale factor at natural origin"] == "1"
    assert r["False easting"] == "500000 m" and r["Axis units"] == "metre"
    assert "Ellipsoidal heights on GRS 1980" in d["vertical"] and d["warning"] is None


def test_compound_system_names_the_vertical_datum():
    d = info.describe_crs("EPSG:32635+5773")
    assert "EGM96" in d["vertical"]
    r = rows(d)
    assert "Height transformation" in r
    # without the geoid grid PROJ falls back to a ballpark transformation; the report says so
    if "ballpark" in r["Height transformation"].lower():
        assert "geoid" in d["warning"]
    else:
        assert d["warning"] is None


def test_local_frame_and_unknown_code():
    d = info.describe_crs("LOCAL_ENU:41.0,29.0,50.0")
    assert d["kind"] == "local" and "Ellipsoidal" in d["vertical"]
    bad = info.describe_crs("EPSG:99999999")
    assert bad["warning"] and rows(bad)["Code"] == "EPSG:99999999"


def test_zone_check_finds_a_wrong_meridian():
    # photos near 36.2° E processed in TUREF / TM33 (central meridian 33°)
    w = info.zone_check("EPSG:5255", 39.9, 36.2)
    assert w and "TM33" in w and "33° E" in w and "central meridian 36° E fits" in w
    assert info.zone_check("EPSG:5256", 39.9, 36.2) is None
    # UTM: zone 35 (27° E) for photos at 36.2° E; zone 37 (39° E) fits
    w = info.zone_check("EPSG:32635", 41.0, 36.2)
    assert w and "central meridian 39° E fits" in w
    assert info.zone_check("EPSG:32637", 41.0, 36.2) is None
    assert info.zone_check("LOCAL_ENU:41,29,50", 41.0, 36.2) is None


def test_crs_section_inputs_products_and_zone_warning(tmp_path):
    cfg = Config.model_validate({"crs": {"target": "EPSG:5255"}, "control": {"file": "gcp.csv"}})
    # block centre at 39.9° N, 36.2° E in TM33 coordinates
    from topolux.georef import crs as crsmod

    centre = crsmod.transform([[39.9, 36.2, 1000.0]], "EPSG:4979", "EPSG:5255")[0]
    sec = info.crs_section(cfg, {"target_crs": "EPSG:5255"}, "EPSG:5255", {}, centre)
    assert sec["name"] == "TUREF / TM33" and sec["centre"][1] == pytest.approx(36.2, abs=1e-6)
    inputs = dict(sec["inputs"])
    assert inputs["Photo positions"].startswith("EPSG:4979") and "gcp.csv" in inputs["Control points"]
    assert "EPSG:5255" in inputs["Control points"]
    assert any("central meridian 36° E" in w for w in sec["warnings"])
    assert "follow the GCP heights" not in sec["vertical"]
    held = info.crs_section(cfg, {"target_crs": "EPSG:5255", "gcp_stats": {"n": 4}}, "EPSG:5255", {}, centre)
    assert "follow the GCP heights" in held["vertical"]
    assert any(k == "Heights" and "follow the GCP heights" in v for k, v in held["rows"])
    # not georeferenced
    none = info.crs_section(cfg, {}, None, {"scale": 1.0}, None)
    assert none["target"] is None and none["name"] == "local, in metres" and not none["warnings"]


def test_processing_parameters_from_config_and_metrics():
    cfg = Config.model_validate({"positions": {"lever_arm": [0.1, 0.0, -0.2]},
                                 "dense": {"preset": "quality"}, "adjust": {"readout_ms": 30.0}})
    metrics = {"import": {"images": 86, "cameras": 1, "with_position": 86},
               "sfm": {"engine": "colmap", "mapper": "global_mapper", "pairing": "spatial", "pairs": 1200,
                       "verified_pairs": 1150, "cameras": 1, "gpu": True},
               "dense": {"engine": "sgm", "preset": "quality", "image_size": 2400, "pairs": 250, "points": 10},
               "dsm": {"resolution_m": 0.05}, "ortho": {"resolution_m": 0.05}}
    acc = {"gcp_stats": {"n": 5}, "cp_stats": {"n": 3}}
    groups = {g["title"]: dict(g["rows"]) for g in info.processing_parameters(cfg, metrics, acc)}
    assert groups["Project"]["Photos"] == "86"
    assert groups["Camera positions"]["Lever arm x, y, z (m)"] == "0.1, 0, -0.2"
    assert groups["Control points"]["Ground control points used"] == "5"
    m = groups["Matching and alignment"]
    assert m["Mapper"] == "global_mapper" and m["Image pairs matched"] == "1200" and m["GPU"] == "yes"
    assert m["Neighbours per photo"] == "20"
    assert m["Image pairs with verified matches"] == "1150"
    assert m["One camera for all photos"] == "yes (all photos come from one camera)"
    assert groups["Georeferencing and bundle adjustment"]["Readout time (ms)"] == "30"
    d = groups["Dense matching"]
    assert d["Method"] == "sgm" and d["Preset"] == "quality" and d["Image size (px)"] == "2400"
    assert groups["Surface model (DSM)"]["Resolution (m)"] == "0.05"
    assert groups["Orthomosaic"]["True orthophoto"] == "yes"


def test_software_versions(monkeypatch):
    rows_ = dict(info.software_versions({"sfm": {"colmap": "pycolmap"}}))
    assert rows_["Topolux"] and rows_["PROJ"] and rows_["Python"]
    from topolux.sfm import locate

    if locate.pycolmap_version():
        assert rows_["COLMAP"].endswith("(pycolmap)")
    # a program: the version from its help text
    from topolux.core import proc

    class Done:
        stdout = "COLMAP 3.12.6 (Commit abc on 2025-01-01 with CUDA)\n"
        stderr = ""

    monkeypatch.setattr(locate, "installed_record", lambda: None)
    monkeypatch.setattr(proc, "run", lambda *a, **k: Done())
    assert info.colmap_version("/opt/colmap/bin/colmap") == "3.12.6"
    assert info.colmap_version(None) is None


def test_pdf_with_coordinate_system_and_parameters(tmp_path):
    pytest.importorskip("reportlab")
    from topolux.report.pdf import write_pdf

    cfg = Config.model_validate({"crs": {"target": "EPSG:5256"}})
    data = {"project": "Köy", "version": "1.16.1", "created": "2026-12-15", "warnings": [],
            "crs": info.crs_section(cfg, {"target_crs": "EPSG:5256"}, "EPSG:5256", {}, None),
            "parameters": info.processing_parameters(cfg, {"sfm": {"pairing": "spatial"}}, {}),
            "software": info.software_versions({}), "timings": {"sfm": 1.0}}
    out = write_pdf(data, tmp_path / "report.pdf")
    assert out.read_bytes()[:4] == b"%PDF"


RIG = {"enabled": True, "reference": "nadir", "frames": 6, "photos_tied": 24, "constants": "solved",
       "preset": "oblique-5x45", "photos_own_pose": 9,
       "sensors": [{"sensor": "left", "photos": 6, "angle_deg": 44.9, "rotation_deg": [-0.39, -44.89, 0.9],
                    "offset_m": [-0.076, -0.058, 0.066],
                    "spread_before": {"rotation_rms_deg": 0.05, "offset_rms": 0.04},
                    "sigma": {"rotation_deg": [0.07, 0.07, 0.03], "offset_m": [0.02, 0.045, 0.044]}}]}
MTP = [{"name": "MTP1", "views": 4, "reproj_px": 0.41, "max_px": 0.77, "x": 500010.123, "y": 4400020.5, "z": 101.25}]


def test_rig_and_tie_points_in_the_report(tmp_path):
    from topolux.report.build import render_html

    cfg = Config.model_validate({"rig": {"preset": "oblique-5x45"}})
    metrics = {"import": {"rig": {"active": True, "frames_by": "name"}},
               "dense": {"engine": "hybrid", "nadir_images": 15, "oblique_images": 24, "pairs": 40,
                         "depth_maps": 20, "points": 5}}
    groups = {g["title"]: dict(g["rows"]) for g in info.processing_parameters(cfg, metrics, {"rig": RIG})}
    r = groups["Camera rig"]
    assert r["Preset"] == "oblique-5x45" and r["Cameras"] == "2" and r["Photos with their own pose"] == "9"
    assert r["Photos of one moment by"] == "name"
    d = groups["Dense matching"]
    assert d["Method"] == "hybrid" and d["Nadir / oblique photos"] == "15 / 24" and d["Depth maps"] == "20"
    assert "Camera rig" not in {g["title"] for g in info.processing_parameters(Config(), {}, {})}
    data = {"project": "p", "version": "1", "created": "now", "metrics": {}, "warnings": [], "cameras": [],
            "system": {}, "outputs": {}, "timings": {}, "local_frame": {}, "precision": {}, "figures": {},
            "rasters": {}, "georef": {"adjusted": True, "rig": RIG, "mtp_residuals": MTP}}
    html = render_html(data)
    assert "Camera rig" in html and "9 photos outside the rig" in html and "-44.890" in html
    assert "Manual tie points" in html and "MTP1" in html and "0.41 / 0.77" in html
    pytest.importorskip("reportlab")
    from topolux.report.pdf import rig_summary, write_pdf

    assert "24 photos take their pose from the nadir camera" in rig_summary(RIG)
    out = write_pdf({"project": "p", "version": "1", "created": "now", "figures": {},
                     "georef": {"adjusted": True, "rig": RIG, "mtp_residuals": MTP}}, tmp_path / "r.pdf")
    assert out.read_bytes().startswith(b"%PDF")
