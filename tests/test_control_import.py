"""Reading control point files with other column names, orders and separators; checks before a run."""

import numpy as np
import pytest
from topolux.io.control import ColumnsError, guess_columns, read_control, read_points_csv


def _write(path, text, encoding="utf-8"):
    path.write_bytes(text.encode(encoding))
    return path


def test_label_longitude_latitude_elevation_with_projected_values(tmp_path):
    # the header says degrees but the values are metres of a projected system
    f = _write(tmp_path / "p.csv", "\ufeffLabel,Longitude,Latitude,Elevation\r\n"
                                   "1,412345.6712,4567890.125,45.3168\r\n"
                                   "2,412390.5,4567921.25,47.5\r\n")
    info = {}
    pts = read_points_csv(f, info=info)
    assert list(pts) == ["1", "2"]
    assert np.allclose(pts["1"].xyz, [412345.6712, 4567890.125, 45.3168])
    assert not info["geographic"] and info["warnings"]
    cs = read_control(f, crs="EPSG:32633")
    assert cs.crs == "EPSG:32633" and len(cs.points) == 2


def test_degrees_become_lat_lon_height(tmp_path):
    f = _write(tmp_path / "p.csv", "id;Long;Lat;H\nA;29,0123;41,0567;55,2\nB;29,0130;41,0570;56,0\n")
    info = {}
    pts = read_points_csv(f, info=info)
    assert info["geographic"]
    assert np.allclose(pts["A"].xyz, [41.0567, 29.0123, 55.2])
    cs = read_control(f)
    assert cs.crs == "EPSG:4326"


@pytest.mark.parametrize("sep", [",", ";", "\t", " "])
def test_separators_and_aliases(tmp_path, sep):
    rows = [["GCP", "Easting", "Northing", "Height"], ["g1", "500000.0", "4500000.0", "12.5"],
            ["g2", "500010.0", "4500010.0", "13.0"]]
    f = _write(tmp_path / "p.csv", "\n".join(sep.join(r) for r in rows) + "\n")
    pts = read_points_csv(f)
    assert np.allclose(pts["g2"].xyz, [500010.0, 4500010.0, 13.0])


def test_headerless_and_windows_encoding(tmp_path):
    f = _write(tmp_path / "p.txt", "Köşe1 500000 4500000 10\nKöşe2 500005 4500003 11\n", "cp1254")
    pts = read_points_csv(f)
    assert set(pts) == {"Köşe1", "Köşe2"}
    f = _write(tmp_path / "r.txt", "Réf1;500000;4500000;10\n", "cp1252")
    assert set(read_points_csv(f)) == {"Réf1"}
    f = _write(tmp_path / "q.txt", "500000,4500000,10\n500005,4500003,11\n")
    pts = read_points_csv(f)
    assert list(pts) == ["1", "2"]


def test_unknown_columns_name_what_was_found(tmp_path):
    f = _write(tmp_path / "p.csv", "naam,oost,noord,hoogte\nP1,500000,4500000,10\n")
    with pytest.raises(ColumnsError) as e:
        read_points_csv(f)
    msg = str(e.value)
    assert "naam, oost, noord, hoogte" in msg and "easting" in msg
    assert e.value.header == ["naam", "oost", "noord", "hoogte"]
    pts = read_points_csv(f, columns=["name", "x", "y", "z"])
    assert np.allclose(pts["P1"].xyz, [500000, 4500000, 10])


def test_guess_columns():
    assert guess_columns(["Point ID", "X [m]", "Y [m]", "Z [m]", "Type"]) == ["name", "x", "y", "z", "role"]


def test_columns_setting_is_checked():
    from pydantic import ValidationError
    from topolux.core.config import ControlSection

    assert ControlSection(columns=["name", "x", "y", "z"]).columns == ["name", "x", "y", "z"]
    with pytest.raises(ValidationError):
        ControlSection(columns=["name", "east", "y", "z"])


def test_duplicate_names_are_an_error(tmp_path):
    f = _write(tmp_path / "p.csv", "name,x,y,z\nA,1,2,3\nA,4,5,6\n")
    with pytest.raises(ValueError, match="twice"):
        read_points_csv(f)


def test_run_stops_before_any_stage_on_a_bad_control_file(tmp_path):
    import topolux
    from topolux.core.pipeline import InputError

    (tmp_path / "images").mkdir()
    _write(tmp_path / "gcp.csv", "naam,oost,noord,hoogte\nP1,500000,4500000,10\n")
    (tmp_path / "topolux.toml").write_text('[project]\nimages = "images"\nworkdir = "out"\n'
                                           '[control]\nfile = "gcp.csv"\n'
                                           '[positions]\nsource = "file"\nfile = "missing.csv"\n')
    project = topolux.Project(tmp_path)
    problems = project.check_inputs()
    assert any("control" in p and "naam" in p for p in problems)
    assert any("missing.csv" in p for p in problems)
    with pytest.raises(InputError):
        project.run()
    assert not (tmp_path / "out" / "manifest.json").exists()


def test_new_settings_keep_earlier_results_up_to_date(tmp_path):
    from topolux.core.config import Config

    cfg = Config()
    assert "from_model" not in cfg.section("sfm")
    assert "columns" not in cfg.section("control")
    cfg.sfm.from_model = tmp_path
    cfg.control.columns = ["name", "x", "y", "z"]
    assert "from_model" in cfg.section("sfm") and "columns" in cfg.section("control")
