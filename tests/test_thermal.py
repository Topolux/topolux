"""Thermal: FLIR radiometric JPEG reading, temperature model and the thermal stage end to end."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("pyproj")

import topolux  # noqa: E402
from synthetic import (  # noqa: E402
    CRS,
    E0,
    N0,
    THERMAL_PARAMS,
    FakeSfm,
    make_thermal_scene,
    surface_temperature,
    write_flir_jpeg,
)
from topolux.core.config import Config  # noqa: E402
from topolux.core.registry import SFM_BACKENDS  # noqa: E402
from topolux.raster.geotiff import read_geotiff  # noqa: E402
from topolux.thermal import flir  # noqa: E402
from topolux.thermal.images import ThermalOptions, read_temperature  # noqa: E402


def test_planck_round_trip():
    p = flir.FlirParams(**THERMAL_PARAMS)
    t = np.array([-20.0, 0.0, 25.0, 60.0, 150.0])
    assert flir.raw_to_celsius(flir.celsius_to_raw(t, p), p) == pytest.approx(t, abs=1e-3)
    # a black body seen through no atmosphere follows the plain inverse Planck function
    q = flir.FlirParams(emissivity=1.0, distance=0.0, humidity=0.0)
    raw = q.R1 / (q.R2 * (np.exp(q.B / (30.0 + 273.15)) - q.F)) - q.O
    assert float(flir.raw_to_celsius(np.array([raw]), q)[0]) == pytest.approx(30.0, abs=1e-3)


def test_flir_jpeg_read(tmp_path):
    p = flir.FlirParams(**THERMAL_PARAMS)
    t = np.linspace(10, 45, 64 * 48).reshape(48, 64)
    raw = np.round(flir.celsius_to_raw(t, p))
    path = tmp_path / "IR_0001.jpg"
    write_flir_jpeg(path, raw, p, model="Test R")
    got_raw, got = flir.read_flir(path)
    assert np.array_equal(got_raw, raw.astype(np.uint16))
    assert got.model == "Test R" and got.emissivity == pytest.approx(0.95)
    assert got.reflected_c == pytest.approx(18.0, abs=1e-3) and got.humidity == pytest.approx(0.6)
    temp, info = read_temperature(path)
    assert info["source"] == "flir"
    assert np.abs(temp - t).max() < 0.05  # rounding the raw values
    # with a lower emissivity, more of the signal is reflected (18 C): surfaces above it are warmer
    e85, _ = read_temperature(path, ThermalOptions(emissivity=0.85))
    assert np.all(e85[t > 19] > temp[t > 19]) and np.all(e85[t < 17] < temp[t < 17])
    with Image.open(path) as im:
        assert im.size == (64, 48)


def test_not_radiometric(tmp_path):
    path = tmp_path / "plain.jpg"
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(path)
    with pytest.raises(flir.NotRadiometric):
        flir.read_flir(path)


def test_tiff_temperatures(tmp_path):
    ck = np.full((4, 5), 29815, np.uint16)  # 25 deg C in centikelvin
    ck[0, 0] = 0
    Image.fromarray(ck).save(tmp_path / "a.tif")
    t, info = read_temperature(tmp_path / "a.tif")
    assert info["scale"] == 0.01 and np.isnan(t[0, 0]) and t[1, 1] == pytest.approx(25.0, abs=1e-4)
    Image.fromarray(np.full((4, 5), 31.5, np.float32)).save(tmp_path / "b.tif")
    assert read_temperature(tmp_path / "b.tif")[0][2, 2] == pytest.approx(31.5)
    t, _ = read_temperature(tmp_path / "a.tif", ThermalOptions(tiff_scale=0.1, tiff_offset=-100))
    assert np.isnan(t[1, 1])  # 2881.5 C is outside the plausible range


def test_config_rules():
    with pytest.raises(ValueError, match="cannot both"):
        Config.model_validate({"multispectral": {"enabled": True}, "thermal": {"enabled": True}})
    with pytest.raises(ValueError, match="emissivity"):
        Config.model_validate({"thermal": {"emissivity": 1.4}})


@pytest.fixture(scope="module")
def thermal_survey(tmp_path_factory):
    root = tmp_path_factory.mktemp("thermal")
    FakeSfm.scene = make_thermal_scene(root)
    SFM_BACKENDS.register("fake")(FakeSfm)
    (root / "topolux.toml").write_text(f"""
[project]
images = "images"
workdir = "out"
[crs]
target = "{CRS}"
[positions]
source = "file"
file = "positions.csv"
[sfm]
backend = "fake"
[dense]
# the synthetic textures are smooth and periodic, which no stereo matcher handles;
# these tests check the stages after dense matching on the exact tie points
backend = "sparse"
[dsm]
resolution = 0.5
fill_iterations = 8
[ortho]
resolution = 0.25
image_scale = 1.0
[thermal]
enabled = true
[compute]
threads = 2
""")
    ctx = topolux.Project(root).run()
    return root, ctx


def test_thermal_stage(thermal_survey):
    root, ctx = thermal_survey
    m = ctx.metrics["thermal"]
    assert m["images_used"] == 9 and m["coverage"] > 0.5
    assert m["conversion"]["source"] == "flir" and m["conversion"]["emissivity"] == pytest.approx(0.95)
    lo, hi = ctx.metrics["import"]["thermal_stretch_c"]
    assert 15 < lo < 25 < hi < 40
    out = root / "out" / "thermal"
    arr, geo = read_geotiff(out / "temperature.tif")
    rows, cols = np.nonzero(np.isfinite(arr))
    pick = np.linspace(0, len(rows) - 1, 400).astype(int)
    r, c = rows[pick], cols[pick]
    x = geo.x_left + (c + 0.5) * geo.res - E0
    y = geo.y_top - (r + 0.5) * geo.res - N0
    err = arr[r, c] - surface_temperature(x, y)
    assert np.sqrt(np.mean(err ** 2)) < 0.3
    assert (out / "temperature_preview.png").exists()
    sfm_copy = root / "out" / "import" / "sfm_images" / "IR_0001.jpg"
    with Image.open(sfm_copy) as im:
        assert im.mode == "L" and im.size == (320, 240)
