"""Multispectral: band grouping, calibration, alignment and the reflectance stage end to end."""

import numpy as np
import pytest

pytest.importorskip("pyproj")

import topolux  # noqa: E402
from synthetic import CRS, E0, MS_SHIFT, N0, FakeSfm, make_ms_scene, reflectance  # noqa: E402
from topolux.core.registry import SFM_BACKENDS  # noqa: E402
from topolux.msi import align as al  # noqa: E402
from topolux.msi import radiometry as rad  # noqa: E402
from topolux.msi.bands import band_of, group_captures, pick_reference, read_xmp, split_name  # noqa: E402
from topolux.msi.indices import evaluate_index, index_bands  # noqa: E402
from topolux.raster.geotiff import read_geotiff  # noqa: E402


@pytest.fixture(scope="module")
def ms_survey(tmp_path_factory):
    root = tmp_path_factory.mktemp("ms")
    scene = make_ms_scene(root)
    FakeSfm.scene = scene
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
[multispectral]
enabled = true
indices = ["ndvi", "ndre"]
custom_indices = {{ simple_ratio = "NIR / Red" }}
[compute]
threads = 2
""")
    project = topolux.Project(root)
    ctx = project.run()
    return root, ctx


def test_names_and_xmp(ms_survey):
    root, _ = ms_survey
    f = root / "images" / "IMG_0001_4.tif"
    assert read_xmp(f)["Camera:BandName"] == "NIR" and band_of(f) == "NIR"
    assert split_name("DJI_20240101_0001_MS_RE.TIF") == ("DJI_20240101_0001", "MS_RE")
    assert band_of(root / "DJI_0001_MS_NIR.TIF", {}) == "NIR" and band_of(root / "DJI_0001_D.JPG", {}) is None
    caps = group_captures(sorted((root / "images").glob("*.tif")), root / "images")
    assert len(caps) == 9 and sorted(caps["IMG_0001"].files) == ["Green", "NIR", "Red", "RedEdge"]
    assert pick_reference(caps) == "Green" and pick_reference(caps, "nir") == "NIR"


def test_indices_are_safe():
    b = {"NIR": np.array([0.5, 0.0], np.float32), "Red": np.array([0.1, 0.0], np.float32)}
    v = evaluate_index("(NIR - Red) / (NIR + Red)", b)
    assert v[0] == pytest.approx(0.4 / 0.6) and np.isnan(v[1])
    assert index_bands("sqrt(NIR) - Red * 2") == {"NIR", "Red"}
    for bad in ("__import__('os')", "NIR.real", "[NIR]", "NIR if Red else 0"):
        with pytest.raises(ValueError):
            evaluate_index(bad, b)


def test_radiometry_model():
    dn = np.full((4, 6), 1000.0, np.float32)
    dn[0, 0] = 65535
    cal = rad.BandCalibration(black=200.0, exposure_s=0.002, gain=2.0)
    v = rad.to_value(dn, 16, cal)
    assert np.isnan(v[0, 0]) and v[1, 1] == pytest.approx(800 / 65536 / 0.004)
    cal.vignetting, cal.vig_center, cal.vig_coeffs = "multiply", (0.0, 0.0), [0.1]
    v2 = rad.to_value(dn, 16, cal)
    assert v2[0, 3] == pytest.approx(v[1, 1] * 1.3)  # r = 3 px from the centre
    panel = np.full((50, 50), 0.2, np.float32)
    k = rad.panel_factor(panel, 0.5, irradiance=2.0)
    assert rad.reflectance(panel, k, 2.0)[0, 0] == pytest.approx(0.5)


def test_phase_correlation_and_shift():
    rng = np.random.default_rng(4)
    ref = np.cumsum(np.cumsum(rng.normal(size=(200, 260)), 0), 1).astype(np.float32)
    moving = al.shift_image(ref, -2.0, 3.0) * 0.3 + 5.0  # other brightness, as another band
    dy, dx, strength = al.phase_correlate(ref, moving)
    assert (dy, dx) == pytest.approx((2.0, -3.0), abs=0.05) and strength > 10
    back = al.shift_image(moving, dy, dx)
    ok = np.isfinite(back)
    assert np.corrcoef(back[ok], ref[ok])[0, 1] > 0.999
    assert al.block_mean(np.ones((5, 7, 2), np.float32), 2).shape == (2, 3, 2)


def test_reflectance_stage(ms_survey):
    root, ctx = ms_survey
    m = ctx.metrics["reflectance"]
    assert m["bands"] == ["Green", "Red", "RedEdge", "NIR"] and m["reference_band"] == "Green"
    assert m["calibration"] == "irradiance" and m["coverage"] > 0.5
    for band, (dy, dx) in MS_SHIFT.items():  # measured offsets undo the simulated ones
        if band != "Green":
            assert m["band_offsets_px"][band] == pytest.approx([-dy, -dx], abs=0.3)
    assert ctx.metrics["import"]["multispectral"]["captures"] == 9
    arr, geo = read_geotiff(root / "out" / "reflectance" / "reflectance.tif")
    assert arr.shape[2] == 4
    rows, cols = np.nonzero(np.isfinite(arr[:, :, 0]))
    pick = np.linspace(0, len(rows) - 1, 400).astype(int)
    r, c = rows[pick], cols[pick]
    x = geo.x_left + (c + 0.5) * geo.res - E0
    y = geo.y_top - (r + 0.5) * geo.res - N0
    for i, band in enumerate(m["bands"]):
        err = arr[r, c, i] - reflectance(band, x, y)
        assert np.sqrt(np.nanmean(err ** 2)) < 0.01, band
    ndvi, _ = read_geotiff(root / "out" / "reflectance" / "ndvi.tif")
    nir, red = reflectance("NIR", x, y), reflectance("Red", x, y)
    assert np.nanmedian(np.abs(ndvi[r, c] - (nir - red) / (nir + red))) < 0.03
    assert (root / "out" / "reflectance" / "simple_ratio.tif").exists()
    assert (root / "out" / "reflectance" / "ndvi_preview.png").exists()
    assert (root / "out" / "ortho" / "orthomosaic.tif").exists()  # RGB ortho of the 8-bit reference band


def test_index_statistics_and_application_map(ms_survey, tmp_path):
    root, _ = ms_survey
    project = topolux.Project(root)
    assert {"ndvi", "ndre", "simple_ratio", "reflectance"} <= set(project.index_rasters())
    ndvi, geo = read_geotiff(root / "out" / "reflectance" / "ndvi.tif")
    ndvi = ndvi if ndvi.ndim == 2 else ndvi[:, :, 0]
    rows, cols = np.nonzero(np.isfinite(ndvi))
    r0, r1, c0, c1 = rows.min() + 4, rows.max() - 4, cols.min() + 4, cols.max() - 4
    x0, x1 = geo.x_left + c0 * geo.res, geo.x_left + (c1 + 1) * geo.res
    y1, y0 = geo.y_top - r0 * geo.res, geo.y_top - (r1 + 1) * geo.res
    store = project.vectors()
    store.add_layer("Field", "polygon")
    store.add_feature("Field", [[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    (s,) = project.vector_stats("Field", "ndvi", save=True)
    v = ndvi[r0:r1 + 1, c0:c1 + 1]
    v = v[np.isfinite(v)].astype(np.float64)
    assert s["count"] == v.size and s["mean"] == pytest.approx(v.mean(), rel=1e-6)
    assert project.vectors().layer("Field").features[0].props["ndvi_mean"] == pytest.approx(v.mean(), rel=1e-6)
    (nir,) = project.vector_stats("Field", "reflectance", band=4)  # the NIR band of the reflectance map
    assert 0.2 < nir["mean"] < 0.6
    cell = round((x1 - x0) / 4, 2)
    r = project.prescription_map("Field", "ndvi", cell=cell, zones=2, rates=[90, 60], out=tmp_path / "rx.shp")
    assert sum(z["squares"] for z in r["zones"]) == len(r["features"]) >= 9
    low, high = r["zones"]
    assert low["index_mean"] < r["breaks"][0] <= high["index_mean"] and low["rate"] == 90
    assert low["amount"] == pytest.approx(90 * low["area_m2"] / 10000)
    from topolux.vector.shapefile import read_shapefile

    (lay,) = read_shapefile(r["path"])
    assert len(lay.features) == len(r["features"]) and lay.crs == CRS
    assert {f.props["rate"] for f in lay.features} == {90.0, 60.0}
