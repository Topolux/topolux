"""Tiled raster processing gives the same result as one pass."""

import numpy as np
import pytest
from topolux.raster import tiles
from topolux.raster.dsm import build_dsm
from topolux.raster.geotiff import GeoInfo, GeoTiffWriter, read_geotiff
from topolux.raster.grid import GridSpec


def test_windows_cover_grid_once():
    seen = np.zeros((700, 900), int)
    for w in tiles.windows(700, 900, 256, halo=10):
        seen[w.core] += 1
        assert w.hr0 == max(0, w.r0 - 10) and w.hc1 == min(900, w.c1 + 10)
        halo = np.zeros((w.hr1 - w.hr0, w.hc1 - w.hc0))
        assert halo[w.inner].shape == (w.r1 - w.r0, w.c1 - w.c0)
    assert (seen == 1).all()
    assert len(list(tiles.windows(700, 900, 0))) == 1
    assert tiles.tile_size(1000) == 768


def test_writer_out_of_order_and_missing_tiles(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.normal(size=(600, 700)).astype(np.float32)
    geo = GeoInfo(100.0, 200.0, 0.5, "EPSG:32635", -9999.0)
    with GeoTiffWriter(tmp_path / "a.tif", 600, 700, 1, np.float32, geo, threads=2) as w:
        w.write(512, 512, data[512:, 512:])
        w.write(0, 256, data[:512, 256:512])
        w.write(0, 0, data[:256, :256])
    back, g = read_geotiff(tmp_path / "a.tif")
    assert g.crs == "EPSG:32635" and g.nodata == -9999.0
    np.testing.assert_array_equal(back[512:, 512:], data[512:, 512:])
    np.testing.assert_array_equal(back[:512, 256:512], data[:512, 256:512])
    np.testing.assert_array_equal(back[:256, :256], data[:256, :256])
    assert (back[256:512, :256] == -9999.0).all()
    with pytest.raises(ValueError):
        GeoTiffWriter(tmp_path / "b.tif", 10, 10, 1, np.float32, geo).write(5, 0, data[:5, :5])


def test_grid_store_roundtrip(tmp_path):
    spec = GridSpec(10.0, 50.0, 0.25, 30, 40)
    g = tiles.create_grid(tmp_path / "g.npy", spec)
    g[5:10, 5:10] = 3.0
    g.flush()
    back, s = tiles.open_grid(tmp_path / "g.npy")
    assert s == spec and np.isnan(back[0, 0]) and back[7, 7] == 3.0
    st = tiles.grid_stats(back, rows_per_block=7)
    assert st["valid"] == 25 and st["min"] == st["max"] == 3.0
    dst = GridSpec(11.0, 49.0, 0.5, 4, 4)
    np.testing.assert_array_equal(tiles.resample_window(back, spec, dst)[1:3, 1:3], 3.0)


def test_subsampler_matches_strided():
    a = np.arange(700 * 900).reshape(700, 900).astype(np.float32)
    sub = tiles.Subsampler(700, 900, max_size=100)
    for w in tiles.windows(700, 900, 256):
        sub.add(w.r0, w.c0, a[w.core])
    k = sub.step
    np.testing.assert_array_equal(sub.array, a[::k, ::k])


@pytest.mark.parametrize("reducer", ["max", "mean"])
def test_tiled_dsm_equals_one_pass(tmp_path, reducer):
    rng = np.random.default_rng(1)
    n = 60000
    xyz = np.column_stack([rng.uniform(0, 180, n), rng.uniform(0, 140, n), rng.normal(50, 3, n)])
    keep = ~((xyz[:, 0] > 40) & (xyz[:, 0] < 48) & (xyz[:, 1] > 60) & (xyz[:, 1] < 75))  # a hole to fill
    xyz = xyz[keep]
    one = build_dsm(xyz, 0.25, reducer, fill_iterations=12, bounds=(0, 0, 180, 140))
    tiled = build_dsm(xyz, 0.25, reducer, fill_iterations=12, bounds=(0, 0, 180, 140), tile=256,
                      out=lambda spec: tiles.create_grid(tmp_path / "dsm.npy", spec))
    assert one.spec == tiled.spec and one.spec.ncols > 512
    assert tiled.filled == one.filled > 0
    np.testing.assert_array_equal(np.asarray(tiled.grid), one.grid)
