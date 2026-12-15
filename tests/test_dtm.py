"""Ground filter (SMRF), morphology kernels and DTM."""

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy
from topolux.io.pointcloud import read_las, write_las
from topolux.raster.dtm import build_dtm, smrf
from topolux.raster.grid import GridSpec, sample_bilinear


def terrain(x, y):
    return 0.08 * x + 3 * np.sin(y / 30)


@pytest.fixture(scope="module")
def town():
    rng = np.random.default_rng(0)
    n = 200_000
    x, y = rng.uniform(0, 200, n), rng.uniform(0, 200, n)
    z = terrain(x, y) + rng.normal(0, 0.03, n)
    obj = np.zeros(n, bool)
    for bx, by, w, h in [(30, 40, 15, 8), (100, 100, 25, 12), (150, 30, 10, 5), (60, 150, 30, 6)]:
        m = (abs(x - bx) < w / 2) & (abs(y - by) < w / 2)
        z[m] = terrain(bx, by) + h + 0.02 * (x[m] - bx)  # slightly pitched roofs
        obj |= m
    for _ in range(40):  # trees
        cx, cy = rng.uniform(0, 200, 2)
        r = rng.uniform(2, 4)
        d = np.hypot(x - cx, y - cy)
        m = (d < r) & ~obj
        z[m] += (r - d[m]) * 2 + 2
        obj |= m
    return np.c_[x, y, z], obj


@pytest.mark.parametrize("radius", [1, 4, 11])
@pytest.mark.parametrize("take_max", [False, True])
def test_minmax_filter_matches_brute_force(radius, take_max):
    g = np.random.default_rng(radius).random((37, 53)).astype(np.float32)
    out = accel.minmax_filter(g, radius, take_max)
    ref = np.empty_like(g)
    red = np.max if take_max else np.min
    for r in range(g.shape[0]):
        for c in range(g.shape[1]):
            ref[r, c] = red(g[max(0, r - radius): r + radius + 1, max(0, c - radius): c + radius + 1])
    np.testing.assert_array_equal(out, ref)
    np.testing.assert_array_equal(_numpy.minmax_filter(g, radius, take_max), ref)


def test_smrf_separates_objects(town):
    xyz, obj = town
    res = smrf(xyz)
    assert res.ground[~obj].mean() > 0.99
    assert res.ground[obj].mean() < 0.01


def test_dtm_follows_terrain_under_buildings(town):
    xyz, _ = town
    spec = GridSpec.from_bounds(0, 0, 200, 200, 0.5)
    dtm, _ = build_dtm(xyz, spec)
    xs, ys = spec.cell_centers()
    X, Y = np.meshgrid(xs, ys)
    err = np.abs(dtm - terrain(X, Y))
    assert np.nanmedian(err) < 0.05
    assert np.nanpercentile(err, 99) < 0.8


def test_low_outliers_do_not_pin_terrain(town):
    xyz, _ = town
    bad = xyz[:50].copy()
    bad[:, 2] -= 30.0
    res = smrf(np.vstack([xyz, bad]))
    zt = sample_bilinear(res.surface, res.spec, bad[:, 0], bad[:, 1])
    assert np.nanmedian(np.abs(zt - terrain(bad[:, 0], bad[:, 1]))) < 0.3
    assert not res.ground[-50:].any()


def test_las_classification_roundtrip(tmp_path):
    xyz = np.random.default_rng(1).random((100, 3)) * 10
    cls = np.where(np.arange(100) % 3 == 0, 2, 1)
    write_las(tmp_path / "c.las", xyz, None, offset=(500000.0, 4500000.0, 0.0), classification=cls)
    back, _, c = read_las(tmp_path / "c.las", with_classification=True)
    np.testing.assert_array_equal(c, cls)
    np.testing.assert_allclose(back - [500000.0, 4500000.0, 0.0], xyz, atol=1e-3)


def test_dtm_in_bands_matches_one_piece(town, monkeypatch, tmp_path):
    """A fine grid is filled band by band (into a grid on disk): the same result as one band."""
    from topolux.raster import grid as gridmod
    from topolux.raster import tiles

    xyz, _ = town
    spec = GridSpec.from_bounds(0, 0, 200, 200, 0.5)
    whole, _ = build_dtm(xyz, spec)
    monkeypatch.setattr(gridmod, "BAND_CELLS", 3 * spec.ncols + 7)  # bands of 3 rows
    cover = np.full((spec.nrows, spec.ncols), 1.0, np.float32)
    cover[:20] = np.nan
    banded, _ = build_dtm(xyz, spec, coverage=cover, out=tiles.create_grid(tmp_path / "dtm.npy", spec))
    np.testing.assert_allclose(np.asarray(banded)[20:], whole[20:], atol=1e-5, equal_nan=True)
    assert np.isnan(np.asarray(banded)[:20]).all()
