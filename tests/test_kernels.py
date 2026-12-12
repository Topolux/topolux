"""The compiled core must agree with the NumPy reference kernels."""

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy

native = pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")


def _cloud(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    xyz = rng.uniform([0, 0, 10], [50, 40, 30], (n, 3))
    xyz[::97, 2] = np.nan
    return xyz


@pytest.mark.parametrize("reducer", ["max", "min", "mean"])
def test_rasterize_numpy(reducer):
    xyz = np.array([[0.5, 9.5, 1.0], [0.6, 9.4, 3.0], [1.5, 9.5, 2.0], [-1, 5, 7.0]])
    g, c = _numpy.rasterize(xyz, 0.0, 10.0, 1.0, 2, 3, reducer)
    expect = {"max": 3.0, "min": 1.0, "mean": 2.0}[reducer]
    assert g[0, 0] == expect and g[0, 1] == 2.0 and np.isnan(g[1, 2])
    assert c[0, 0] == 2 and c.sum() == 3


@native
@pytest.mark.parametrize("reducer", ["max", "min", "mean"])
def test_rasterize_native_matches(reducer):
    from topolux import _core

    xyz = _cloud()
    a = _numpy.rasterize(xyz, 0.0, 40.0, 0.7, 58, 72, reducer)
    b = _core.rasterize(xyz, 0.0, 40.0, 0.7, 58, 72, reducer)
    np.testing.assert_array_equal(a[1], b[1])
    np.testing.assert_allclose(a[0], b[0], rtol=1e-6, equal_nan=True)


@native
def test_fill_nodata_native_matches():
    from topolux import _core

    g = np.full((60, 70), np.nan, np.float32)
    rng = np.random.default_rng(1)
    idx = rng.integers(0, g.size, 300)
    g.ravel()[idx] = rng.uniform(0, 10, 300)
    for it in (1, 3, 50):
        np.testing.assert_allclose(_numpy.fill_nodata(g, it), _core.fill_nodata(g, it), rtol=1e-5, equal_nan=True)
    assert not np.isnan(_core.fill_nodata(g, 200)).any()


@native
def test_ortho_update_native_matches():
    from synthetic import BROWN, look_down
    from topolux import _core

    rng = np.random.default_rng(2)
    image = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    dsm = (50 + rng.normal(0, 0.5, (80, 90))).astype(np.float32)
    dsm[5:9, 5:9] = np.nan
    R = look_down(0.3)
    C = np.array([20.0, 18.0, 95.0])
    t = -R @ C
    res = []
    for fn in (_numpy.ortho_update, _core.ortho_update):
        best = np.full(dsm.shape, np.inf, np.float32)
        best[:10] = 0.2
        out = np.zeros(dsm.shape + (3,), np.uint8)
        n = fn(dsm, 0.0, 40.0, 0.5, BROWN, R, t, image, best, out, 0.05)
        res.append((n, best, out))
    assert res[0][0] == res[1][0] > 100
    np.testing.assert_allclose(res[0][1], res[1][1], rtol=1e-5)
    assert np.abs(res[0][2].astype(int) - res[1][2].astype(int)).max() <= 1


def test_dispatch_switch():
    was = accel.using_native()
    accel.set_native(False)
    assert accel.backend_name() == "numpy"
    g, _ = accel.rasterize(_cloud(100), 0, 40, 5, 8, 10)
    assert g.shape == (8, 10)
    accel.set_native(was)
