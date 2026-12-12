"""True orthophoto: depth-buffer visibility and seam blending."""

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy
from topolux.raster.ortho import _buffer_scale

native = pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")

NADIR = np.diag([1.0, -1.0, -1.0])  # camera x = east, y = south, z = down
BROWN = np.array([100.0, 100.0, 200.0, 200.0] + [0.0] * 8)


def _box_scene():
    """100 x 100 m ground at z = 0 with a 20 m high block on x, y in [40, 60]."""
    dsm = np.zeros((100, 100), np.float32)
    dsm[40:60, 40:60] = 20.0
    return dsm


def _accumulate(fn, dsm, center, image, visibility=True, blend=0.05, best=None, wsum=None, acc=None):
    t = -NADIR @ center
    best = np.full(dsm.shape, np.inf, np.float32) if best is None else best
    wsum = np.zeros(dsm.shape, np.float32) if wsum is None else wsum
    acc = np.zeros(dsm.shape + (3,), np.float32) if acc is None else acc
    bs = _buffer_scale(dsm, center[2], BROWN[0], 1.0)
    n = fn(dsm, 0.0, 100.0, 1.0, BROWN, NADIR, t, image, best, wsum, acc, 0.0, blend, visibility, bs, 1.0)
    return n, best, wsum, acc


def _cells(x0, x1, y0, y1):
    # grid rows run north to south from y_top = 100
    return slice(100 - y1, 100 - y0), slice(x0, x1)


@pytest.mark.parametrize("backend", ["numpy", "native"])
def test_hidden_ground_is_left_out(backend):
    if backend == "native" and not accel.native_available():
        pytest.skip("compiled core not built")
    from topolux import _core

    fn = _numpy.ortho_accumulate if backend == "numpy" else _core.ortho_accumulate
    dsm = _box_scene()
    image = np.full((400, 400, 3), 128, np.uint8)
    center = np.array([0.0, 50.0, 100.0])
    # the roof edge at x = 60 hides the ground up to x = 75 from this camera
    hidden = _cells(62, 73, 46, 54)
    open_ground = _cells(5, 30, 10, 90)
    _, _, wsum, _ = _accumulate(fn, dsm, center, image, visibility=True)
    assert (wsum[hidden] == 0).all()
    assert (wsum[open_ground] > 0).all()
    assert (wsum[_cells(41, 59, 41, 59)] > 0).all()  # roof is seen
    _, _, wsum_plain, _ = _accumulate(fn, dsm, center, image, visibility=False)
    assert (wsum_plain[hidden] > 0).all()


def test_second_view_fills_hidden_ground():
    dsm = _box_scene()
    left = np.full((400, 400, 3), 50, np.uint8)
    right = np.full((400, 400, 3), 200, np.uint8)
    state = _accumulate(accel.ortho_accumulate, dsm, np.array([0.0, 50.0, 100.0]), left, blend=0.0)[1:]
    _, best, wsum, acc = _accumulate(accel.ortho_accumulate, dsm, np.array([100.0, 50.0, 100.0]), right, blend=0.0,
                                     best=state[0], wsum=state[1], acc=state[2])
    hidden_from_left = _cells(62, 73, 46, 54)
    assert (wsum[hidden_from_left] > 0).all()
    assert (acc[hidden_from_left][..., 0] / wsum[hidden_from_left] == 200).all()
    hidden_from_right = _cells(27, 38, 46, 54)
    assert (acc[hidden_from_right][..., 0] / wsum[hidden_from_right] == 50).all()


def test_blending_softens_the_seam():
    dsm = np.zeros((100, 100), np.float32)
    left = np.full((400, 400, 3), 60, np.uint8)
    right = np.full((400, 400, 3), 180, np.uint8)
    out = {}
    for blend in (0.0, 0.03):
        best = np.full(dsm.shape, np.inf, np.float32)
        wsum = np.zeros(dsm.shape, np.float32)
        acc = np.zeros(dsm.shape + (3,), np.float32)
        for c, img in ((np.array([30.0, 50.0, 100.0]), left), (np.array([70.0, 50.0, 100.0]), right)):
            _accumulate(accel.ortho_accumulate, dsm, c, img, blend=blend, best=best, wsum=wsum, acc=acc)
        out[blend] = acc[..., 0] / wsum
    hard, soft = out[0.0], out[0.03]
    assert set(np.unique(np.round(hard))) <= {60.0, 180.0}
    assert np.abs(np.diff(hard, axis=1)).max() == pytest.approx(120, abs=1e-3)
    assert np.abs(np.diff(soft, axis=1)).max() < 40
    # far from the seam each side keeps its own image
    assert soft[50, 2] == pytest.approx(60, abs=1.5) and soft[50, 97] == pytest.approx(180, abs=1.5)


@native
@pytest.mark.parametrize("blend", [0.0, 0.05])
def test_native_matches_numpy(blend):
    from synthetic import BROWN as CAM
    from synthetic import look_down
    from topolux import _core

    rng = np.random.default_rng(3)
    image = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    dsm = (50 + rng.normal(0, 0.5, (80, 90))).astype(np.float32)
    dsm[30:45, 30:45] += 12.0
    dsm[5:9, 5:9] = np.nan
    R = look_down(0.3)
    C = np.array([20.0, 18.0, 95.0])
    t = -R @ C
    res = []
    for fn in (_numpy.ortho_accumulate, _core.ortho_accumulate):
        best = np.full(dsm.shape, np.inf, np.float32)
        best[:10] = 0.2
        wsum = np.where(np.isfinite(best), 1.0, 0.0).astype(np.float32)
        acc = np.zeros(dsm.shape + (3,), np.float32)
        acc[:10] = 30.0
        n = fn(dsm, 0.0, 40.0, 0.5, CAM, R, t, image, best, wsum, acc, 0.02, blend, True, 1.5, 1.0)
        res.append((n, best, wsum, acc))
    assert abs(res[0][0] - res[1][0]) <= 2 and res[0][0] > 100
    np.testing.assert_allclose(res[0][1], res[1][1], rtol=1e-5)
    np.testing.assert_allclose(res[0][2], res[1][2], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(res[0][3], res[1][3], rtol=1e-3, atol=0.05 * 255)


@native
def test_float_images_match_and_skip_nan():
    """Float images (reflectance): the compiled and NumPy kernels agree, NaN pixels are not used."""
    from topolux import _core

    dsm = _box_scene()
    rng = np.random.default_rng(3)
    image = rng.uniform(0, 0.6, (400, 400, 2)).astype(np.float32)
    image[:, :180] = np.nan  # western part masked: ground west of x = 30
    center = np.array([50.0, 50.0, 100.0])
    out = []
    for fn in (_numpy.ortho_accumulate, _core.ortho_accumulate_f32):
        acc = np.zeros(dsm.shape + (2,), np.float32)
        n, best, wsum, acc = _accumulate(fn, dsm, center, image, acc=acc)
        out.append((n, wsum, acc))
    (n0, w0, a0), (n1, w1, a1) = out
    assert n0 == n1 and np.array_equal(w0 > 0, w1 > 0)
    assert np.allclose(a0, a1, atol=1e-4)
    assert (w0[:, :28] == 0).all() and (w0[:30, 32:95] > 0).all()
    np.testing.assert_allclose(accel.ortho_accumulate(dsm, 0.0, 100.0, 1.0, BROWN, NADIR, -NADIR @ center, image,
                                                      np.full(dsm.shape, np.inf, np.float32),
                                                      np.zeros(dsm.shape, np.float32),
                                                      np.zeros(dsm.shape + (2,), np.float32), edge_margin=0.0,
                                                      buffer_scale=_buffer_scale(dsm, 100.0, BROWN[0], 1.0)), n0)
