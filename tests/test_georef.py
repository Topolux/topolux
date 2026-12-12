import numpy as np
import pytest
from topolux.core.camera import project
from topolux.core.model import qvec_to_rotmat
from topolux.georef import crs as crsmod
from topolux.georef.helmert import ransac_similarity, umeyama
from topolux.georef.triangulate import triangulate


def _sim_data(n=40, seed=0):
    rng = np.random.default_rng(seed)
    src = rng.uniform(-10, 10, (n, 3))
    R = qvec_to_rotmat(rng.normal(size=4))
    s, t = 3.7, np.array([100.0, -20, 5])
    return src, s * src @ R.T + t, (s, R, t)


def test_umeyama_exact():
    src, dst, (s, R, t) = _sim_data()
    sim = umeyama(src, dst)
    assert sim.s == pytest.approx(s) and np.allclose(sim.R, R) and np.allclose(sim.t, t)
    np.testing.assert_allclose(sim.apply(src), dst, atol=1e-9)


def test_ransac_rejects_outliers():
    src, dst, (s, R, t) = _sim_data(60, 1)
    dst = dst + np.random.default_rng(2).normal(0, 0.02, dst.shape)
    dst[:8] += 25.0
    sim, inl = ransac_similarity(src, dst, 0.2, 300)
    assert not inl[:8].any() and inl[8:].all()
    assert sim.s == pytest.approx(s, rel=1e-3)


def test_triangulate_two_views():
    b = np.array([500, 500, 320, 240, 0.05, 0, 0, 0, 0, 0, 0, 0], float)
    X = np.array([1.0, 2.0, 30.0])
    views, uvs = [], []
    for c in ([0, 0, 0], [5, 0, 0], [0, 5, 1]):
        R = np.eye(3)
        t = -R @ np.array(c, float)
        uv, _ = project(X[None], R, t, b)
        views.append((b, R, t))
        uvs.append(uv[0])
    Xh, errs = triangulate(views, uvs)
    np.testing.assert_allclose(Xh, X, atol=1e-6)
    assert max(errs) < 1e-4


def test_geodetic_ecef_roundtrip():
    llh = np.array([[41.0, 29.0, 100.0], [-33.9, 151.2, 5.0]])
    back = crsmod.ecef_to_geodetic(crsmod.geodetic_to_ecef(llh[:, 0], llh[:, 1], llh[:, 2]))
    np.testing.assert_allclose(back, llh, atol=1e-7)


def test_local_enu_without_pyproj():
    crs = crsmod.local_enu_crs(41.0, 29.0, 100.0)
    enu = crsmod.transform(np.array([[41.0, 29.0, 100.0], [41.001, 29.0, 110.0]]), "EPSG:4979", crs)
    assert np.allclose(enu[0], 0, atol=1e-6) and enu[1, 1] == pytest.approx(111.0, rel=0.01)
    assert enu[1, 2] == pytest.approx(10.0, abs=0.01)


def test_utm_choice():
    pytest.importorskip("pyproj")
    assert crsmod.choose_target_crs(None, 41.0, 29.0) == "EPSG:32635"
    utm = crsmod.transform(np.array([[41.0, 29.0, 50.0]]), "EPSG:4979", "EPSG:32635")
    assert utm[0, 0] == pytest.approx(668_208, abs=5)
