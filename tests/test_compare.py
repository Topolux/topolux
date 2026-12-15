"""Distances between point clouds: nearest point (C2C) and M3C2."""

from __future__ import annotations

import json

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy
from topolux.core import memory
from topolux.io.pointcloud import write_las, write_ply
from topolux.measure.compare import CompareSettings, compare, open_cloud

E, N, H = 500_000.0, 4_400_000.0, 1_000.0


def _surface(step=0.1, size=12.0, jitter=0.0, seed=0, lift=None):
    rng = np.random.default_rng(seed)
    g = np.mgrid[0:size:step, 0:size:step].reshape(2, -1).T
    g = g + rng.uniform(-jitter, jitter, g.shape)
    z = H + rng.normal(0, 0.004, len(g))
    if lift is not None:
        z = z + lift(g)
    return np.c_[g + [E, N], z]


def _write_pair(tmp_path, cloud, ref):
    write_las(tmp_path / "ref.las", ref - [E, N, 0], None, offset=(E, N, 0))
    off = np.array([E, N, H])
    write_ply(tmp_path / "cloud.ply", (cloud - off).astype(np.float32), None,
              comments=[f"offset {E} {N} {H}", "crs EPSG:32635"])
    return tmp_path / "cloud.ply", tmp_path / "ref.las"


def test_kernels_match_numpy():
    rng = np.random.default_rng(3)
    ref = rng.random((3000, 3))
    q = rng.random((200, 3)) * 1.6 - 0.3
    for max_d in (np.inf, 0.05):
        d, i = accel.nearest_distances(ref, q, 0.05, max_d)
        d2, i2 = _numpy.nearest_distances(ref, q, 0.05, max_d)
        assert np.array_equal(np.isnan(d), np.isnan(d2))
        assert np.allclose(d[np.isfinite(d)], d2[np.isfinite(d2)])
        assert np.array_equal(i, i2)
    n, c = accel.normals_at(ref, q, 0.2)
    n2, c2 = _numpy.normals_at(ref, q, 0.2)
    assert np.array_equal(c, c2)
    ok = c >= 3
    assert np.allclose(np.abs((n[ok] * n2[ok]).sum(axis=1)), 1.0)
    cc, m, s = accel.cylinder_stats(ref, q, n, 0.1, 0.3)
    cc2, m2, s2 = _numpy.cylinder_stats(ref, q, n, 0.1, 0.3)
    assert np.array_equal(cc, cc2)
    assert np.allclose(m, m2, equal_nan=True) and np.allclose(s, s2, equal_nan=True)


def test_nearest_with_no_reference():
    d, i = accel.nearest_distances(np.zeros((0, 3)), np.zeros((2, 3)), 0.1)
    assert np.isnan(d).all() and (i == -1).all()


def test_c2c_finds_a_raised_area(tmp_path):
    ref = _surface()
    cloud = _surface(jitter=0.02, seed=1, lift=lambda g: np.where((g[:, 0] > 4) & (g[:, 0] < 8), 0.25, 0.0))
    c, r = _write_pair(tmp_path, cloud, ref)
    s = compare(c, r, tmp_path / "c2c", CompareSettings(method="c2c", max_distance=1.0))
    assert s["count"] == len(cloud) and s["without_value"] == 0
    assert 0.2 < s["p95"] < 0.27 and s["median"] < 0.05
    out = open_cloud(tmp_path / "c2c" / "c2c.ply")
    xyz = out.source.load()[0] + out.shift
    assert np.allclose(np.sort(xyz[:, 0]), np.sort(cloud[:, 0]), atol=1e-3)
    assert json.loads((tmp_path / "c2c" / "summary.json").read_text())["method"] == "c2c"


def test_m3c2_is_signed_and_tells_noise_from_change(tmp_path):
    ref = _surface()
    lowered = _surface(jitter=0.02, seed=1, lift=lambda g: np.full(len(g), -0.2))
    c, r = _write_pair(tmp_path, lowered, ref)
    s = compare(c, r, tmp_path / "down", CompareSettings(method="m3c2", max_distance=1.0))
    assert abs(s["median"] + 0.2) < 0.01
    assert s["significant_share"] > 0.95
    same = _surface(jitter=0.02, seed=2)
    c, r = _write_pair(tmp_path, same, ref)
    s = compare(c, r, tmp_path / "same", CompareSettings(method="m3c2", max_distance=1.0))
    assert abs(s["median"]) < 0.005
    assert s["significant_share"] < 0.2


@pytest.mark.parametrize("method", ["c2c", "m3c2"])
def test_same_result_with_a_small_budget(tmp_path, method):
    ref = _surface(size=20.0)
    cloud = _surface(size=20.0, jitter=0.02, seed=1, lift=lambda g: 0.01 * g[:, 0])
    c, r = _write_pair(tmp_path, cloud, ref)
    st = CompareSettings(method=method, max_distance=0.5)
    a = compare(c, r, tmp_path / "big", st)
    with memory.limit(4 * 2**20):
        b = compare(c, r, tmp_path / "small", st)
    assert a["count"] == b["count"]
    assert a["mean"] == pytest.approx(b["mean"], abs=1e-9)
    ra = open_cloud(tmp_path / "big" / f"{method}.ply").source.load()[0]
    rb = open_cloud(tmp_path / "small" / f"{method}.ply").source.load()[0]
    assert np.allclose(ra[np.lexsort(ra.T)], rb[np.lexsort(rb.T)])


def test_refuses_clouds_that_do_not_match(tmp_path):
    ref = _surface()
    c, r = _write_pair(tmp_path, ref + [1000.0, 0, 0], ref)
    with pytest.raises(ValueError, match="do not overlap"):
        compare(c, r, tmp_path / "x")
    write_ply(tmp_path / "other.ply", (ref - [E, N, H]).astype(np.float32), None,
              comments=[f"offset {E} {N} {H}", "crs EPSG:5256"])
    with pytest.raises(ValueError, match="coordinate systems"):
        compare(c, tmp_path / "other.ply", tmp_path / "y")


def test_cli(tmp_path, capsys):
    from topolux.cli import main

    c, r = _write_pair(tmp_path, _surface(jitter=0.02, seed=1), _surface())
    assert main(["compare", str(r), "--cloud", str(c), "--method", "m3c2", "--max-distance", "1",
                 "--out", str(tmp_path / "o")]) == 0
    assert "M3C2" in capsys.readouterr().out
    assert (tmp_path / "o" / "m3c2.ply").exists()
