"""LAZ and COPC point clouds: octree twin, round trips, and a check with another reader (laspy)."""

import struct

import numpy as np
import pytest
from topolux import accel
from topolux.accel import _numpy
from topolux.io.laz import octree, read_laz, write_copc, write_laz

native = pytest.mark.skipif(not accel.native_available(), reason="compiled core not built")


def _cloud(n=60000, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(0, 400, (n, 2))
    z = 10 * np.sin(xy[:, 0] / 50) + rng.normal(0, 0.1, n)
    xyz = np.column_stack([xy, z])
    xyz[::50] = xyz[0]  # repeated points end at the deepest level
    rgb = rng.integers(0, 256, (n, 3)).astype(np.uint8)
    cls = rng.integers(1, 7, n).astype(np.uint8)
    return xyz, rgb, cls


@native
@pytest.mark.parametrize("depth", [0, 3, 6])
def test_octree_levels_native_matches_numpy(depth):
    from topolux import _core

    rng = np.random.default_rng(depth)
    g = 128 << depth
    cells = (rng.normal(0.5, 0.15, (50000, 3)) * g).clip(0, g - 1).astype(np.int32)
    cells[::7] = cells[3]
    a = np.asarray(_core.octree_levels(cells, depth))
    b = _numpy.octree_levels(cells, depth)
    assert np.array_equal(a, b)


def test_octree_levels_rules():
    cells = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 0], [255, 255, 255]], np.int32)
    # depth 1: level 0 cells are cells >> 1; the second point shares the first one's level 0 cell
    lev = _numpy.octree_levels(cells, 1)
    assert lev.tolist() == [0, 1, 1, 1, 0]
    with pytest.raises(ValueError):
        _numpy.octree_levels(cells, 15)


def test_octree_nodes_hold_their_points():
    xyz, _, _ = _cloud(20000)
    center, half, depth, order, keys = octree(xyz, max_points_per_leaf=2000)
    assert depth >= 1
    p = xyz[order]
    size = 2 * half / 2.0 ** keys[:, 0]
    lo = center - half + keys[:, 1:] * size[:, None]
    assert np.all(p >= lo - 1e-9) and np.all(p <= lo + size[:, None] + 1e-9)


def test_laz_round_trip(tmp_path):
    xyz, rgb, cls = _cloud()
    off = (500000.0, 4500000.0, 100.0)
    write_laz(tmp_path / "c.laz", xyz, rgb, off, classification=cls)
    got, grgb, gcls = read_laz(tmp_path / "c.laz", with_classification=True)
    assert np.abs(got - (xyz + off)).max() <= 0.0005 + 1e-9
    assert np.array_equal(grgb, rgb) and np.array_equal(gcls, cls)


def test_copc_round_trip_and_layout(tmp_path):
    xyz, rgb, cls = _cloud()
    off = (500000.0, 4500000.0, 100.0)
    info = write_copc(tmp_path / "c.copc.laz", xyz, rgb, off, classification=cls, max_points_per_leaf=5000)
    assert info["points"] == len(xyz) and info["nodes"] > 1
    raw = (tmp_path / "c.copc.laz").read_bytes()
    assert raw[:4] == b"LASF" and raw[24:26] == bytes([1, 4]) and raw[104] == 7 | 0x80
    # the COPC info record is the first record after the 375-byte header
    assert raw[377:381] == b"copc" and struct.unpack_from("<H", raw, 393)[0] == 1
    got, grgb, gcls = read_laz(tmp_path / "c.copc.laz", with_classification=True)
    key = np.lexsort(np.vstack([gcls, np.rint(got / 0.001).T.astype(np.int64)]))
    ref = np.lexsort(np.vstack([cls, np.rint((xyz + off) / 0.001).T.astype(np.int64)]))
    assert np.abs(got[key] - (xyz + off)[ref]).max() <= 0.0005 + 1e-9
    assert np.array_equal(gcls[key], cls[ref])


def test_copc_opens_in_laspy(tmp_path):
    laspy = pytest.importorskip("laspy")
    pytest.importorskip("pyproj")
    xyz, rgb, cls = _cloud()
    off = (500000.0, 4500000.0, 100.0)
    path = tmp_path / "c.copc.laz"
    write_copc(path, xyz, rgb, off, classification=cls, crs="EPSG:32635", max_points_per_leaf=5000)
    with laspy.CopcReader.open(str(path)) as r:
        assert r.header.point_count == len(xyz)
        assert r.header.parse_crs().to_epsg() == 32635
        assert len(r.query()) == len(xyz)
        assert 0 < len(r.query(level=0)) < len(xyz)
        b = laspy.copc.Bounds(mins=np.array([500100.0, 4500100.0]), maxs=np.array([500200.0, 4500200.0]))
        q = r.query(b)
        inside = (q.x >= 500100) & (q.x <= 500200) & (q.y >= 4500100) & (q.y <= 4500200)
        expect = (xyz[:, 0] >= 100) & (xyz[:, 0] <= 200) & (xyz[:, 1] >= 100) & (xyz[:, 1] <= 200)
        assert abs(int(inside.sum()) - int(expect.sum())) <= 2  # points on the edge round to the mm
    las = laspy.read(str(path))
    assert len(las.points) == len(xyz) and np.array_equal(np.bincount(las.classification), np.bincount(cls))


def test_empty_copc(tmp_path):
    info = write_copc(tmp_path / "e.copc.laz", np.zeros((0, 3)))
    assert info["points"] == 0
    got, _ = read_laz(tmp_path / "e.copc.laz")
    assert len(got) == 0
