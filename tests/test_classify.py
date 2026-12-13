"""Point cloud classification: features, components, rules and the stage in the pipeline."""

import numpy as np
import pytest
from topolux.classify import ClassifyParams, classify_points
from topolux.classify.features import voxel_features
from topolux.classify.labels import label


def test_label_components():
    m = np.zeros((9, 12), bool)
    m[1:4, 1:4] = True  # square
    m[6, 0:12] = True  # line
    m[4, 4] = True  # touches the square diagonally (8-connected)
    m[0, 10] = True  # single cell
    lab, n = label(m)
    assert n == 3
    assert lab[1, 1] == lab[4, 4] != lab[6, 5] != lab[0, 10]
    assert (lab > 0).sum() == m.sum()
    spiral = np.zeros((40, 40), bool)  # long snake: many propagation rounds
    for i in range(0, 40, 4):
        spiral[i, :] = True
        spiral[i:i + 4, 39 if (i // 4) % 2 == 0 else 0] = True
    assert label(spiral)[1] == 1


def test_shape_features():
    rng = np.random.default_rng(0)
    plane = np.c_[rng.uniform(0, 10, 4000), rng.uniform(0, 10, 4000), np.zeros(4000)]
    wall = np.c_[rng.uniform(0, 10, 4000), np.full(4000, 30.0), rng.uniform(0, 10, 4000)]
    blob = rng.normal([50, 50, 5], 0.6, (4000, 3))
    f = voxel_features(np.vstack([plane, wall, blob]), 0.5)
    assert np.median(f.planarity[:4000]) > 0.7 and np.median(f.verticality[:4000]) < 0.05
    assert np.median(f.verticality[4000:8000]) > 0.95
    assert np.median(f.scattering[8000:]) > 0.3


def synthetic_cloud(rng):
    """Sloping terrain with a building, trees, bushes, a car and noise; returns xyz, rgb, true classes."""

    def terrain(x, y):
        return 100.0 + 0.03 * x + 0.02 * y

    parts = []

    def add(xyz, colour, cls):
        rgb = np.clip(np.asarray(colour) + rng.normal(0, 8, (len(xyz), 3)), 0, 255)
        parts.append((xyz, rgb, np.full(len(xyz), cls)))

    d = 16  # points per m2
    x, y = rng.uniform(0, 60, 60 * 60 * d), rng.uniform(0, 60, 60 * 60 * d)
    keep = ~((x > 10) & (x < 25) & (y > 10) & (y < 22))  # under the building
    x, y = x[keep], y[keep]
    add(np.c_[x, y, terrain(x, y) + rng.normal(0, 0.03, len(x))], (150, 120, 90), 2)
    # building 15 x 12 m, flat roof 7 m above ground, walls
    bx, by = rng.uniform(10, 25, 15 * 12 * d), rng.uniform(10, 22, 15 * 12 * d)
    base = terrain(17.5, 16.0)
    add(np.c_[bx, by, np.full(len(bx), base + 7.0) + rng.normal(0, 0.03, len(bx))], (120, 120, 130), 6)
    t = rng.uniform(0, 54, 54 * 7 * 4)
    zw = rng.uniform(0.6, 7.0, len(t))
    wx = np.where(t < 15, 10 + t, np.where(t < 27, 25.0, np.where(t < 42, 25 - (t - 27), 10.0)))
    wy = np.where(t < 15, 10.0, np.where(t < 27, 10 + (t - 15), np.where(t < 42, 22.0, 22 - (t - 42))))
    add(np.c_[wx, wy, base + zw], (200, 190, 180), 6)
    # trees: crowns 3-8 m above ground
    for cx, cy in ((40, 40), (48, 15), (35, 52)):
        n = 3000
        v = rng.normal(0, 1, (n, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        r = 2.5 * rng.uniform(0.5, 1.0, n) ** (1 / 3)
        p = np.c_[cx + v[:, 0] * r, cy + v[:, 1] * r, terrain(cx, cy) + 5.5 + v[:, 2] * r]
        add(p, (60, 120, 50), 5)
    # bushes 0.1-0.45 m and hedge 0.6-1.8 m
    n = 2500
    hx, hy = rng.uniform(30, 45, n), rng.uniform(25, 27, n)
    add(np.c_[hx, hy, terrain(hx, hy) + rng.uniform(0.6, 1.8, n)], (70, 140, 60), 4)
    hx, hy = rng.uniform(3, 8, n), rng.uniform(40, 50, n)
    add(np.c_[hx, hy, terrain(hx, hy) + rng.uniform(0.35, 0.45, n)], (90, 160, 70), 3)
    # car 4 x 2 x 1.5 m, grey
    n = 1200
    cx, cy = rng.uniform(50, 54, n), rng.uniform(50, 52, n)
    add(np.c_[cx, cy, terrain(cx, cy) + 1.5 + rng.normal(0, 0.02, n)], (90, 90, 100), 1)
    # noise far below ground and isolated points in the air
    nx, ny = rng.uniform(0, 60, 30), rng.uniform(0, 60, 30)
    add(np.c_[nx, ny, terrain(nx, ny) - rng.uniform(2, 6, 30)], (128, 128, 128), 7)
    xyz = np.vstack([q[0] for q in parts])
    rgb = np.vstack([q[1] for q in parts]).astype(np.uint8)
    truth = np.concatenate([q[2] for q in parts])
    return xyz, rgb, truth, terrain(xyz[:, 0], xyz[:, 1])


def test_classify_rules():
    xyz, rgb, truth, ground_z = synthetic_cloud(np.random.default_rng(3))
    cls = classify_points(xyz, rgb, ground_z, ClassifyParams())
    for k, need in ((2, 0.98), (6, 0.9), (5, 0.9), (4, 0.85), (3, 0.85), (7, 1.0)):
        got = (cls[truth == k] == k).mean()
        assert got >= need, (k, got)
    # nothing from the trees or bushes is called a building, and the car is not vegetation or building
    assert (cls[np.isin(truth, (3, 4, 5))] == 6).mean() < 0.01
    assert (cls[truth == 1] == 1).mean() > 0.9


def test_classify_without_colour():
    xyz, _, truth, ground_z = synthetic_cloud(np.random.default_rng(4))
    cls = classify_points(xyz, None, ground_z)
    assert (cls[truth == 6] == 6).mean() > 0.9 and (cls[truth == 5] == 5).mean() > 0.8


def test_empty_cloud():
    assert len(classify_points(np.zeros((0, 3)), None, np.zeros(0))) == 0


def test_classify_stage(tmp_path):
    pytest.importorskip("pyproj")
    import topolux
    from synthetic import CRS, FakeSfm, make_scene
    from topolux.core.registry import SFM_BACKENDS
    from topolux.io.pointcloud import read_las

    FakeSfm.scene = make_scene(tmp_path)
    SFM_BACKENDS.register("fake")(FakeSfm)
    (tmp_path / "topolux.toml").write_text(f"""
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
[ortho]
enabled = false
[compute]
threads = 2
""")
    ctx = topolux.Project(tmp_path).run()
    m = ctx.metrics["classify"]
    assert m["points"] > 1000 and m["fractions"]["ground"] > 0.8
    xyz, _, cls = read_las(tmp_path / "out" / "classify" / "cloud_classified.las", with_classification=True)
    assert len(xyz) == m["points"] and set(np.unique(cls)) <= {1, 2, 3, 4, 5, 6, 7}
    assert (tmp_path / "out" / "classify" / "classes_preview.png").exists()


def test_native_matches_numpy():
    from topolux import accel
    from topolux.accel import _numpy

    if not accel.native_available():
        pytest.skip("compiled core not built")
    rng = np.random.default_rng(5)
    xyz = np.vstack([rng.uniform(0, 8, (3000, 3)) * [1, 1, 0.05], rng.normal(20, 1, (800, 3))])
    vals = rng.uniform(-1, 1, len(xyz))
    accel.set_native(True)
    a = voxel_features(xyz, 0.5, vals)
    accel.set_native(False)
    try:
        b = voxel_features(xyz, 0.5, vals)
    finally:
        accel.set_native(True)
    assert _numpy is not None
    assert np.array_equal(a.count, b.count)
    for name in ("linearity", "planarity", "scattering", "mean_values"):
        assert np.allclose(getattr(a, name), getattr(b, name), atol=1e-6), name
    thin = b.scattering < 0.3  # the normal of a blob is not defined
    assert np.allclose(a.verticality[thin], b.verticality[thin], atol=1e-4)
    assert np.allclose(np.abs(np.sum(a.normal[thin] * b.normal[thin], 1)), 1, atol=1e-4)
