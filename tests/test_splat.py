"""Gaussian splatting: undistorted views, initial Gaussians, the PLY layout and the stage with a fake trainer."""

import numpy as np
import pytest
from topolux.core.model import Camera, ImageRecord, Pose, Reconstruction
from topolux.splat.engines import SplatError
from topolux.splat.gaussians import Gaussians, init_from_points, point_spacing, read_ply, write_ply
from topolux.splat.views import AUTO_LONG_SIDE, MIN_LONG_SIDE, ViewSet, iter_views, plan_views, remap, undistort_maps


def test_undistorted_view_is_pinhole(tmp_path):
    from PIL import Image

    brown = np.array([300.0, 300.0, 160.0, 120.0, -0.12, 0.03, 0.001, -0.0005, 0, 0, 0, 0])
    w, h = 320, 240
    # image of a smooth pattern in normalized camera coordinates seen through the distorting lens
    u, v = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    from topolux.core.camera import pixel_to_normalized

    xn = pixel_to_normalized(np.stack([u.ravel(), v.ravel()], 1), brown)

    def pattern(x):
        return 127 + 100 * np.sin(6 * x[:, 0]) * np.cos(5 * x[:, 1])

    img = np.repeat(pattern(xn).reshape(h, w, 1), 3, 2).astype(np.uint8)
    Image.fromarray(img).save(tmp_path / "a.png")
    cam = Camera(1, "OPENCV", w, h, brown[:8])
    recon = Reconstruction(cameras={1: cam}, images={1: ImageRecord(1, "a.png", "a.png", camera_id=1)},
                           poses={1: Pose(np.eye(3), np.zeros(3))})
    (view,) = iter_views(recon, tmp_path, scale=0.5)
    assert view.image.shape == (120, 160, 3) and view.mask.mean() > 0.9
    # a pinhole camera with K (pixel centres at integers) sees the same pattern
    jj, ii = np.meshgrid(np.arange(160), np.arange(120))
    K = view.K
    x = np.stack([(jj.ravel() - K[0, 2]) / K[0, 0], (ii.ravel() - K[1, 2]) / K[1, 1]], 1)
    ok = view.mask.ravel()
    err = view.image[..., 0].ravel().astype(float)[ok] - pattern(x)[ok]
    assert np.sqrt(np.mean(err ** 2)) < 4.0


def test_remap_identity():
    img = np.random.default_rng(0).integers(0, 255, (20, 30, 3)).astype(np.uint8)
    u, v = np.meshgrid(np.arange(30) + 0.5, np.arange(20) + 0.5)
    out, mask = remap(img, u, v)
    assert np.array_equal(out[:-1, :-1], img[:-1, :-1]) and mask[:-1, :-1].all()
    su, sv, K = undistort_maps(np.array([100.0, 100, 15, 10, 0, 0, 0, 0, 0, 0, 0, 0]), 30, 20, 1.0)
    assert np.allclose(su, u) and np.allclose(K[:2, 2], [14.5, 9.5])


def test_initial_gaussians_and_ply(tmp_path):
    rng = np.random.default_rng(1)
    xyz = np.c_[rng.uniform(0, 10, 4000), rng.uniform(0, 10, 4000), rng.normal(0, 0.01, 4000)]
    rgb = rng.integers(0, 255, (4000, 3))
    sp = point_spacing(xyz)
    assert 0.1 < np.median(sp) < 0.25  # 40 points per m2: about 0.16 m apart
    g = init_from_points(xyz, rgb, sh_degree=2, max_points=3000)
    assert len(g) == 3000 and g.shN.shape == (3000, 8, 3) and g.sh_degree == 2
    g.shN = rng.normal(0, 0.1, g.shN.shape)
    path = write_ply(tmp_path / "s.ply", g)
    head = path.read_bytes()[:2000].split(b"end_header")[0].decode()
    for name in ("f_dc_0", "f_rest_23", "opacity", "scale_2", "rot_3"):
        assert f"property float {name}" in head
    back = read_ply(path)
    for f in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        assert np.allclose(getattr(back, f), getattr(g, f), atol=1e-5), f
    # the reference layout: f_rest holds all coefficients of red, then green, then blue
    raw = np.frombuffer(path.read_bytes()[len(head) + len("end_header\n"):], "<f4").reshape(3000, -1)
    assert raw[0, 9 + 8] == pytest.approx(g.shN[0, 0, 1], abs=1e-6)


class FakeTrainer:
    """Moves each Gaussian a little and returns them; records what it was given."""

    name = "fake_splat"
    seen = {}
    out_of_memory = 0  # runs left that fail as if the GPU ran out of memory
    tries = []

    def train(self, views, init, opt, progress=None):
        shapes = [v.image.shape for v in views]
        FakeTrainer.tries.append((len(shapes), shapes[0], opt.max_gaussians))
        if FakeTrainer.out_of_memory > 0:
            FakeTrainer.out_of_memory -= 1
            raise SplatError("the GPU ran out of memory")
        FakeTrainer.seen = {"views": len(views), "shape": views[0].image.shape, "opt": opt}
        if progress:
            progress(1.0, "done")
        return Gaussians(init.means + 0.01, init.scales, init.quats, init.opacities, init.sh0, init.shN)


def test_splat_stage(tmp_path):
    pytest.importorskip("pyproj")
    import topolux
    from synthetic import CRS, FakeSfm, make_scene
    from topolux.core.registry import SFM_BACKENDS, SPLAT_BACKENDS

    FakeSfm.scene = make_scene(tmp_path)
    SFM_BACKENDS.register("fake")(FakeSfm)
    SPLAT_BACKENDS.register("fake_splat")(FakeTrainer)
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
[dsm]
resolution = 0.5
[ortho]
enabled = false
[splat]
enabled = true
backend = "fake_splat"
image_scale = 0.5
max_images = 4
sh_degree = 1
[compute]
threads = 2
""")
    ctx = topolux.Project(tmp_path).run()
    m = ctx.metrics["splat"]
    assert m["views"] == 4 and FakeTrainer.seen["shape"] == (120, 160, 3)
    assert FakeTrainer.seen["opt"].scene_scale > 10 and m["gaussians"] == m["initial_points"]
    g = read_ply(tmp_path / "out" / "splat" / "splats.ply")
    assert len(g) == m["gaussians"] and g.sh_degree == 1
    assert (tmp_path / "out" / "splat" / "frame.json").exists()
    # the GPU runs out of memory once: the step trains again on smaller views with fewer Gaussians
    FakeTrainer.out_of_memory, FakeTrainer.tries = 1, []
    ctx = topolux.Project(tmp_path).run(force=("splat",))
    (n1, shape1, cap1), (n2, shape2, cap2) = FakeTrainer.tries
    assert n1 == n2 == 4 and shape1 == (120, 160, 3) and shape2[0] < 120 and shape2[1] < 160
    assert cap1 == 0 and cap2 >= m["initial_points"]
    assert ctx.metrics["splat"]["image_size"] == [shape2[1], shape2[0]]
    # it gives up after the retries, with the trainer's message
    FakeTrainer.out_of_memory, FakeTrainer.tries = 9, []
    with pytest.raises(Exception, match="ran out of memory"):
        topolux.Project(tmp_path).run(force=("splat",))
    assert len(FakeTrainer.tries) == 3


def _wide_recon(n=50, w=8192, h=5460):
    cam = Camera(1, "OPENCV", w, h, [7000.0, 7000.0, w / 2, h / 2, 0, 0, 0, 0])
    recon = Reconstruction(cameras={1: cam})
    for k in range(1, n + 1):
        recon.images[k] = ImageRecord(k, f"i{k}.jpg", f"i{k}.jpg", 1, w, h)
        recon.poses[k] = Pose(np.eye(3), np.array([k, 0.0, 0.0]))
    return recon


def test_view_plan_fits_the_memory_budget():
    recon = _wide_recon()
    p = plan_views(recon)  # automatic: long side about 1600 px, every image
    assert max(p.size) == AUTO_LONG_SIDE and len(p.ids) == 50 and "automatic" in p.reason
    assert p.nbytes == 50 * p.size[0] * p.size[1] * 4
    p = plan_views(recon, 0.5)  # the setting
    assert p.size == (4096, 2730) and p.reason == "splat.image_scale"
    # a budget that holds half the views: the scale goes down, every image stays
    full = plan_views(recon).nbytes
    p = plan_views(recon, budget=full // 2)
    assert len(p.ids) == 50 and p.nbytes <= full // 2 and max(p.size) >= MIN_LONG_SIDE
    # a tiny budget: the smallest scale, then fewer images spread over the block
    p = plan_views(recon, budget=full // 20)
    assert max(p.size) == MIN_LONG_SIDE and 1 <= len(p.ids) < 50 and p.nbytes <= full // 20
    assert p.ids[0] == 1 and p.ids[-1] == 50 and "image count" in p.reason
    p = plan_views(recon, max_images=10)
    assert len(p.ids) == 10 and p.total == 50
    assert "10 of 50 images" in p.describe()


def test_view_set_reads_lazily(tmp_path):
    from PIL import Image

    recon = _wide_recon(3, 64, 48)
    for k in range(1, 4):
        Image.fromarray(np.full((48, 64, 3), k * 40, np.uint8)).save(tmp_path / f"i{k}.jpg")
    vs = ViewSet(recon, tmp_path, plan_views(recon, 0.5))
    assert len(vs) == 3 and vs[2].image.shape == (24, 32, 3)
    assert [int(v.image[12, 16, 0]) // 40 for v in vs] == [1, 2, 3]


def test_gsplat_reports_missing_dependencies():
    from topolux.splat.engines import available

    ok, why = available()
    assert isinstance(ok, bool) and why
