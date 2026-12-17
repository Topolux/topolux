"""Viewing large data: the point octree, simplified meshes, view settings and the GPU renderer."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _ground(n, seed=1, size=200.0):
    """A gently sloping surface with colours, in projected coordinates."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0, size, n), rng.uniform(0, size, n)
    z = 0.05 * x + 2.0 * np.sin(y / 20.0)
    xyz = np.column_stack([x + 500_000.0, y + 4_400_000.0, z + 1000.0])
    rgb = rng.integers(0, 255, (n, 3)).astype(np.uint8)
    return xyz, rgb


def _same_points(a, b):
    from topolux import accel

    c = a.mean(axis=0)
    d, idx = accel.nearest_distances(a - c, b - c, 0.05, 1.0)
    return float(np.max(d)), len(np.unique(idx))


def _all_points(cloud):
    xyz = [cloud.read_absolute(k) for k in range(len(cloud.nodes))]
    return np.concatenate(xyz)


@pytest.mark.parametrize("tiled", [False, True])
def test_octree_keeps_every_point(tmp_path, tiled):
    from topolux.core import memory
    from topolux.io.cloudsource import PointSource
    from topolux.view import pointlod

    xyz, rgb = _ground(300_000)
    src = PointSource.from_arrays(xyz, rgb)
    if tiled:
        with memory.limit(20 * 1024 * 1024):
            cloud = pointlod.build_from_source(src, tmp_path / "o.lod")
    else:
        cloud = pointlod.build_from_source(src, tmp_path / "o.lod")
    assert len(cloud) == len(xyz) and cloud.has_rgb
    got = _all_points(cloud)
    assert len(got) == len(xyz)
    d, unique = _same_points(xyz, got)
    assert d < 1e-3 and unique == len(xyz)
    lo, hi = cloud.bounds
    assert np.all(lo <= xyz.min(axis=0) + 1e-3) and np.all(hi >= xyz.max(axis=0) - 1e-3)


def test_select_and_pick(tmp_path):
    from topolux.io.cloudsource import PointSource
    from topolux.view import pointlod

    xyz, rgb = _ground(400_000, seed=2)
    cloud = pointlod.build_from_source(PointSource.from_arrays(xyz, rgb), tmp_path / "o.lod", leaf_points=20_000)
    assert cloud.depth >= 1
    # looking straight down from 300 m above the middle
    mid = xyz.mean(axis=0)
    eye = mid + [0, 0, 300.0]
    rot = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])  # right, down, forward
    nodes = cloud.select(eye, rot, 800.0, 1280, 960, budget=50_000, min_spacing_px=1.5)
    shown = sum(int(cloud.nodes["count"][k]) for k in nodes)
    assert nodes and shown <= 50_000
    more = cloud.select(eye, rot, 800.0, 1280, 960, budget=400_000, min_spacing_px=0.1)
    assert sum(int(cloud.nodes["count"][k]) for k in more) > shown
    # a ray down through the middle finds a point of the full cloud near the surface below it
    p = cloud.pick(eye, [0, 0, -1.0], tolerance=0.002)
    assert p is not None
    d = np.linalg.norm(xyz - p, axis=1)
    assert d.min() < 1e-3
    assert np.hypot(*(p[:2] - mid[:2])) < 1.0
    assert cloud.pick(eye, [0, 0, 1.0], tolerance=0.002) is None  # looking up: nothing


def test_cache_reused_and_rebuilt_when_the_file_changes(tmp_path):
    from topolux.io.pointcloud import write_ply
    from topolux.view import pointlod

    xyz, rgb = _ground(20_000, seed=3)
    path = tmp_path / "dense.ply"
    write_ply(path, xyz, rgb)
    assert pointlod.cached(path) is None
    cloud = pointlod.open_or_build(path)
    assert len(cloud) == len(xyz)
    assert pointlod.cache_dir(path).parent.name == ".topolux-view"
    again = pointlod.cached(path)
    assert again is not None and len(again) == len(xyz)
    write_ply(path, xyz[:1000], rgb[:1000])
    os.utime(path, ns=(path.stat().st_atime_ns, path.stat().st_mtime_ns + 10_000_000))
    assert pointlod.cached(path) is None
    new = pointlod.open_or_build(path)  # the earlier octree is still open
    assert len(new) == 1000 and len(pointlod.cached(path)) == 1000
    assert len(list(pointlod.cache_dir(path).iterdir())) <= 2
    pointlod.clear_cache(path)  # with an octree open on Windows its files go later, but it is no longer found
    assert pointlod.cached(path) is None
    for c in (cloud, again, new):
        c.close()
    pointlod.clear_cache(path)
    assert not pointlod.cache_dir(path).exists()


def test_las_classes_carried(tmp_path):
    from topolux.io.cloudsource import Buckets, PointSource
    from topolux.io.pointcloud import write_las
    from topolux.view import pointlod

    xyz, rgb = _ground(30_000, seed=4)
    cls = np.where(xyz[:, 2] > np.median(xyz[:, 2]), 6, 2).astype(np.uint8)
    off = xyz.min(axis=0)
    path = tmp_path / "c.las"
    write_las(path, xyz - off, rgb, offset=off, classification=cls)
    src = PointSource.open(path)
    assert src.classes is not None
    b = Buckets(src, lambda p: (p[:, 0] > np.median(xyz[:, 0])).astype(np.int64), 2, with_classes=True)
    pts, col, got = b.get([1], with_classes=True)
    assert len(pts) == len(got) and set(np.unique(got)) <= {2, 6}
    b.close()
    cloud = pointlod.open_or_build(path)
    assert cloud.has_classes
    allcls = np.concatenate([cloud.read(k)[2] for k in range(len(cloud.nodes))])
    assert np.bincount(allcls, minlength=7)[[2, 6]].tolist() == np.bincount(cls, minlength=7)[[2, 6]].tolist()


def _grid_mesh(n=200, textured=True):
    from topolux.draw3d import MeshIndex

    xs, ys = np.meshgrid(np.linspace(0, 100, n), np.linspace(0, 100, n))
    V = np.column_stack([xs.ravel(), ys.ravel(), np.sin(xs.ravel() / 10.0)])
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[:-1, 1:].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel()
    F = np.concatenate([np.column_stack([a, b, d]), np.column_stack([a, d, c])])
    kw = {}
    if textured:
        uv = (V[F][:, :, :2] / 100.0).astype(np.float32)
        img = np.zeros((64, 64, 3), np.uint8)
        img[:32] = (255, 0, 0)
        kw = {"uv": uv, "page": np.zeros(len(F), np.int32), "pages": [img]}
    return MeshIndex(V, F, (500_000.0, 4_400_000.0, 1000.0), **kw)


def test_mesh_simplified_within_the_budget():
    from topolux.view.meshlod import MeshLevels, simplify

    mesh = _grid_mesh()
    assert simplify(mesh, mesh.n_faces) is mesh
    small = simplify(mesh, 10_000)
    assert 1000 < small.n_faces <= 11_500
    assert small.uv is not None and len(small.uv) == small.n_faces and len(small.page) == small.n_faces
    assert np.allclose(small.offset, mesh.offset)
    lo, hi = small.vertices.min(axis=0), small.vertices.max(axis=0)
    assert np.all(lo >= mesh.vertices.min(axis=0) - 1e-9) and np.all(hi <= mesh.vertices.max(axis=0) + 1e-9)
    levels = MeshLevels(mesh)
    assert levels.at_most(10**9) is mesh
    assert levels.at_most(9000) is levels.at_most(8500)  # nearby budgets share one level


def test_view_options(monkeypatch):
    from topolux.view.options import MESH_FACES, MOVING_POINTS, POINT_BUDGET, ViewOptions

    o = ViewOptions()
    assert o.renderer == "auto" and o.detail == "balanced" and o.lod and o.texture
    assert o.points("gpu") == POINT_BUDGET["gpu"] and o.points("cpu", moving=True) == MOVING_POINTS["cpu"]
    assert o.faces("cpu") == MESH_FACES["cpu"]
    assert o.shading("gpu") and not o.shading("cpu")
    o2 = ViewOptions.from_dict({"renderer": "cpu", "point_size": "40", "lod": "false", "detail": "x", "junk": 1})
    assert o2.renderer == "cpu" and o2.point_size == 10 and o2.lod is False and o2.detail == "balanced"
    assert ViewOptions.from_dict(o2.to_dict()) == o2
    assert ViewOptions(point_budget=123).points("gpu") == 123
    monkeypatch.setenv("TOPOLUX_RENDERER", "cpu")
    assert ViewOptions(renderer="gpu").wanted_renderer() == "cpu"


@pytest.fixture
def qapp(tmp_path_factory):
    qt = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("qsettings")))
    app = qt.QApplication.instance() or qt.QApplication([])
    from topolux.gui import i18n, theme

    i18n.set_language("en")
    theme.apply(app, "dark")
    yield app
    i18n.set_language("en")


def test_viewer_preview_then_levels_of_detail(qapp, tmp_path):
    from PySide6.QtCore import QCoreApplication
    from topolux.gui.viewer3d import ViewerPage
    from topolux.io.pointcloud import write_ply

    xyz, rgb = _ground(60_000, seed=5)
    path = tmp_path / "dense.ply"
    write_ply(path, xyz, rgb)
    page = ViewerPage()
    page.resize(640, 480)
    page.show()
    page.sources = [("dense", "Dense cloud", path)]
    page._load(0)
    assert page.lod is None and page._building is not None  # a thinned first look while levels are made
    import time

    end = time.time() + 60
    while page.lod is None and time.time() < end:
        QCoreApplication.processEvents()
        time.sleep(0.02)
    assert page.lod is not None and len(page.lod) == len(xyz)
    view = page.view
    view._render()
    assert view.renderer_used in ("cpu", "gpu") and 0 < view.shown <= len(xyz)
    p = view.pick(view.width() / 2, view.height() / 2)
    assert p is not None
    d = np.linalg.norm(xyz - (p + page._center), axis=1)
    assert d.min() < 1e-3  # picked on a point of the full cloud
    # the next time the octree is ready at once
    page2 = ViewerPage()
    page2.sources = [("dense", "Dense cloud", path)]
    page2._load(0)
    assert page2.lod is not None and page2._building is None


def test_draw_page_simplifies_large_meshes(qapp):
    from topolux.draw3d import Viewpoint
    from topolux.gui.draw_page import MeshCanvas
    from topolux.view.options import ViewOptions

    mesh = _grid_mesh(300)
    c = MeshCanvas()
    c.resize(400, 300)
    c.opts = ViewOptions(renderer="cpu", mesh_faces=20_000)
    c.set_index(mesh)
    c.view = Viewpoint.fit(mesh)
    c._render()
    assert c.renderer_used == "cpu" and c.shown <= 23_000 and c.image is not None
    c.opts = ViewOptions(renderer="cpu", lod=False)
    c._render()
    assert c.shown == mesh.n_faces


def _gl():
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from topolux.view import gl

    if os.environ.get("QT_QPA_PLATFORM") in ("offscreen", "minimal"):
        pytest.skip("OpenGL needs a display (run under xvfb with QT_QPA_PLATFORM=xcb)")
    if not gl.probe().get("ok"):
        pytest.skip("no OpenGL 3.3 here")
    return gl


def test_gpu_matches_the_processor_on_a_mesh(qapp):
    gl = _gl()
    from topolux.draw3d import Viewpoint, render_view

    mesh = _grid_mesh(60)
    view = Viewpoint.fit(mesh, pitch=89.0)
    w, h = 320, 240
    cpu, _, _ = render_view(mesh, view, w, h)
    img = gl.shared().render_mesh(mesh, view.center - mesh.offset, view.rotation(), view.focal(h), w, h)
    img = img.convertToFormat(img.Format.Format_RGB888)
    gpu = np.frombuffer(img.constBits(), np.uint8).reshape(h, img.bytesPerLine())[:, : 3 * w].reshape(h, w, 3)
    same = np.mean(np.abs(gpu.astype(int) - cpu.astype(int)).max(axis=2) < 40)
    assert same > 0.9
    from topolux.gui.draw_page import MeshCanvas
    from topolux.view.options import ViewOptions

    c = MeshCanvas()
    c.resize(w, h)
    c.opts = ViewOptions(renderer="gpu")
    c.set_index(mesh)
    c.view = view
    c._render()
    assert c.renderer_used == "gpu" and c.shown == mesh.n_faces and c.image is not None


def test_gpu_points(qapp, tmp_path):
    gl = _gl()
    from topolux.io.cloudsource import PointSource
    from topolux.view import pointlod

    xyz, _ = _ground(50_000, seed=6)
    rgb = np.tile(np.array([[250, 0, 0]], np.uint8), (len(xyz), 1))
    cloud = pointlod.build_from_source(PointSource.from_arrays(xyz, rgb), tmp_path / "o.lod")
    mid = xyz.mean(axis=0)
    eye = mid + [0, 0, 300.0] - cloud.center
    rot = np.array([[1.0, 0, 0], [0, -1.0, 0], [0, 0, -1.0]])
    nodes = cloud.select(eye + cloud.center, rot, 300.0, 320, 240, 1_000_000)
    img = gl.shared().render_points(cloud, nodes, eye, rot, 300.0, 320, 240)
    assert img.pixelColor(160, 120).red() > 200


def test_the_graphics_check_runs_in_the_installed_application(monkeypatch, tmp_path):
    """An installed bundle has no Python interpreter: the check starts the application itself with a flag,
    and the answer comes back in a file (a window application has no console output)."""
    import sys

    from topolux.view import gl

    out = str(tmp_path / "probe.txt")
    cmd = gl.probe_command(out)
    assert cmd[:2] == [sys.executable, "-c"] and repr(out) in cmd[2]
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    assert gl.probe_command(out) == [sys.executable, gl.PROBE_FLAG, out]
    seen = []
    monkeypatch.setattr(gl, "_probe_main", lambda path=None: seen.append(path))
    from topolux.gui import main

    assert main([gl.PROBE_FLAG, out]) == 0 and seen == [out]


def test_the_graphics_check_reads_its_answer_from_the_file(monkeypatch, tmp_path):
    from topolux.core import proc
    from topolux.view import gl

    def fake_run(cmd, **kw):
        out = cmd[-1] if cmd[1] == gl.PROBE_FLAG else cmd[2].split("_probe_main(")[1].rstrip(")").strip("'\"")
        from pathlib import Path

        Path(out).write_text('TOPOLUX_GL {"ok": true, "renderer": "test card", "version": "4.6"}')

        class R:
            stdout, stderr = "", ""
        return R()

    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.setattr(gl, "_PROBE", None)
    monkeypatch.setattr(proc, "run", fake_run)
    assert gl.probe() == {"ok": True, "renderer": "test card", "version": "4.6"}
    monkeypatch.setattr(gl, "_PROBE", None)
