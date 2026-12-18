"""Dense presets, view selection, GPU jobs and the COLMAP dense workspace."""

from __future__ import annotations

import numpy as np
import pytest
from topolux.core.config import DenseSection
from topolux.core.model import Camera, Frame, ImageRecord, Pose, Reconstruction
from topolux.dense.base import DenseInput
from topolux.dense.engines import ColmapDense
from topolux.dense.plan import (
    PRESETS,
    estimate_minutes,
    gpu_index,
    make_plan,
    map_files,
    prepare_workspace,
    read_stereo_cfg,
    select_views,
    visible_points,
    worker_memory_mb,
    write_stereo_cfg,
)
from topolux.georef.helmert import Similarity
from topolux.io.pointcloud import write_ply
from topolux.sfm.colmap import StepProgress


def block(nx=12, ny=6, spacing=(16.4, 16.5), npts=3000, seed=1, side=(5472, 3648)):
    """A nadir block at 55 m (1.5 cm GSD, 82 x 55 m footprint): 80 % forward, 70 % side overlap
    with images 16.4 m apart along strips and 16.5 m across."""
    rng = np.random.default_rng(seed)
    w, h = side
    cam = Camera(1, "PINHOLE", w, h, [3650.0, 3650.0, w / 2, h / 2])
    rec = Reconstruction(cameras={1: cam}, frame=Frame("EPSG:32635", (0.0, 0.0, 0.0)))
    sx, sy = spacing
    pts = np.column_stack([rng.uniform(0, (nx - 1) * sx, npts), rng.uniform(0, (ny - 1) * sy, npts),
                           rng.normal(0, 0.3, npts)])
    rec.point_ids = np.arange(npts, dtype=np.int64)
    rec.points = pts
    R = np.diag([1.0, -1.0, -1.0])  # looking down
    k = 0
    for j in range(ny):
        for i in range(nx):
            k += 1
            c = np.array([i * sx, j * sy, 55.0])
            rec.images[k] = ImageRecord(k, f"IMG_{k:04d}.JPG", f"IMG_{k:04d}.JPG", 1, w, h)
            rec.poses[k] = Pose(R, -R @ c)
    return rec


def test_presets_scale_the_image_size():
    rec = block()
    assert make_plan(DenseSection(preset="quality"), rec).max_image_size == 2400
    assert make_plan(DenseSection(preset="balanced"), rec).max_image_size == 1824
    fast = make_plan(DenseSection(preset="fast"), rec)
    assert fast.max_image_size == 1368 and not fast.geom_consistency and fast.window_step == 2
    assert DenseSection().preset == "balanced"


def test_keys_set_in_the_config_win():
    rec = block()
    p = make_plan(DenseSection(preset="fast", max_image_size=2000, geom_consistency=True, max_sources=12), rec)
    assert (p.max_image_size, p.geom_consistency, p.max_sources, p.size_from) == (2000, True, 12, "config")
    # 1.5 cm GSD, 5 cm wanted spacing: 30 % of 5472 px
    r = make_plan(DenseSection(resolution=0.05), rec, gsd=0.015)
    assert r.max_image_size == 1642 and r.size_from == "resolution"
    # fusion never asks for more agreeing depth maps than view selection keeps
    assert make_plan(DenseSection(min_views=2), rec).min_num_pixels == 2


def test_small_camera_keeps_a_useful_size():
    rec = block(side=(1600, 1200))
    assert make_plan(DenseSection(preset="fast"), rec).max_image_size == 800
    assert make_plan(DenseSection(preset="quality"), rec).max_image_size == 800


def test_view_selection_covers_every_tie_point():
    rec = block()
    names = [im.name for im in rec.images.values()]
    for need in (4, 6):
        chosen = select_views(rec, names, need)
        assert 0 < len(chosen) < len(names)
        idx = {im.name: i for i, im in rec.images.items()}
        seen = np.zeros(len(rec.points), int)
        cover = np.zeros(len(rec.points), int)
        for n in names:
            ids = visible_points(rec, idx[n], rec.points)
            seen[ids] += 1
            if n in chosen:
                cover[ids] += 1
        assert np.all(cover >= np.minimum(seen, need))
    assert len(select_views(rec, names, 4)) < len(select_views(rec, names, 6))
    assert select_views(rec, names, 0) == names


def test_view_selection_keeps_images_without_tie_points():
    rec = block()
    names = [im.name for im in rec.images.values()] + ["EXTRA.JPG"]
    assert "EXTRA.JPG" in select_views(rec, names, 4)


def test_stereo_cfg_roundtrip(tmp_path):
    write_stereo_cfg(tmp_path, ["a.jpg", "b.jpg"], 7)
    assert (tmp_path / "patch-match.cfg").read_text() == "a.jpg\n__auto__, 7\nb.jpg\n__auto__, 7\n"
    assert (tmp_path / "fusion.cfg").read_text() == "a.jpg\nb.jpg\n"
    assert read_stereo_cfg(tmp_path / "patch-match.cfg") == ["a.jpg", "b.jpg"]


def test_workspace_is_kept_only_for_the_same_settings(tmp_path):
    ws = tmp_path / "ws"
    assert prepare_workspace(ws, {"a": 1}) is False
    (ws / "depth.bin").write_text("x")
    assert prepare_workspace(ws, {"a": 1}) is True and (ws / "depth.bin").exists()
    assert prepare_workspace(ws, {"a": 2}) is False and not (ws / "depth.bin").exists()
    (ws / "depth.bin").write_text("x")
    assert prepare_workspace(ws, {"a": 2}, reuse=False) is False and not (ws / "depth.bin").exists()


def test_gpu_jobs_follow_free_memory():
    need = worker_memory_mb(2000, 0.667, 20, True)
    assert 800 < need < 1400  # the RTX 4050 run used about 1 GB
    assert gpu_index(0, need, [(0, 5800)]) == "0,0,0"
    assert gpu_index(0, need, [(0, 1500)]) == "0"
    assert gpu_index(2, need, [(0, 5800), (1, 5800)]) == "0,0,1,1"
    assert gpu_index(0, need, []) == "-1"
    assert gpu_index(2, need, []) == "0,0"


def test_estimate_matches_the_measured_run_and_ranks_presets():
    rec = block()
    measured = make_plan(DenseSection(preset="quality", max_image_size=2000, max_sources=20), rec)
    ref = (measured, 86, 43.0)
    assert estimate_minutes(measured, 86, ref) == pytest.approx(43.0)
    q, b, f = (estimate_minutes(make_plan(DenseSection(preset=p), rec), 86, ref) for p in ("quality", "balanced",
                                                                                           "fast"))
    assert f < b < q


def test_progress_counts_views_from_several_jobs():
    t = StepProgress(passes=2)
    for k in (1, 2, 4, 3):
        t.feed(f"Processing view {k} / 4 for x.jpg")
    assert t.message == "depth map 4 of 4 (photometric)"
    t.feed("Processing view 2 / 4 for x.jpg")
    assert t.message == "depth map 1 of 4 (geometric)" and t.fraction == pytest.approx(4 / 8)


class FakeRunner:
    exe = "colmap"

    def __init__(self):
        self.calls = []

    def gpu_usable(self):
        return True

    def __call__(self, cmd, required, optional=None, extra=None, span=(0, 1), passes=None):
        opts = {names[0]: v for names, v in (optional or {}).items()}
        self.calls.append((cmd, opts))
        ws = required.get("output_path") if cmd == "image_undistorter" else required.get("workspace_path")
        if cmd == "image_undistorter":
            stereo = ws / "stereo"
            stereo.mkdir(parents=True, exist_ok=True)
            names = [f"IMG_{k:04d}.JPG" for k in range(1, 73)]
            write_stereo_cfg(stereo, names, 20)
        elif cmd == "patch_match_stereo":
            self.refs = read_stereo_cfg(ws / "stereo" / "patch-match.cfg")
            self.cfgs = [*getattr(self, "cfgs", []), (ws / "stereo" / "patch-match.cfg").read_text()]
            (ws / "stereo" / "made.bin").write_text("depth")
            geo = opts.get("PatchMatchStereo.geom_consistency")
            for kind in (("photometric", "geometric") if geo else ("photometric",)):
                for n in self.refs:
                    for f in map_files(ws, n, kind):
                        f.parent.mkdir(parents=True, exist_ok=True)
                        f.write_bytes(b"map")
        elif cmd == "stereo_fusion":
            write_ply(required["output_path"], np.zeros((3, 3)), np.zeros((3, 3), np.uint8))


def test_colmap_dense_applies_the_plan(tmp_path):
    rec = block()
    model = tmp_path / "model"
    model.mkdir()
    (model / "cameras.txt").write_text("# none\n")
    inp = DenseInput(rec, Similarity.identity(), tmp_path, tmp_path / "work", model, 4)
    run = FakeRunner()
    res = ColmapDense(runner=run, gpus=[(0, 5800)]).run(inp, DenseSection())
    cmds = [c for c, _ in run.calls]
    assert cmds == ["image_undistorter", "patch_match_stereo", "patch_match_stereo", "stereo_fusion"]
    photo, geo = run.calls[1][1], run.calls[2][1]
    assert photo["PatchMatchStereo.num_iterations"] == PRESETS["balanced"]["num_iterations"]
    assert photo["PatchMatchStereo.geom_consistency"] is False and photo["PatchMatchStereo.filter"] is False
    assert geo["PatchMatchStereo.geom_consistency"] is True
    assert geo["PatchMatchStereo.num_iterations"] == PRESETS["balanced"]["geom_iterations"]
    assert photo["PatchMatchStereo.gpu_index"].startswith("0,0")
    # sources of the geometric pass among the images with depth maps: none is missing
    assert geo["PatchMatchStereo.allow_missing_files"] is False
    assert "__auto__" not in run.cfgs[-1] and "__auto__" in run.cfgs[0]
    assert run.calls[3][1]["StereoFusion.min_num_pixels"] == PRESETS["balanced"]["min_num_pixels"]
    assert run.calls[0][1]["max_image_size"] == 1824
    assert res.info["depth_maps"] == len(run.refs) < 72
    made = tmp_path / "work" / "colmap_dense" / "stereo" / "made.bin"
    # same settings: the depth maps stay (resume); other settings: they are removed first
    ColmapDense(runner=FakeRunner(), gpus=[(0, 5800)]).run(inp, DenseSection())
    assert made.exists()
    made.unlink()
    (tmp_path / "work" / "colmap_dense" / "stereo" / "old.bin").write_text("stale")
    ColmapDense(runner=FakeRunner(), gpus=[(0, 5800)]).run(inp, DenseSection(preset="fast"))
    assert not (tmp_path / "work" / "colmap_dense" / "stereo" / "old.bin").exists()


def test_colmap_dense_limit_times_a_few_views(tmp_path):
    rec = block()
    model = tmp_path / "model"
    model.mkdir()
    inp = DenseInput(rec, Similarity.identity(), tmp_path, tmp_path / "work", model, 2, {"limit": 6})
    run = FakeRunner()
    ColmapDense(runner=run, gpus=[]).run(inp, DenseSection(preset="quality"))
    assert len(run.refs) == 6


def test_bench_dense_on_the_sample(tmp_path):
    """bench-dense times each preset on a few views of a real project (COLMAP replaced by a stand-in)."""
    pytest.importorskip("pycolmap")
    from topolux.api import Project
    from topolux.dense.bench import bench_dense, format_rows
    from topolux.sample import SampleSpec, make_sample

    make_sample(tmp_path, SampleSpec(nx=4, ny=3, width=640, height=480, focal_px=700.0), threads=2)
    project = Project(tmp_path / "topolux.toml")

    class SampleRunner(FakeRunner):
        def __call__(self, cmd, required, optional=None, extra=None, span=(0, 1), passes=None):
            if cmd == "image_undistorter":
                stereo = required["output_path"] / "stereo"
                stereo.mkdir(parents=True, exist_ok=True)
                names = sorted(p.name for p in (tmp_path / "images").iterdir())
                write_stereo_cfg(stereo, names, 20)
                return
            super().__call__(cmd, required, optional, extra, span, passes)

    rows = bench_dense(project, ("fast", "quality"), views=3, runner=SampleRunner(), gpus=[(0, 5800)])
    assert [r["preset"] for r in rows] == ["fast", "quality"]
    assert all(r["timed_maps"] == 3 and r["depth_maps"] <= r["images"] == 12 for r in rows)
    assert rows[0]["image_size"] <= rows[1]["image_size"]
    assert "est. min" in format_rows(rows)
    assert not (tmp_path / "topolux_out" / "dense").exists()  # the project's own stages are not touched


def test_settings_form_offers_the_preset_and_keeps_empty_keys_empty():
    from topolux.core.config import Config
    from topolux.gui import fields as F

    specs = {s.name: s for s in F.field_specs()["dense"]}
    assert specs["preset"].kind == "choice" and specs["preset"].choices == ("fast", "balanced", "quality")
    geo = specs["geom_consistency"]
    assert geo.kind == "choice" and geo.optional and geo.choices == ("true", "false")
    assert ("dense", "preset") in F.BASIC
    cfg = F.with_value(Config(), "dense.geom_consistency", F.from_text(geo, "false"))
    assert cfg.dense.geom_consistency is False
    assert F.with_value(cfg, "dense.geom_consistency", F.from_text(geo, "")).dense.geom_consistency is None
