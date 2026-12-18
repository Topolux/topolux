"""Blocks larger than the memory: the estimate, the decision and a run in parts as one run."""

from pathlib import Path

import numpy as np
import pytest
from topolux.core import memory
from topolux.core.config import Config

pyproj = pytest.importorskip("pyproj")


def test_estimate_grows_with_photos_and_size():
    dense = Config().dense
    small = memory.estimate_peak(100, 4000, 3000, dense)
    assert memory.estimate_peak(200, 4000, 3000, dense) - small == 100 * memory.per_image_bytes(4000, 3000, dense)
    assert memory.estimate_peak(100, 5472, 3648, dense) > small
    # the dense step matches a third of a 20 MP photo (capped at 2400 px), so the photo size counts that way
    assert memory.dense_pixels(5472, 3648, dense) == 1824 * 1216
    assert memory.dense_pixels(640, 480, dense) == 640 * 480  # never above the photo itself
    fixed = dense.model_copy(update={"max_image_size": 1000})
    assert memory.dense_pixels(5472, 3648, fixed) == 1000 * 666
    # at or a little above the measured synthetic blocks of 640 x 480 photos (docs/large-data.md):
    # 0.68 GB for 36, 1.12 GB for 144 and 1.76 GB for 400
    for n, measured in ((36, 0.68), (144, 1.12), (400, 1.76)):
        assert measured * 0.95 < memory.estimate_peak(n, 640, 480, dense) / memory.GB < measured * 1.5
    # a 20 MP photo gives as many features as SIFT is allowed to keep
    assert memory.features_per_image(5472, 3648) == 8192
    assert memory.features_per_image(640, 480) < 8192


def test_sgm_pairs_in_memory():
    from topolux.dense.sgm import pairs_in_memory

    gb = memory.GB
    assert pairs_in_memory(12 * gb, 1824, 2 / 3, census_cpu=False) >= 3  # OpenCV needs little per pair
    census = pairs_in_memory(12 * gb, 1824, 2 / 3, census_cpu=True)
    assert 1 <= census < 3
    assert pairs_in_memory(1, 1824, 2 / 3, True) == 1  # one pair always runs


@pytest.fixture
def survey(tmp_path):
    from synthetic import FakeSfm, make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.registry import SFM_BACKENDS

    scene = make_scene(tmp_path, nx=4, ny=3)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(tmp_path, ortho_resolution=0.25)
    return tmp_path, scene


def test_plan(survey, monkeypatch):
    import topolux
    from topolux.distributed import auto

    root, scene = survey
    cfg = topolux.Project(root).config
    p = auto.plan(cfg)
    assert p.images == len(scene.names) and p.per_part == 0 and p.reason == "fits in memory"
    cfg.compute.images_per_submodel = 6
    assert auto.plan(cfg).per_part == 6
    cfg.compute.split = "off"
    assert auto.plan(cfg).per_part == 0
    cfg.compute.split, cfg.compute.images_per_submodel = "auto", 0
    # a memory limit that holds five photos
    each = memory.per_image_bytes(p.width, p.height, cfg.dense)
    cfg.compute.max_memory_gb = (memory.BASE_BYTES + 5.5 * each) / memory.GB
    monkeypatch.setattr(auto, "MIN_PART", 2)
    q = auto.plan(cfg)
    assert q.per_part == 5 and q.reason == "needs more memory than allowed" and q.estimate > q.budget
    monkeypatch.setattr(auto, "MIN_PART", 8)  # never fewer photos than this in a part
    assert auto.plan(cfg).per_part == 8
    # the alignment alone fits: the whole block is oriented in one piece before the split
    assert q.orient_whole and q.alignment <= q.budget < q.estimate
    assert q.steps == ("orient", "split", "submodels", "merge", "report")


def _in_parts(root):
    text = (root / "topolux.toml").read_text()
    text = text.replace("[compute]\n", "[compute]\nimages_per_submodel = 6\nsubmodel_overlap = 12.0\n", 1)
    assert "images_per_submodel" in text
    (root / "topolux.toml").write_text(text)


def test_run_in_parts(survey, caplog):
    import json
    import logging

    import topolux
    from topolux.core.config import load_config
    from topolux.raster.geotiff import read_geotiff

    root, scene = survey
    _in_parts(root)
    project = topolux.Project(root)
    assert project.runs_in_parts()
    events = []
    ctx = project.run(on_event=events.append)
    kinds = [(e.kind, e.stage) for e in events if e.kind != "stage_progress"]
    steps = ["orient", "split", "submodels", "merge", "report"]
    assert kinds == [("run_start", None)] + [(k, s) for s in steps for k in ("stage_start", "stage_done")] \
        + [("run_done", None)]
    assert events[0].data["stages"] == steps and events[0].data["parts"]["per_part"] == 6
    assert events[0].data["parts"]["orient_whole"]
    parts = [e for e in events if e.kind == "stage_progress" and e.stage == "submodels"]
    assert {e.data["part"] for e in parts} == {1, 2} and all(e.data["parts"] == 2 for e in parts)
    fr = [e.fraction for e in events if e.fraction is not None]
    assert fr == sorted(fr) and fr[-1] == 1.0
    merged = project.config.workdir / "merged"
    assert ctx.artifacts["dsm"] == merged / "dsm.tif" and ctx.artifacts["ortho"] == merged / "orthomosaic.tif"
    assert ctx.metrics["parts"]["submodels"] == 2
    dsm, geo = read_geotiff(merged / "dsm.tif")
    assert geo.crs and (dsm == dsm).mean() > 0.5
    # one report of the project in its usual place, with the merged products and the whole block's accuracy
    report = project.config.workdir / "report" / "report.html"
    assert ctx.artifacts["report"] == report and report.exists()
    data = json.loads((report.parent / "report.json").read_text())
    whole = json.loads((project.config.workdir / "adjust" / "accuracy.json").read_text())
    assert data["georef"]["gcp_residuals"] == whole["gcp_residuals"] and whole["gcp_residuals"]
    # every control and check point of the block, each with its errors, and the RMSE of each group
    assert data["georef"]["cp_residuals"] == whole["cp_residuals"] and whole["cp_residuals"]
    assert data["georef"]["gcp_stats"] == whole["gcp_stats"] and data["georef"]["cp_stats"] == whole["cp_stats"]
    assert data["outputs"]["dsm"] == str(merged / "dsm.tif")
    assert data["metrics"]["parts"]["submodels"] == 2
    # the project lists the steps as done and its products are the merged ones
    assert [(s["stage"], s["done"]) for s in project.status()] == [(s, True) for s in steps]
    assert project.outputs()["dsm"] == merged / "dsm.tif" and project.outputs()["report"] == report
    for d in sorted((project.config.workdir / "submodels").glob("sm_*")):
        cfg = load_config(d / "topolux.toml")
        assert cfg.compute.split == "off"  # a part never splits again
        # every part takes the adjusted whole block: same georeferencing, no control of its own
        assert cfg.sfm.oriented and cfg.sfm.from_model == project.config.workdir / "adjust" / "model"
        assert cfg.control.file is None
        acc = json.loads((d / "out" / "adjust" / "accuracy.json").read_text()) if \
            (d / "out" / "adjust" / "accuracy.json").exists() else \
            json.loads((d / "out" / "georef" / "accuracy.json").read_text())
        assert acc["gcp_residuals"] == whole["gcp_residuals"]
        sfm = json.loads((d / "out" / "sfm" / "metrics.json").read_text())
        assert sfm["engine"] == "from_model"
        # no copies of what the project holds: the merge writes the cloud files, the project the report;
        # no working files of the dense cloud and no alignment files of the part's own
        out = d / "out"
        assert not (out / "clouds").exists() and not (out / "report").exists() and not (out / "dense" / "work").exists()
        assert [p.name for p in (out / "sfm" / "work").iterdir()] == ["model_txt"]
    # one mesh of the project from the parts' meshes, each part giving the faces of its core area, and one
    # set of 3D Tiles written from it and the merged cloud; the parts keep no tiles of their own
    meta = json.loads((project.config.workdir / "submodels" / "split.json").read_text())
    joined = merged / "mesh" / "mesh.obj"
    assert ctx.artifacts["mesh"] == joined and project.outputs()["mesh"] == joined
    assert project.outputs()["mesh_ply"] == merged / "mesh" / "mesh.ply"
    from topolux.distributed.meshjoin import _keep, _offset
    from topolux.distributed.partition import Box
    from topolux.mesh.mesh import read_obj_textured

    expect = 0
    for e in meta["submodels"]:
        obj = Path(e["dir"]) / "out" / "mesh" / "mesh.obj"
        m = read_obj_textured(obj)[0]
        expect += len(_keep(m.vertices, m.faces, _offset(obj), Box(*e["core"])))
        assert not (Path(e["dir"]) / "out" / "tiles3d").exists()
    index = project.mesh_index()
    assert index.n_faces == expect > 0 and index.uv is not None and len(index.pages) > 0
    lo, hi = index.bounds
    assert np.all(np.isfinite(lo)) and np.all(hi > lo)
    tiles = merged / "tiles3d"
    assert project.outputs()["tiles3d"] == tiles / "tiles3d.json"
    assert (tiles / "mesh" / "tileset.json").exists() and (tiles / "cloud" / "tileset.json").exists()
    # the merged cloud once, in the format asked for
    assert sorted(p.name for p in merged.glob("cloud.*")) == ["cloud.copc.laz"]
    assert project.outputs()["dense_copc"] == merged / "cloud.copc.laz" and "dense_las" not in project.outputs()
    # a second run keeps the whole block, the parts and their results: nothing is aligned or merged again
    manifest = project.config.workdir / "submodels" / "sm_000" / "out" / "manifest.json"
    before = json.loads(manifest.read_text())["stages"]["sfm"]
    whole_sfm = json.loads((project.config.workdir / "manifest.json").read_text())["stages"]["sfm"]
    events.clear()
    with caplog.at_level(logging.INFO, logger="topolux"):
        project.run(on_event=events.append)
    assert "merged products up to date, skipped" in caplog.text and "merging dsm" not in caplog.text
    assert "joined mesh up to date, skipped" in caplog.text
    assert "3D Tiles of the project up to date, skipped" in caplog.text
    assert f"disk use of {project.config.workdir}: " in caplog.text
    assert [e.message for e in events if e.kind == "stage_done" and e.stage == "split"] == ["2 parts"]
    assert json.loads(manifest.read_text())["stages"]["sfm"] == before
    assert json.loads((project.config.workdir / "manifest.json").read_text())["stages"]["sfm"] == whole_sfm
    # a project whose parts were merged without joining their meshes (an earlier release) gets its mesh
    # when it is opened, without running anything
    import shutil

    shutil.rmtree(merged / "mesh")
    reopened = topolux.Project(root)
    assert reopened.outputs()["mesh"] == joined and reopened.mesh_index().n_faces == expect
    # with no mesh at all, the reason given never asks for a step that already ran
    from topolux import api

    shutil.rmtree(merged / "mesh")
    for e in meta["submodels"]:
        shutil.rmtree(Path(e["dir"]) / "out" / "mesh")
    with pytest.raises(RuntimeError, match="not found") as err:
        topolux.Project(root).mesh_index()
    assert str(err.value) == api.NO_MESH_FILES
    off = topolux.Project(root)
    off.config.mesh.enabled = False
    with pytest.raises(RuntimeError) as err:
        off.mesh_index()
    assert str(err.value) == api.NO_MESH_OFF


def test_whole_block_adjusted_once_when_its_alignment_does_not_fit(survey, caplog):
    """A block too large even for one alignment: aligned in parts joined into one model, then georeferenced
    and adjusted as one block on all control and check points, with one project report."""
    import json
    import logging

    import topolux
    from test_parts_alignment import use_parts_engine
    from topolux.core.config import load_config

    root, scene = survey
    _in_parts(root)
    use_parts_engine(root, images_per_part=8)
    project = topolux.Project(root)
    events = []
    with caplog.at_level(logging.INFO, logger="topolux"):
        ctx = project.run(on_event=events.append)
    steps = ["orient", "split", "submodels", "merge", "report"]
    assert events[0].data["stages"] == steps and events[0].data["parts"]["orient_whole"]
    assert "aligned in overlapping parts joined into one model" in caplog.text
    sfm = ctx.metrics["sfm"]
    assert sfm["parts"] > 1 and sfm["parts_joined"] == sfm["parts"] and sfm["registered"] == len(scene.names)
    work = project.config.workdir
    joined = json.loads((work / "sfm" / "work" / "parts.json").read_text())["parts"]
    assert all(p["joined"] for p in joined) and all(p["shared_photos"] >= 3 for p in joined[1:])
    # every control and check point in one adjustment, and in the one report of the project
    acc = json.loads((work / "adjust" / "accuracy.json").read_text())
    assert [r["name"] for r in acc["gcp_residuals"]] == ["G1", "G2", "G3", "G4"]
    assert [r["name"] for r in acc["cp_residuals"]] == ["C1", "C2"]
    assert acc["gcp_stats"]["rmse_xyz"] < 0.01 and acc["cp_stats"]["rmse_xyz"] < 0.01
    data = json.loads((work / "report" / "report.json").read_text())
    assert data["georef"]["cp_residuals"] == acc["cp_residuals"]
    for d in sorted((work / "submodels").glob("sm_*")):
        cfg = load_config(d / "topolux.toml")
        assert cfg.sfm.oriented and cfg.control.file is None
        assert not (d / "out" / "report").exists()


def test_run_in_parts_can_be_cancelled(survey):
    import topolux
    from topolux.core.events import Cancelled, CancelToken

    root, _ = survey
    project = topolux.Project(root)
    project.config.compute.images_per_submodel = 6
    project.config.compute.submodel_overlap = 12.0
    token = CancelToken()
    events = []

    def sink(ev):
        events.append(ev)
        if ev.kind == "stage_progress" and ev.stage == "submodels" and ev.data.get("part_stage") == "dense":
            token.cancel()

    with pytest.raises(Cancelled):
        project.run(on_event=sink, cancel=token)
    assert events[-1].kind == "cancelled" and events[-1].stage == "submodels"
    done = list((project.config.workdir / "submodels").glob("sm_*/done.json"))
    assert not done


def test_marking_pause_then_parts_reuse_the_alignment(survey, caplog):
    """A block that runs in parts stops for the marking after one whole alignment; the parts reuse it."""
    import json
    import logging

    import topolux

    root, scene = survey
    toml = root / "topolux.toml"
    text = toml.read_text()
    toml.write_text(text.replace('observations = "gcp_obs.csv"\n', "") + "images_per_submodel = 6\n")
    with caplog.at_level(logging.INFO, logger="topolux"):
        ctx = topolux.Project(root).run()
    assert "paused" in ctx.metrics
    assert "aligned as one model so the control points can be marked" in caplog.text
    assert "run in parts of about 6 photos" in caplog.text
    assert (root / "out" / "sfm" / "model").exists() and not (root / "out" / "submodels").exists()
    toml.write_text(text + "images_per_submodel = 6\n")  # the points are marked now
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="topolux"):
        topolux.Project(root).run()
    assert "take the adjusted orientation of the whole block" in caplog.text
    assert "unknown images" not in caplog.text  # no part sees only some of the marks
    parts = sorted((root / "out" / "submodels").glob("sm_*"))
    assert len(parts) == 2
    for d in parts:
        assert json.loads((d / "out" / "sfm" / "metrics.json").read_text())["engine"] == "from_model"
