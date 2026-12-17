"""Large projects in parts: partition, split, workers, merge."""

import json

import numpy as np
import pytest
from topolux.distributed import Box, partition
from topolux.raster.geotiff import GeoInfo, GeoTiffReader, write_geotiff


def test_partition_sizes_and_overlap():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 1000, (1000, 2)) * [3, 1]
    parts = partition(xy, 120, 40.0)
    cores = [b for b, _ in parts]
    # every camera is inside exactly one core box
    inside = np.stack([b.contains(xy[:, 0], xy[:, 1]) for b in cores])
    assert (inside.sum(axis=0) == 1).all()
    for b, idx in parts:
        core_n = int(b.contains(xy[:, 0], xy[:, 1]).sum())
        assert core_n <= 120
        g = b.grow(40.0)
        assert set(np.nonzero(g.contains(xy[:, 0], xy[:, 1]))[0]) == set(idx)
    # long side cut first: boxes are about square
    assert len(parts) >= 9


def test_box_inside():
    b = Box(0, 0, 10, 4)
    d = b.inside(np.array([5.0, 0.0, -1.0]), np.array([2.0, 2.0, 2.0]))
    assert np.allclose(d, [2.0, 0.0, -1.0])


def test_geotiff_reader_windows(tmp_path):
    a = np.arange(600 * 700, dtype=np.float32).reshape(600, 700)
    a[10:20, 10:20] = np.nan
    write_geotiff(tmp_path / "a.tif", a, GeoInfo(100.0, 200.0, 0.5, "EPSG:32635", -9999.0))
    r = GeoTiffReader(tmp_path / "a.tif")
    assert (r.rows, r.cols, r.bands) == (600, 700, 1)
    assert r.geo.crs == "EPSG:32635" and r.geo.res == 0.5
    w = r.read(250, 300, 300, 330)[..., 0]
    assert np.array_equal(w, a[250:550, 300:630])
    w = r.read(-5, 690, 10, 20)[..., 0]
    assert (w[:5] == -9999).all() and (w[:, 10:] == -9999).all()


def test_claim_is_exclusive(tmp_path):
    from topolux.distributed.worker import _claim

    d = tmp_path / "sm"
    d.mkdir()
    assert _claim(d, False)
    assert not _claim(d, False)
    (d / ".lock" / "owner.json").unlink()
    (d / ".lock").rmdir()
    (d / "failed.json").write_text("{}")
    assert not _claim(d, False)
    assert _claim(d, True)


pyproj = pytest.importorskip("pyproj")


@pytest.fixture(scope="module")
def split_survey(tmp_path_factory):
    import topolux
    from synthetic import FakeSfm, make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.registry import SFM_BACKENDS
    from topolux.distributed import merge, split, status, work

    root = tmp_path_factory.mktemp("split")
    scene = make_scene(root, nx=4, ny=3)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(root, ortho_resolution=0.25)
    project = topolux.Project(root)
    out = split(project, max_images=6, overlap=12.0)
    st = status(out)
    assert {s["state"] for s in st.values()} == {"pending"}
    finished = work(out)
    metrics = merge(root / "topolux.toml")
    return root, scene, out, finished, metrics, status(out)


def test_split_files(split_survey):
    root, scene, out, *_ = split_survey
    meta = json.loads((out / "split.json").read_text())
    assert len(meta["submodels"]) == 2
    from topolux.core.config import load_config

    names = set()
    for e in meta["submodels"]:
        cfg = load_config(f"{e['dir']}/topolux.toml")
        assert cfg.project.image_list is not None and cfg.project.images.is_absolute()
        listed = (cfg.project.image_list).read_text().split()
        assert 6 <= len(listed) < len(scene.names)
        names |= set(listed)
    assert names == set(scene.names)


def test_workers_finish(split_survey):
    *_, finished, _, st = split_survey
    assert len(finished) == 2
    assert all(s["state"] == "done" for s in st.values())


def test_merged_dsm_and_ortho(split_survey):
    from synthetic import E0, N0, terrain
    from topolux.raster.geotiff import read_geotiff

    root, _, _, _, metrics, _ = split_survey
    assert metrics["missing"] == [] and metrics["submodels"] == 2
    dsm, geo = read_geotiff(root / "out" / "merged" / "dsm.tif")[:2]
    z = dsm[..., 0] if dsm.ndim == 3 else dsm
    rows, cols = np.mgrid[0:z.shape[0], 0:z.shape[1]]
    x = geo.x_left + (cols + 0.5) * geo.res - E0
    y = geo.y_top - (rows + 0.5) * geo.res - N0
    inner = (z != -9999) & (x > 2) & (x < 40) & (y > 2) & (y < 26)
    assert inner.mean() > 0.3
    err = z[inner] - terrain(x[inner], y[inner])
    assert np.sqrt(np.mean(err ** 2)) < 0.3
    assert metrics["orthomosaic"]["coverage"] > 0.5
    ortho = GeoTiffReader(root / "out" / "merged" / "orthomosaic.tif")
    assert ortho.bands == 4 and ortho.geo.res == pytest.approx(0.25)


def test_merged_cloud_has_no_doubles(split_survey):
    from topolux.io.laz import read_laz

    root, _, out, _, metrics, _ = split_survey
    merged = root / "out" / "merged"
    # the merged cloud is kept once, as the format asked for: the LAS file it was written from is gone
    assert metrics["cloud"]["las_kept"] is False and not (merged / "cloud.las").exists()
    xyz, _ = read_laz(metrics["cloud"]["copc"])
    assert len(xyz) == metrics["cloud"]["points"] > 1000
    meta = json.loads((out / "split.json").read_text())
    boxes = [Box(*e["core"]) for e in meta["submodels"]]
    hits = sum(b.contains(xyz[:, 0], xyz[:, 1]).astype(int) for b in boxes)
    assert (hits == 1).all()


def test_merge_is_skipped_when_nothing_changed(split_survey, caplog):
    import logging
    import os

    from topolux.distributed import merge

    root, _, out, _, metrics, _ = split_survey
    merged = root / "out" / "merged"
    stamps = {p.name: p.stat().st_mtime_ns for p in merged.glob("*.tif")}
    with caplog.at_level(logging.INFO, logger="topolux"):
        again = merge(out, threads=1)
    assert "merged products up to date, skipped" in caplog.text and "merging dsm" not in caplog.text
    assert again["cloud"]["points"] == metrics["cloud"]["points"]
    assert {p.name: p.stat().st_mtime_ns for p in merged.glob("*.tif")} == stamps
    # a submodel that changed is merged again
    dsm = out / "sm_000" / "out" / "dsm" / "dsm.tif"
    st = dsm.stat()
    os.utime(dsm, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="topolux"):
        merge(out, threads=1)
    assert "merging dsm" in caplog.text


def test_merged_cloud_too_large_for_copc_becomes_laz(tmp_path):
    from topolux.distributed.merge import _merge_clouds
    from topolux.io.laz import read_laz
    from topolux.io.pointcloud import write_las

    rng = np.random.default_rng(0)
    parts, inside = [], []
    for i in range(3):
        xyz = np.column_stack([rng.uniform(i * 10, i * 10 + 12, 500), rng.uniform(0, 10, 500), rng.normal(0, 1, 500)])
        write_las(tmp_path / f"p{i}.las", xyz, rng.integers(0, 255, (500, 3)), offset=(400000, 4400000, 50))
        box = Box(400000 + i * 10, 4400000, 400000 + i * 10 + 10, 4400010)
        parts.append((tmp_path / f"p{i}.las", box))
        true = xyz + (400000, 4400000, 50)
        inside.append(true[box.contains(true[:, 0], true[:, 1])])
    info = _merge_clouds(parts, tmp_path / "cloud.las", None, ["copc"], memory=1000)
    assert info["copc_skipped"] == "memory" and "copc" not in info
    assert not (tmp_path / "cloud.las").exists() and info["las_kept"] is False
    laz, _ = read_laz(info["laz"])
    want = np.vstack(inside)
    assert len(laz) == info["points"] == len(want)
    assert np.allclose(np.sort(laz[:, 0]), np.sort(want[:, 0]), atol=1e-3)
    # without a COPC or LAZ format the LAS file is the merged cloud
    keep = _merge_clouds(parts, tmp_path / "plain.las", None, [], memory=10**9)
    assert (tmp_path / "plain.las").exists() and keep.get("las_kept", True)


def test_split_refuses_to_overwrite(split_survey):
    from topolux.distributed import split

    root, *_ = split_survey
    with pytest.raises(FileExistsError):
        split(root / "topolux.toml", max_images=6, overlap=12.0)


def test_image_list_filters_import(split_survey):
    from topolux.core.config import load_config
    from topolux.stages.importer import project_images

    _, _, out, *_ = split_survey
    cfg = load_config(out / "sm_000" / "topolux.toml")
    listed = set(cfg.project.image_list.read_text().split())
    assert {p.name for p in project_images(cfg)} == listed


def test_parallel_workers(tmp_path, monkeypatch, split_survey):
    import pickle

    import topolux
    from synthetic import FakeSfm, make_scene
    from test_pipeline_e2e import write_config
    from topolux.distributed import run_submodels, split

    scene = make_scene(tmp_path, nx=4, ny=3)
    FakeSfm.scene = scene
    with open(tmp_path / "scene.pkl", "wb") as fh:
        pickle.dump(scene, fh)
    monkeypatch.setenv("TOPOLUX_PLUGINS", "fake_plugin")
    monkeypatch.setenv("TOPOLUX_FAKE_SCENE", str(tmp_path / "scene.pkl"))
    write_config(tmp_path, ortho_resolution=0.5)
    out = split(topolux.Project(tmp_path), max_images=6, overlap=12.0)
    st = run_submodels(out, workers=2, threads=1)
    assert [s["state"] for s in st.values()] == ["done", "done"]


def test_split_with_photos_in_two_folders(tmp_path):
    """Photos of a second folder keep its name in front in the parts, and each part finds them."""
    import topolux
    from synthetic import make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.config import load_config
    from topolux.distributed import split
    from topolux.stages.importer import image_names, project_images

    scene = make_scene(tmp_path, nx=4, ny=3)
    second = tmp_path / "flight2"
    second.mkdir()
    moved = set(scene.names[6:])
    for name in moved:
        (tmp_path / "images" / name).rename(second / name)
    csv = tmp_path / "positions.csv"
    rows = csv.read_text().splitlines()
    rows[1:] = ["flight2/" + r if r.split(",")[0] in moved else r for r in rows[1:]]
    csv.write_text("\n".join(rows) + "\n")
    write_config(tmp_path)
    toml = tmp_path / "topolux.toml"
    toml.write_text(toml.read_text().replace('images = "images"', 'images = "images"\nextra_images = ["flight2"]'))
    out = split(topolux.Project(tmp_path), max_images=6, overlap=12.0)
    found = set()
    for e in json.loads((out / "split.json").read_text())["submodels"]:
        cfg = load_config(f"{e['dir']}/topolux.toml")
        listed = set(cfg.project.image_list.read_text().split())
        assert set(image_names(cfg, project_images(cfg))) == listed
        found |= listed
    assert found == {("flight2/" + n if n in moved else n) for n in scene.names}


def test_parts_reuse_the_whole_block_alignment(tmp_path, monkeypatch):
    import topolux
    from synthetic import FakeSfm, make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.config import load_config
    from topolux.core.registry import SFM_BACKENDS
    from topolux.distributed import split, work

    scene = make_scene(tmp_path, nx=4, ny=3)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(tmp_path, ortho_resolution=0.25)
    calls = []
    real = FakeSfm.run
    monkeypatch.setattr(FakeSfm, "run", lambda self, images, *a, **k: calls.append(len(images.images))
                        or real(self, images, *a, **k))
    project = topolux.Project(tmp_path)
    project.run(until="sfm")
    assert calls == [len(scene.names)]
    # a changed control file leaves the alignment as it is
    gcp = tmp_path / "gcp.csv"
    gcp.write_text(gcp.read_text() + "\n")
    assert topolux.Project(tmp_path).pipeline.current("sfm") is not None
    out = split(topolux.Project(tmp_path), max_images=6, overlap=12.0)
    for d in sorted(out.glob("sm_*")):
        cfg = load_config(d / "topolux.toml")
        assert cfg.sfm.from_model is not None and cfg.control.pause == "never"
    assert len(work(out)) == 2
    assert calls == [len(scene.names)]  # the parts did not align again
    for d in sorted(out.glob("sm_*")):
        listed = set((d / "images.txt").read_text().split())
        m = json.loads((d / "out" / "sfm" / "metrics.json").read_text())
        assert m["engine"] == "from_model" and m["registered"] == len(listed)
        assert (d / "out" / "dsm").exists() or (d / "done.json").exists()


def test_parts_align_themselves_without_a_whole_block_alignment(tmp_path):
    import topolux
    from synthetic import FakeSfm, make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.config import load_config
    from topolux.core.registry import SFM_BACKENDS
    from topolux.distributed import split

    FakeSfm.scene = make_scene(tmp_path, nx=4, ny=3)
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(tmp_path, ortho_resolution=0.25)
    out = split(topolux.Project(tmp_path), max_images=6, overlap=12.0)
    assert all(load_config(d / "topolux.toml").sfm.from_model is None for d in out.glob("sm_*"))
