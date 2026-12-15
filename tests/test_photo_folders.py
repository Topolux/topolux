"""Several photo folders, second copies of photos, and the stop after alignment for marking points."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from topolux.api import Project
from topolux.core.config import load_config
from topolux.io.copies import find_copies, picture_key
from topolux.sample import SampleSpec, make_sample
from topolux.stages.importer import image_names, image_sources, project_images


def _photo(path: Path, seed: int, gps: bool):
    rng = np.random.default_rng(seed)
    im = Image.fromarray(rng.integers(0, 255, (60, 80, 3), np.uint8))
    path.parent.mkdir(parents=True, exist_ok=True)
    if gps:
        exif = Image.Exif()
        exif[0x010F] = "DJI"
        exif[0x8825] = {1: "N", 2: (41.0, 2.0, 3.0), 3: "E", 4: (29.0, 1.0, 2.0)}
        im.save(path, quality=90, exif=exif)
    else:
        im.save(path, quality=90)


def _project(root: Path, extra: str = "") -> Project:
    (root / "topolux.toml").write_text(f'[project]\nimages = "data"\nworkdir = "out"\n{extra}')
    return Project(root / "topolux.toml")


def test_picture_key_ignores_metadata(tmp_path):
    _photo(tmp_path / "a" / "x.jpg", 1, gps=False)
    _photo(tmp_path / "b" / "x.jpg", 1, gps=True)
    _photo(tmp_path / "b" / "y.jpg", 2, gps=True)
    ka, kb, ky = (picture_key(tmp_path / p) for p in ("a/x.jpg", "b/x.jpg", "b/y.jpg"))
    assert (tmp_path / "a/x.jpg").read_bytes() != (tmp_path / "b/x.jpg").read_bytes()
    assert ka[0] == kb[0] and ka[0] != ky[0]
    assert kb[1] > ka[1]  # more metadata before the picture


def test_find_copies_keeps_the_photo_with_gps(tmp_path):
    for k in range(3):
        _photo(tmp_path / "images" / f"DJI_{k:04d}.JPG", k, gps=False)
        _photo(tmp_path / "output" / f"DJI_{k:04d}.JPG", k, gps=True)
    _photo(tmp_path / "output" / "DJI_0009.JPG", 9, gps=True)
    paths = sorted((tmp_path / "images").glob("*.JPG")) + sorted((tmp_path / "output").glob("*.JPG"))
    keep, copies = find_copies(paths)
    assert [p.parent.name for p in keep] == ["output"] * 4
    assert len(copies) == 3 and all(c.skipped.parent.name == "images" for c in copies)
    # one folder: nothing is compared
    assert find_copies(sorted((tmp_path / "images").glob("*.JPG")))[1] == []


def test_dji_images_and_output_folders_count_once(tmp_path):
    for k in range(4):
        _photo(tmp_path / "data" / "images" / f"DJI_{k:04d}.JPG", k, gps=False)
        _photo(tmp_path / "data" / "output" / f"DJI_{k:04d}.JPG", k, gps=True)
    cfg = _project(tmp_path).config
    names = image_names(cfg, project_images(cfg))
    assert names == [f"output/DJI_{k:04d}.JPG" for k in range(4)]
    cfg.project.skip_copies = False
    assert len(project_images(cfg)) == 8


def test_more_folders_and_sub_folders(tmp_path):
    for k in range(3):
        _photo(tmp_path / "data" / f"DJI_{k:04d}.JPG", k, gps=True)
        _photo(tmp_path / "flight2" / f"DJI_{k:04d}.JPG", 10 + k, gps=True)
        _photo(tmp_path / "flight3" / "100MEDIA" / f"DJI_{k:04d}.JPG", 20 + k, gps=True)
    (tmp_path / "data" / "flight2").mkdir()  # a sub folder of the same name: the prefix moves aside
    cfg = _project(tmp_path, 'extra_images = ["flight2", "flight3"]\n').config
    assert [p for _, p in image_sources(cfg)] == ["", "flight2_2/", "flight3/"]
    names = image_names(cfg, project_images(cfg))
    # flight3 has no photos of its own: its sub folders count, as for the main folder
    assert names == [f"DJI_{k:04d}.JPG" for k in range(3)] + [f"flight2_2/DJI_{k:04d}.JPG" for k in range(3)] + \
        [f"flight3/100MEDIA/DJI_{k:04d}.JPG" for k in range(3)]
    cfg.project.exclude = ["flight2_2/DJI_0001.JPG"]
    assert "flight2_2/DJI_0001.JPG" not in image_names(cfg, project_images(cfg))
    # recursive: sub folders of every folder
    shutil.rmtree(tmp_path / "data" / "flight2")
    _photo(tmp_path / "data" / "sub" / "DJI_0100.JPG", 30, gps=True)
    cfg.project.recursive = True
    cfg.project.exclude = []
    assert "sub/DJI_0100.JPG" in image_names(cfg, project_images(cfg))


def test_import_reads_photos_of_several_folders(tmp_path):
    for k in range(3):
        _photo(tmp_path / "data" / f"DJI_{k:04d}.JPG", k, gps=True)
        _photo(tmp_path / "flight2" / f"DJI_{k:04d}.JPG", 10 + k, gps=True)
        _photo(tmp_path / "flight2_copies" / f"DJI_{k:04d}.JPG", 10 + k, gps=False)
    project = _project(tmp_path, 'extra_images = ["flight2", "flight2_copies"]\n')
    ctx = project.run(until="import")
    iset = json.loads(Path(ctx.artifact("images")).read_text())
    names = sorted(r["name"] for r in iset["images"].values()) if isinstance(iset["images"], dict) else \
        sorted(r["name"] for r in iset["images"])
    assert names == sorted([f"DJI_{k:04d}.JPG" for k in range(3)] + [f"flight2/DJI_{k:04d}.JPG" for k in range(3)])
    root = Path(iset["root"])
    assert all((root / n).is_file() for n in names)
    m = ctx.metrics["import"]
    assert m["copies_skipped"] == 3 and len(m["folders"]) == 3


def test_new_settings_keep_old_fingerprints(tmp_path):
    cfg = _project(tmp_path).config
    assert "extra_images" not in cfg.section("project") and "skip_copies" not in cfg.section("project")
    assert "pause" not in cfg.section("control")
    cfg.project.extra_images = [Path("x")]
    assert "extra_images" in cfg.section("project")


def test_cli_init_with_more_folders(tmp_path):
    from topolux.cli import main

    assert main(["init", str(tmp_path), "--more-images", "flight2", "--more-images", "D:\\flights\\3",
                 "--recursive"]) == 0
    cfg = load_config(tmp_path / "topolux.toml")
    assert cfg.project.extra_images == [Path("flight2"), Path("D:/flights/3")] and cfg.project.recursive


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("pause_sample")
    make_sample(root, SampleSpec(nx=3, ny=3, width=480, height=360, focal_px=560.0, buildings=2), threads=2)
    return root


def test_run_stops_after_alignment_until_points_are_marked(sample, tmp_path):
    root = tmp_path / "p"
    shutil.copytree(sample, root)
    toml = (root / "topolux.toml").read_text().replace('observations = "gcp_obs.csv"\n', "")
    (root / "topolux.toml").write_text(toml)
    project = Project(root / "topolux.toml")
    assert "control and check points" in project.pause_reason()
    events = []
    ctx = project.run(on_event=events.append)
    assert ctx.metrics["paused"]["after"] == "georef"
    assert any(e.data.get("paused") for e in events)
    st = {s["stage"]: s["done"] for s in project.status()}
    assert st["sfm"] and st["georef"] and not st["adjust"] and not st["dense"]
    # marks of one point in two photos: the next run goes on with the adjustment on the points
    (root / "topolux.toml").write_text(toml.replace('file = "gcp.csv"\n', 'file = "gcp.csv"\nobservations = '
                                                                                '"gcp_obs.csv"\n'))
    project = Project(root / "topolux.toml")
    assert project.pause_reason() is None
    # never: runs through without marks
    project.config.control.observations = None
    project.config.control.pause = "never"
    assert project.pause_reason() is None
