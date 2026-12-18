"""Output folders of Topolux projects never come back as input photos or videos."""

import json
from pathlib import Path

from topolux.api import Project
from topolux.core.outputs import MARK, is_output_dir, mark_output, walk_files
from topolux.gui.scan import list_images, list_videos
from topolux.stages.importer import project_images


def _touch(path: Path, data: bytes | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if data is not None else str(path).encode())  # no two files alike
    return path


def _video_project(root: Path, extra: str = "") -> Project:
    """Project in the photo folder itself: one video, its key frames in video_clip/, results in topolux_out/."""
    _touch(root / "clip.mp4")
    for k in range(3):
        _touch(root / "video_clip" / f"clip_{k:04d}.jpg")
    (root / "topolux.toml").write_text(f'[project]\nimages = "."\nworkdir = "topolux_out"\n{extra}'
                                       '[video]\nscan = true\n')
    return Project(root / "topolux.toml")


def _leave_dense_copies(workdir: Path) -> None:
    """What a dense step that stopped half way leaves: undistorted copies of the key frames."""
    for k in range(3):
        _touch(workdir / "dense" / "work" / "colmap_dense" / "images" / "video_clip" / f"clip_{k:04d}.jpg")
    _touch(workdir / "submodels" / "sm_000" / "out" / "ortho" / "tile_0.tif")


def _names(paths, root):
    return sorted(p.relative_to(root).as_posix() for p in paths)


def test_rerun_after_a_stopped_dense_step_keeps_the_same_photos(tmp_path):
    proj = _video_project(tmp_path)
    first = project_images(proj.config)
    assert _names(first, tmp_path) == [f"video_clip/clip_{k:04d}.jpg" for k in range(3)]
    _leave_dense_copies(tmp_path / "topolux_out")  # not even marked: it is this project's output folder
    assert project_images(proj.config) == first


def test_recursive_search_skips_the_output_folder(tmp_path):
    proj = _video_project(tmp_path, "recursive = true\n")
    _leave_dense_copies(tmp_path / "topolux_out")
    assert _names(project_images(proj.config), tmp_path) == [f"video_clip/clip_{k:04d}.jpg" for k in range(3)]


def test_old_output_folder_of_another_run_is_skipped(tmp_path):
    """Results moved elsewhere: the folder left in the photo folder has a run record and no marker."""
    proj = _video_project(tmp_path.joinpath("p"), "")
    proj.config.project.workdir = Path("../elsewhere")
    old = tmp_path / "p" / "topolux_out"
    _leave_dense_copies(old)
    (old / "manifest.json").write_text(json.dumps({"stages": {}}))
    assert not (old / MARK).exists() and is_output_dir(old)
    assert _names(project_images(proj.config), tmp_path / "p") == [f"video_clip/clip_{k:04d}.jpg" for k in range(3)]


def test_marked_folders_of_other_projects_are_skipped(tmp_path):
    _touch(tmp_path / "a.jpg")
    _touch(tmp_path / "flight" / "b.jpg")
    other = tmp_path / "flight" / "results"
    _touch(other / "c.jpg")
    _touch(other / "walk.mp4")
    mark_output(other)
    assert _names(list_images(tmp_path, recursive=True), tmp_path) == ["a.jpg", "flight/b.jpg"]
    assert list_videos(tmp_path, recursive=True) == []
    assert _names(walk_files(other, True), other) == [MARK, "c.jpg", "walk.mp4"]  # asked for: read


def test_other_programs_manifest_is_not_a_marker(tmp_path):
    d = tmp_path / "set"
    _touch(d / "manifest.json", b'{"files": []}')
    _touch(d / "x.jpg")
    assert not is_output_dir(d)
    assert _names(list_images(tmp_path, recursive=True), tmp_path) == ["set/x.jpg"]


def test_pipeline_marks_its_output_folder(tmp_path):
    proj = _video_project(tmp_path)
    from topolux.core.pipeline import Pipeline

    pipe = Pipeline(proj.config)
    pipe._save_manifest(pipe.load_manifest())
    assert (tmp_path / "topolux_out" / MARK).is_file()
