"""Seamline editing: the source map, areas given to a chosen photo and rebuilding only the changed tiles."""

import json

import numpy as np
import pytest

pytest.importorskip("pyproj")

import topolux  # noqa: E402
from synthetic import E0, N0, FakeSfm, make_scene  # noqa: E402
from test_pipeline_e2e import write_config  # noqa: E402
from topolux.core.registry import SFM_BACKENDS  # noqa: E402
from topolux.raster import seams  # noqa: E402
from topolux.raster.geotiff import read_geotiff  # noqa: E402


@pytest.fixture(scope="module")
def survey(tmp_path_factory):
    root = tmp_path_factory.mktemp("seams")
    scene = make_scene(root)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(root, ortho_resolution=0.05)
    with open(root / "topolux.toml", "a") as fh:
        fh.write("tile_size = 256\n")  # [compute] is the last section: several orthomosaic tiles
    project = topolux.Project(root)
    ctx = project.run(until="ortho")
    return root, scene, project, ctx


def _cells(geo, x, y):
    return int((geo.y_top - (N0 + y)) / geo.res), int((E0 + x - geo.x_left) / geo.res)


def test_source_map_names_the_best_photo(survey):
    root, scene, project, ctx = survey
    src, geo = read_geotiff(ctx.artifacts["ortho_sources"])
    rgba, _ = read_geotiff(ctx.artifacts["ortho"])
    names = json.loads((ctx.artifacts["ortho_sources"].parent / seams.NAMES_FILE).read_text())["photos"]
    assert sorted(names) == sorted(scene.names)
    assert src.shape == rgba.shape[:2] and src.dtype == np.uint16
    assert np.array_equal(src > 0, rgba[:, :, 3] > 0)  # every coloured cell has its photo
    assert len(np.unique(src[src > 0])) == len(names)  # each of the nine photos is best somewhere
    # the photo straight above a point is the best one there (photos are 14 m apart, starting at 0)
    for k, name in enumerate(scene.names):
        r, c = _cells(geo, 14.0 * (k % 3) + 1.0, 14.0 * (k // 3) + 1.0)
        if 0 <= r < src.shape[0] and 0 <= c < src.shape[1] and src[r, c]:
            assert names[src[r, c] - 1] == name
    sm = seams.SourceMap(ctx.artifacts["ortho_sources"])
    assert sm.photo_at(E0 + 14.5, N0 + 14.5) == scene.names[4]
    assert seams.seam_mask(src).any()
    assert ctx.metrics["ortho"]["images_used"] == len(names)


def test_photos_at_ranks_by_distance_from_the_centre(survey):
    root, scene, project, ctx = survey
    from topolux.core.model import Reconstruction

    recon = Reconstruction.load(ctx.artifacts["oriented"])
    got = seams.photos_at(recon, E0 + 14.0, N0 + 14.0, 2.0)
    assert got[0].name == scene.names[4] and len(got) >= 5
    assert all(a.score <= b.score for a, b in zip(got, got[1:]))


def test_edit_gives_the_area_to_the_chosen_photo_and_rebuilds_only_its_tiles(survey):
    root, scene, project, ctx = survey
    before, geo = read_geotiff(ctx.artifacts["ortho"])
    src0, _ = read_geotiff(ctx.artifacts["ortho_sources"])
    names = json.loads((ctx.artifacts["ortho_sources"].parent / seams.NAMES_FILE).read_text())["photos"]
    full = ctx.metrics["ortho"]["tiles_rebuilt"]
    assert full >= 4 and not ctx.metrics["ortho"]["incremental"]
    # around the middle of the second photo of the first row, take the first photo instead
    ring = [(E0 + 12.0, N0 + 1.0), (E0 + 16.0, N0 + 1.0), (E0 + 16.0, N0 + 5.0), (E0 + 12.0, N0 + 5.0)]
    seams.save_edits(project.config, [seams.SourceEdit(scene.names[0], ring)])
    ctx2 = project.run(until="ortho")
    m = ctx2.metrics["ortho"]
    assert m["incremental"] and 0 < m["tiles_rebuilt"] < full and m["edited_areas"] == 1
    src, _ = read_geotiff(ctx2.artifacts["ortho_sources"])
    after, _ = read_geotiff(ctx2.artifacts["ortho"])
    (r0, c0), (r1, c1) = _cells(geo, 12.2, 4.8), _cells(geo, 15.8, 1.2)
    inside = src[r0:r1, c0:c1]
    assert inside.size and (inside == names.index(scene.names[0]) + 1).mean() > 0.95
    assert (src0[r0:r1, c0:c1] == names.index(scene.names[1]) + 1).mean() > 0.5  # it was another photo before
    # far from the edit nothing changed
    far = (slice(0, 60), slice(src.shape[1] - 60, src.shape[1]))
    assert np.array_equal(after[far], before[far]) and np.array_equal(src[far], src0[far])
    # the incremental result equals a full rebuild with the same edit
    ctx3 = project.run(until="ortho", force=("ortho",))
    assert not ctx3.metrics["ortho"]["incremental"]
    full_src, _ = read_geotiff(ctx3.artifacts["ortho_sources"])
    full_rgba, _ = read_geotiff(ctx3.artifacts["ortho"])
    assert np.array_equal(full_src, src) and np.array_equal(full_rgba, after)
    # removing the edit brings the first result back, again tile by tile
    seams.save_edits(project.config, [])
    ctx4 = project.run(until="ortho")
    assert ctx4.metrics["ortho"]["incremental"]
    back, _ = read_geotiff(ctx4.artifacts["ortho_sources"])
    assert np.array_equal(back, src0)


def test_edits_file_round_trip(tmp_path):
    e = seams.SourceEdit("A.JPG", [(0, 0), (10, 0), (10, 10), (0, 10), (0, 0)], [[(2, 2), (4, 2), (4, 4)]])
    p = seams.write_edits(tmp_path / "e.geojson", [e, seams.SourceEdit("B.JPG", [(5, 5), (6, 5), (6, 6)])],
                          "EPSG:32635")
    got, crs = seams.read_edits(p)
    assert crs == "EPSG:32635" and [g.photo for g in got] == ["A.JPG", "B.JPG"]
    assert got[0].key() == e.key() and got[0].area() == pytest.approx(100 - 2)
    with pytest.raises(ValueError):
        seams.SourceEdit("", [(0, 0), (1, 0), (1, 1)])
    with pytest.raises(ValueError):
        seams.SourceEdit("A.JPG", [(0, 0), (1, 0)])
    # a later edit wins where two overlap; photos not in the model are left out
    grid = seams.forced_sources(got + [seams.SourceEdit("C.JPG", [(0, 0), (3, 0), (3, 3)])], {"A.JPG": 3, "B.JPG": 7},
                                0.0, 10.0, 1.0, 10, 10)
    assert grid[9, 0] == 3 and grid[4, 5] == 7 and grid[0, 9] == 3 and grid[6, 3] == -1  # hole stays free
    assert seams.forced_sources(got, {"A.JPG": 3}, 100.0, 110.0, 1.0, 10, 10) is None


def test_cli_and_python_api(survey, capsys):
    from topolux.cli import main

    root, scene, project, ctx = survey
    cfg = str(root / "topolux.toml")
    assert main(["seams", "photos", str(E0 + 14.0), str(N0 + 14.0), "-c", cfg]) == 0
    out = capsys.readouterr().out
    assert f"the orthomosaic takes {scene.names[4]}" in out and out.count(".JPG") >= 5
    # give a small area near the last photo to the second best photo there
    second = project.photos_at(E0 + 23.0, N0 + 21.0)[1].name
    assert second != project.source_photo_at(E0 + 23.0, N0 + 21.0)
    corners = [f"{E0 + x},{N0 + y}" for x, y in ((20, 19), (25, 19), (25, 23), (20, 23))]
    assert main(["seams", "add", second, "--polygon", *corners, "-c", cfg]) == 0
    with pytest.raises(ValueError):
        project.add_source_edit("NOT_A_PHOTO.JPG", [(0, 0), (1, 0), (1, 1)])
    assert [e.photo for e in project.source_edits()] == [second]
    assert main(["seams", "list", "-c", cfg]) == 0
    assert second in capsys.readouterr().out
    assert main(["seams", "apply", "-c", cfg]) == 0
    assert "tiles rebuilt" in capsys.readouterr().out
    assert project.source_photo_at(E0 + 23.0, N0 + 21.0) == second
    assert main(["seams", "remove", "1", "-c", cfg]) == 0
    assert project.source_edits() == []
    assert main(["seams", "add", scene.names[0], "-c", cfg]) == 1  # no polygon given


def test_map_page_seamlines_panel(survey):
    qt = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = qt.QApplication.instance() or qt.QApplication([])
    from topolux.gui import i18n, theme
    from topolux.gui.mapview import MapPage

    i18n.set_language("en")
    theme.apply(app, "dark")
    root, scene, project, ctx = survey
    project.clear_source_edits()
    project.run(until="ortho")
    page = MapPage()
    page.set_outputs(project.outputs(), root / "out", project)
    page.measure_btn.setChecked(True)
    page.seams_btn.setChecked(True)  # one panel at a time, and the orthomosaic is shown
    p = page.seams
    assert not p.isHidden() and page.panel.isHidden() and page.layer_pick.currentData() == "ortho"
    assert p.overlay.isVisible() and not p.overlay.pixmap().isNull()
    p._moved(E0 + 14.5, N0 + 14.5, None)
    assert scene.names[4] in p.under.text()
    assert not p.rebuild_btn.isEnabled()  # nothing to update
    p.draw_btn.click()
    assert page.view.tool == "polygon"
    for x, y in ((12.0, 12.0), (16.0, 12.0), (16.0, 16.0), (12.0, 16.0)):
        page.view.add_vertex(E0 + x, N0 + y)
    page.view.finish_sketch()
    names = [p.choices.item(k).data(0x0100) for k in range(p.choices.count())]
    assert names[0] == scene.names[4] and len(names) >= 4
    assert p.choices.currentItem().data(0x0100) != scene.names[4]  # the best photo but the current one
    chosen = p.choices.currentItem().data(0x0100)
    assert p.use_choice()
    assert [e.photo for e in project.source_edits()] == [chosen] and p.list.count() == 1
    assert any(sh.get("label", "").endswith(chosen) for sh in p.shapes())
    asked = []
    p.rebuild_requested.connect(lambda: asked.append(True))
    assert p.rebuild_btn.isEnabled()
    p.rebuild_btn.click()
    assert asked
    project.run(until="ortho")
    page.set_outputs(project.outputs(), root / "out", project)
    assert not p.pending_changes() and not p.rebuild_btn.isEnabled()
    p.list.setCurrentRow(0)
    p.remove_selected()
    assert project.source_edits() == [] and p.rebuild_btn.isEnabled()
    page.seams_btn.setChecked(False)
    assert not p.overlay.isVisible() and p.shapes() == []
