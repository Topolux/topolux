"""Desktop interface: generated settings form and a full run, headless."""

import os

import pytest
from topolux.core.config import Config
from topolux.gui import fields as F

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def test_field_specs_cover_config():
    specs = F.field_specs()
    assert set(specs) == {k for k in Config.model_fields if k != "base_dir"}
    by_key = {s.key: s for v in specs.values() for s in v}
    assert by_key["dsm.resolution"].kind == "float" and by_key["dsm.resolution"].optional
    assert by_key["positions.source"].choices == ("exif", "file", "gnss", "none")
    assert by_key["project.images"].kind == "path" and by_key["project.images"].folder
    assert by_key["mesh.backend"].kind == "plugin" and "dsm" in F.plugin_choices(by_key["mesh.backend"])
    assert "auto" in F.plugin_choices(by_key["dense.backend"]) and "hybrid" in F.plugin_choices(by_key["dense.backend"])
    assert F.plugin_choices(by_key["mesh.backend"])[0] == "auto"
    rig = F.plugin_choices(by_key["rig.preset"])
    assert rig[0] == "" and "oblique-5x45" in rig and "dji-m3e-oblique" in rig
    assert by_key["rig.mode"].choices == ("auto", "on", "off") and by_key["rig.preset"].label == "Rig preset"
    assert "GSD" in by_key["dsm.resolution"].help or "ground sampling" in by_key["dsm.resolution"].help
    assert all(f"{a}.{b}" in by_key for a, b in F.BASIC)
    up = by_key["adjust.use_positions"]  # bool | "auto" becomes a choice
    assert up.kind == "choice" and up.choices == ("auto", "true", "false")
    assert F.with_value(Config(), up.key, "false").adjust.use_positions is False
    assert F.to_text(up, True) == "true"
    assert by_key["gnss.solver"].kind == "plugin" and "pride_pppar" in F.plugin_choices(by_key["gnss.solver"])
    ev = by_key["gnss.events"]
    assert ev.kind == "list"
    assert F.with_value(Config(), ev.key, F.from_text(ev, "a.MRK, b.MRK")).gnss.events[1].name == "b.MRK"


def test_values_roundtrip_and_validation(tmp_path):
    cfg = Config()
    cfg.base_dir = tmp_path
    by_key = {s.key: s for v in F.field_specs().values() for s in v}
    s = by_key["dsm.resolution"]
    assert F.from_text(s, "") is None and F.from_text(s, "0.05") == 0.05
    new = F.with_value(cfg, "dsm.resolution", 0.05)
    assert new.dsm.resolution == 0.05 and new.base_dir == tmp_path and cfg.dsm.resolution is None
    lst = by_key["project.image_extensions"]
    assert F.from_text(lst, F.to_text(lst, [".jpg", ".tif"])) == [".jpg", ".tif"]
    with pytest.raises(ValueError, match="compute.threads"):
        F.with_value(cfg, "compute.threads", -1)
    with pytest.raises(ValueError):
        F.config_from_toml("[dsm]\nresolution = 'x'\n", tmp_path)
    assert F.config_from_toml("[dsm]\nresolution = 0.2\n", tmp_path).dsm.resolution == 0.2
    assert F.relative_path(tmp_path / "a" / "b", tmp_path).as_posix() == "a/b"


@pytest.fixture
def qapp(tmp_path_factory):
    qt = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6.QtCore import QSettings

    # keep the recent-projects list and timings of the tests out of the user's settings
    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("qsettings")))
    app = qt.QApplication.instance() or qt.QApplication([])
    from topolux.gui import i18n, theme

    i18n.set_language("en")
    theme.apply(app, "dark")
    return app


def _wait(app, cond, timeout=60.0):
    import time

    end = time.monotonic() + timeout
    while not cond() and time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)
    app.processEvents()
    return cond()


def test_window_runs_project(qapp, tmp_path):
    from synthetic import FakeSfm, make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.registry import SFM_BACKENDS
    from topolux.gui.window import MainWindow

    scene = make_scene(tmp_path)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(tmp_path, ortho_resolution=0.25)
    win = MainWindow(tmp_path / "topolux.toml", check_colmap=False)
    assert len(win.process.rows) >= 10
    # an edit in the form changes the config and marks the project changed
    ed = win.settings.editors["mesh.max_faces"][0]
    ed.w.setText("20000")
    ed.w.editingFinished.emit()
    assert win.project.config.mesh.max_faces == 20000 and win.dirty
    ed.w.setText("-")
    ed.w.editingFinished.emit()
    assert win.project.config.mesh.max_faces == 20000  # bad text is not applied
    win.run()
    assert win.job is not None and not win.settings.isEnabled()
    assert _wait(qapp, lambda: win.job is None)
    assert not win.dirty  # saved before the run
    assert "max_faces = 20000" in (tmp_path / "topolux.toml").read_text()
    for name in ("sfm", "dsm", "ortho", "mesh", "report"):
        assert win.stage_state(name) == "done", name
    assert win.overall.value() == 1000
    assert win.outputs.count() > 5 and win.preview_pick.count() >= 3
    assert win.a_report.isEnabled()
    assert "Finished" in win.step_label.text()
    # second run: everything is up to date
    win.run()
    assert _wait(qapp, lambda: win.job is None)
    assert win.stage_state("mesh") == "skipped"
    win.dirty = False
    win.close()


def test_window_stop(qapp, tmp_path):
    import time

    from topolux.core.pipeline import BaseStage
    from topolux.gui.window import MainWindow

    class Slow(BaseStage):
        name = "slow_gui"
        provides = ("slow_gui",)

        def run(self, ctx):
            for i in range(200):
                ctx.progress(i / 200)
                time.sleep(0.01)
            return {}

    (tmp_path / "topolux.toml").write_text('[project]\nimages = "."\n')
    win = MainWindow(tmp_path / "topolux.toml", check_colmap=False)
    win.project._pipeline = None
    from topolux.core.pipeline import Pipeline

    win.project._pipeline = Pipeline(win.project.config, [Slow()])
    win._fill_stages()
    win.run()
    assert _wait(qapp, lambda: win.stage_state("slow_gui") == "running", 10)
    win.stop()
    assert _wait(qapp, lambda: win.job is None, 10)
    assert win.stage_state("slow_gui") == "cancelled"
    assert "Stopped" in win.step_label.text()
    win.close()


def test_control_page_marks_points(qapp, tmp_path):
    """Import the surveyed points, align up to georeferencing and mark them where they are expected."""
    import shutil

    import numpy as np
    from synthetic import CRS, FakeSfm, make_scene
    from test_pipeline_e2e import write_config
    from topolux.core.registry import SFM_BACKENDS
    from topolux.gui.window import MainWindow
    from topolux.io.control import read_control

    scene = make_scene(tmp_path)
    FakeSfm.scene = scene
    SFM_BACKENDS.register("fake")(FakeSfm)
    write_config(tmp_path)
    text = (tmp_path / "topolux.toml").read_text()
    text = text.replace('file = "gcp.csv"\nobservations = "gcp_obs.csv"\n', "")
    (tmp_path / "topolux.toml").write_text(text)
    shutil.move(tmp_path / "gcp.csv", tmp_path / "survey.csv")
    win = MainWindow(tmp_path / "topolux.toml", check_colmap=False)
    win.show_page("control")
    page = win.control
    assert win.current_page() == "control" and not page.session.points
    page.import_points(tmp_path / "survey.csv", CRS)
    assert page.table.rowCount() == 6 and page.session.crs == CRS
    assert win.project.config.control.file.name == "control_points.csv"
    assert (tmp_path / "control_points.csv").is_file()
    assert 'file = "control_points.csv"' in (tmp_path / "topolux.toml").read_text()
    # no GPS tags in these photos: before aligning, every photo is listed without an expected position,
    # and the line above the list says why
    page.wait_metadata()
    assert page.photos.count() == 9 and not page.view.guess.isVisible()
    assert "no GPS positions" in page.photo_note.text() and page.photo_note.isVisibleTo(page)
    page.align_btn.click()
    assert win.job is not None and win.run_until == "georef"
    assert _wait(qapp, lambda: win.job is None)
    assert win.stage_state("georef") == "done" and win.stage_state("dsm") != "done"
    assert page.session.recon is not None and page.realign_btn.isVisibleTo(page)
    truth = {(o.point, o.image): o.uv for o in read_control(tmp_path / "survey.csv", tmp_path / "gcp_obs.csv",
                                                              crs=CRS).observations}
    page.select_point("G1")
    assert page.point == "G1" and page.view.guess.isVisible()
    assert not page.photo_note.isVisibleTo(page)
    for _ in range(2):
        img = page.image
        g = page.view.guess.pos()
        assert np.hypot(g.x() - truth[("G1", img)][0], g.y() - truth[("G1", img)][1]) < 0.1
        page.view.placed.emit(g.x(), g.y())
        assert page.session.marks[("G1", img)] == pytest.approx((g.x(), g.y()))
        assert page.image != img  # the next photo opens
    page.remove_mark()  # nothing marked in the open photo: no change
    assert len(page.session.marks_of("G1")) == 2
    page.set_role("G2", "cp")
    cs = read_control(tmp_path / "control_points.csv", tmp_path / "control_marks.csv", crs=CRS)
    assert cs.points["G2"].role == "cp" and len([o for o in cs.observations if o.point == "G1"]) == 2
    # a manual tie point: no coordinates, its role fixed, marked like any other point
    assert page.tie_btn.isEnabled()
    name = page.add_tie_point()
    assert name == "MTP1" and page.point == "MTP1" and page.table.rowCount() == 7
    from PySide6.QtCore import Qt

    row = next(i for i in range(7) if page.table.item(i, 0).data(Qt.UserRole) == "MTP1")
    combo = page.table.cellWidget(row, 1)
    assert combo.currentData() == "mtp" and not combo.isEnabled()
    img = page.image
    page.view.placed.emit(100.0, 120.0)
    assert page.session.marks[("MTP1", img)] == pytest.approx((100.0, 120.0))
    cs = read_control(tmp_path / "control_points.csv", tmp_path / "control_marks.csv", crs=CRS)
    assert cs.points["MTP1"].role == "mtp" and cs.tie_points == ["MTP1"]
    win.dirty = False
    win.close()


def test_window_shows_a_run_in_parts(qapp, tmp_path):
    """A run in parts replaces the step list with split, parts and merge, and names the part and its step."""
    from topolux.core.events import Event
    from topolux.gui import i18n
    from topolux.gui.window import MainWindow

    (tmp_path / "topolux.toml").write_text('[project]\nimages = "."\n')
    win = MainWindow(tmp_path / "topolux.toml", check_colmap=False)
    parts = {"images": 600, "image_size": [5472, 3648], "estimate_gb": 30.0, "budget_gb": 12.0, "per_part": 120,
             "reason": "needs more memory than allowed"}
    win._on_event(Event("run_start", None, 0.0, data={"stages": ["split", "submodels", "merge"], "parts": parts}))
    assert list(win.process.rows) == ["split", "submodels", "merge"]
    assert all(win.stage_state(s) == "pending" for s in ("split", "submodels", "merge"))
    win._on_event(Event("stage_start", "split", 0.0))
    win._on_event(Event("stage_done", "split", 1 / 3, data={"seconds": 2.0}))
    win._on_event(Event("stage_start", "submodels", 1 / 3))
    win._on_event(Event("stage_progress", "submodels", 0.25, "part 2 of 4: dense: pair 3 of 9",
                        data={"part_stage": "dense", "part_message": "pair 3 of 9", "part": 2, "parts": 4}))
    assert win.stage_state("split") == "done" and win.stage_state("submodels") == "running"
    assert win.step_label.text() == "Process the parts: Part 2 of 4: Dense point cloud: pair 3 of 9"
    i18n.set_language("tr")
    try:
        win._on_event(Event("stage_progress", "submodels", 0.3, "",
                            data={"part_stage": "sfm", "part_message": "", "part": 3, "parts": 4}))
        assert win.step_label.text() == "Parçaları işleme: Parça 3/4: Hizalama"
    finally:
        i18n.set_language("en")
    win.dirty = False
    win.close()


def test_memory_settings_in_the_form():
    by_key = {s.key: s for v in F.field_specs().values() for s in v}
    assert by_key["compute.split"].choices == ("auto", "off")
    assert by_key["compute.max_memory_gb"].label.startswith("Memory limit")
    assert ("compute", "max_memory_gb") in F.BASIC
    assert by_key["dense.sgm_matcher"].choices == ("auto", "opencv", "census")
    fmt = by_key["cloud.formats"]
    assert fmt.kind == "list" and fmt.choices == ("copc", "laz")
    assert F.with_value(Config(), fmt.key, F.from_text(fmt, "copc, laz")).cloud.formats == ["copc", "laz"]
    with pytest.raises(ValueError):
        F.with_value(Config(), fmt.key, F.from_text(fmt, "e57"))
