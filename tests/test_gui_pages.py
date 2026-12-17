"""Desktop interface pages: presets, survey scan, wizard, 3D view, results, start page and translations."""

import ast
import json
import os
from pathlib import Path

import numpy as np
import pytest
from topolux.core.config import Config

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

GUI = Path(__file__).resolve().parents[1] / "python" / "topolux" / "gui"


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


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    from topolux.sample import SampleSpec, make_sample

    root = tmp_path_factory.mktemp("sample")
    make_sample(root, SampleSpec(nx=3, ny=3, width=640, height=480, focal_px=700.0), threads=2)
    return root


def _literals(node) -> str | None:
    """The text of a string literal, also when it is split over several lines."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        a, b = _literals(node.left), _literals(node.right)
        return None if a is None or b is None else a + b
    return None


def test_every_text_has_a_turkish_translation():
    pytest.importorskip("PySide6")
    from topolux.gui import presets
    from topolux.gui.lang_tr import TR

    texts = set()
    for py in GUI.glob("*.py"):
        if py.name == "lang_tr.py":
            continue
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "tr" and node.args:
                t = _literals(node.args[0])
                if t is not None:
                    texts.add(t)
            # survey warnings are (text, fields) pairs translated later
            if (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "append" and node.args
                    and isinstance(node.args[0], ast.Tuple) and len(node.args[0].elts) == 2):
                t = _literals(node.args[0].elts[0])
                if t is not None and isinstance(node.args[0].elts[1], ast.Dict):
                    texts.add(t)
    texts |= {p.title for p in presets.PRESETS.values()} | {p.summary for p in presets.PRESETS.values()}
    texts |= {t for _, t in presets.OUTPUTS}
    texts |= {t for _, t, _ in presets.MODES} | {d for _, _, d in presets.MODES}
    from topolux import scenarios

    for sc in scenarios.BUILTIN.values():
        texts |= {sc.title, sc.summary, *sc.hints} | ({sc.needs} if sc.needs else set())
    from topolux.check import MESSAGES, NOTES
    from topolux.gui import check_card, fields, measure_panel, process, volume_card

    texts |= set(fields.SECTION_TITLES.values()) | set(fields.LABELS.values())
    texts |= {t for t, _ in process.STAGE_TITLES.values()} | {d for _, d in process.STAGE_TITLES.values()}
    texts |= {t for _, t in volume_card.BASES} | set(volume_card.COLUMNS)
    texts |= set(check_card.COLUMNS) | set(MESSAGES.values()) | set(NOTES.values())
    texts |= {t for _, t, _ in measure_panel.TOOLS} | {h for _, _, h in measure_panel.TOOLS}
    texts |= {lab for lab, _, _ in measure_panel.ROWS.values()} | set(measure_panel.KIND_TITLES.values())
    texts |= {lab for _, lab, _ in measure_panel.PROFILE_ROWS}
    from topolux.gui import digitize_panel

    texts |= {t for _, t in digitize_panel.GEOMETRY_TITLES} | {t for _, t in digitize_panel.COLORS}
    texts |= {t for _, t in digitize_panel.FIELD_TYPES} | set(digitize_panel.HINTS.values())
    texts |= set(digitize_panel.RASTER_TITLES.values()) | {digitize_panel.IMPORT_FILTER}
    from topolux.gui import draw_page

    texts |= set(draw_page.GEOMETRY.values()) | set(draw_page.ROOF_TITLES.values())
    texts |= set(draw_page.STATUS_TITLES.values())
    missing = sorted(t for t in texts if t not in TR)
    assert not missing, missing
    for en, tr_text in TR.items():  # the same {fields} on both sides
        import string

        fields = {f for _, f, _, _ in string.Formatter().parse(en) if f}
        assert fields == {f for _, f, _, _ in string.Formatter().parse(tr_text) if f}, en


def test_language_switch():
    from topolux.gui import i18n

    try:
        i18n.set_language("tr")
        assert i18n.tr("Start processing") == "İşlemi başlat"
        assert i18n.tr("{n} photos from {f}", n=3, f="x") == "x klasöründen 3 fotoğraf"
        assert i18n.tr("Some text nobody translated") == "Some text nobody translated"
        assert i18n.number(12345) == "12 345"
        i18n.set_language("en")
        assert i18n.tr("Start processing") == "Start processing" and i18n.number(12345) == "12,345"
        assert i18n.duration(75) == "1 min 15 s"
    finally:
        i18n.set_language("en")


def test_presets_roundtrip():
    from topolux.gui import presets

    cfg = Config()
    for name in presets.PRESET_ORDER:
        cfg = presets.apply_preset(cfg, name)
        assert presets.current_preset(cfg) == name
    cfg = presets.set_output(cfg, "mesh", False)
    assert presets.outputs_enabled(cfg)["mesh"] is False
    from topolux.gui import fields as F

    cfg = F.with_value(cfg, "sfm.max_num_features", 1234)
    assert presets.current_preset(cfg) == "custom"


def test_guess_control_crs():
    pytest.importorskip("pyproj")
    from topolux.georef.crs import transform
    from topolux.gui import scan

    gps = [(41.10 + 0.0005 * i, 29.02 + 0.0005 * j) for i in range(3) for j in range(3)]
    llh = np.array([(a, b, 0.0) for a, b in gps[:4]])
    for code in ("EPSG:32635", "EPSG:5254"):
        pts = transform(llh, "EPSG:4979", code)
        assert scan.guess_control_crs(pts + 2.0, gps) == code
    assert scan.guess_control_crs(np.array([(41.1003, 29.0204, 50.0)]), gps) == "EPSG:4326"
    assert scan.guess_control_crs(np.array([(1e6, 1e6, 0.0)]), gps) is None
    assert scan.guess_control_crs(np.zeros((0, 3)), gps) is None


def test_scan_and_create_project(sample, tmp_path):
    pytest.importorskip("pyproj")
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)  # the wizard module is a Qt page
    import topolux
    from topolux.gui import scan
    from topolux.gui.wizard import create_project

    s = scan.scan_folder(sample / "images")
    assert s.count == 9 and s.with_gps == 9 and s.gps
    assert s.control is not None and s.control.name == "gcp.csv"
    assert s.control_crs is not None
    folder = tmp_path / "proj"
    p = create_project(folder, sample / "images", "Demo", crs="EPSG:5254", control=s.control,
                       observations=s.observations, preset="fast", outputs={"mesh": False},
                       control_crs=s.control_crs)
    proj = topolux.Project(p)
    assert proj.config.project.name == "Demo"
    assert proj.config.crs.target == "EPSG:5254"
    assert proj.config.control.crs == s.control_crs
    assert proj.config.mesh.enabled is False
    with pytest.raises(FileExistsError):
        create_project(folder, sample / "images", "Again")
    create_project(folder, sample / "images", "Again", overwrite=True)
    assert topolux.Project(p).config.project.name == "Again"


def test_render_points():
    pytest.importorskip("PySide6.QtCore", exc_type=ImportError)
    from topolux.gui.viewer3d import render

    rng = np.random.default_rng(1)
    xyz = rng.uniform(-10, 10, (5000, 3)).astype(np.float32)
    rgb = np.full((5000, 3), 200, np.uint8)
    img, depth = render(xyz, rgb, np.array([0.0, -40.0, 20.0]), np.zeros(3), 160, 120)
    assert img.shape == (120, 160, 3) and depth.shape == (120, 160)
    assert (img.reshape(-1, 3).max(1) > 100).sum() > 500  # points drawn
    assert np.isfinite(depth).sum() > 500


def test_report_page(qapp, tmp_path):
    from topolux.gui.report_page import ReportPage

    rep = {
        "created": "2026-12-12", "version": "1.2.0",
        "metrics": {
            "import": {"images": 10}, "sfm": {"registered": 9, "reprojection_px": {"rms": 0.6}},
            "adjust": {"gcp_stats": {"n": 4, "rmse_xy": 0.021, "rmse_z": 0.034},
                       "cp_stats": {"n": 2, "rmse_xy": 0.04, "rmse_z": 0.05}},
            "dsm": {"gsd_m": 0.02, "resolution_m": 0.04, "area_m2": 12_500.0, "z_min": 10.0, "z_max": 42.0},
        },
        "warnings": ["Photo x.jpg was not aligned"],
        "timings": {"sfm": 30.0, "dense": 90.0},
        "georef": {"gcp_residuals": [{"name": "G1", "dx": 0.01, "dy": -0.02, "dz": 0.03, "views": 5}],
                   "cp_residuals": [{"name": "C1", "dx": 0.03, "dy": 0.01, "dz": -0.04, "views": 3}]},
    }
    (tmp_path / "report").mkdir()
    (tmp_path / "report" / "report.json").write_text(json.dumps(rep))
    page = ReportPage()
    page.set_results({"dsm": tmp_path / "dsm.tif", "report": tmp_path / "report" / "report.html"}, tmp_path)
    assert page.pdf_btn.isHidden()
    (tmp_path / "report" / "report.pdf").write_bytes(b"%PDF-1.4\n")
    page.set_results({"dsm": tmp_path / "dsm.tif", "report": tmp_path / "report" / "report.html"}, tmp_path)
    assert not page.pdf_btn.isHidden() and page.pdf_path.name == "report.pdf"
    names = [page.outputs.item(i).toolTip() for i in range(page.outputs.count())]
    assert any(n.endswith("report.pdf") for n in names)
    assert page.cards["aligned"].value.text() == "9 / 10"
    assert "1 photos could not be aligned" in page.cards["aligned"].detail.text()
    assert page.cp_table.rowCount() == 2
    assert page.outputs.count() >= 1 and not page.warn_card.isHidden()
    page.set_results({}, None)
    assert not page.empty.isHidden()


def test_start_page_recent(qapp, tmp_path):
    from topolux.gui import start

    a, b = tmp_path / "a" / "topolux.toml", tmp_path / "b" / "topolux.toml"
    for p in (a, b):
        p.parent.mkdir()
        p.write_text('[project]\nname = "x"\nimages = "."\n')
    start.remember_project(a)
    start.remember_project(b)
    assert start.recent_projects()[:2] == [b, a]
    page = start.StartPage()
    chosen = []
    page.project_chosen.connect(chosen.append)
    page.refresh()
    cards = page.findChildren(start.RecentCard)
    assert len([c for c in cards if c.parent() is not None]) >= 2
    start.forget_project(b)
    assert b not in start.recent_projects()


def test_wizard_creates_project(qapp, sample, tmp_path):
    pytest.importorskip("pyproj")
    import topolux
    from topolux.gui.wizard import NewProjectWizard

    w = NewProjectWizard()
    w.choose_images(str(sample / "images"))
    w.wait_scan()
    assert w.survey is not None and w.survey.count == 9
    w._next()  # photos
    w._next()  # location
    assert w.gcp.edit.text()  # found next to the photos
    assert w.crs.value()
    w._next()  # processing
    w.q_buttons["fast"].setChecked(True)
    w._next()  # save
    w.folder.setText(str(tmp_path / "wiz"))
    w.start_box.setChecked(False)
    w.finish()
    assert w.project_path == tmp_path / "wiz" / "topolux.toml" and not w.start_now
    proj = topolux.Project(w.project_path)
    assert proj.config.control.file is not None


def test_crs_search_and_regional():
    pytest.importorskip("pyproj")
    pytest.importorskip("PySide6")
    from topolux.gui import crs

    assert len(crs.database()) > 5000
    assert crs.search("5254")[0].code == "EPSG:5254"
    assert "EPSG:5254" in [e.code for e in crs.search("turef tm30")]
    assert "EPSG:5254" in [e.code for e in crs.search("TÜRKİYE", "projected")]
    here = crs.search("", "projected", 41.0, 29.0, here_only=True)
    assert "EPSG:5254" in [e.code for e in here] and "EPSG:2154" not in [e.code for e in here]
    reg = crs.regional(41.0, 29.0)
    assert reg[0] == "EPSG:5254" and {f"EPSG:{c}" for c in range(5253, 5260)} <= set(reg)
    assert "EPSG:32635" in reg and "EPSG:2320" in reg and "EPSG:4326" in reg
    assert crs.covers(crs.entry("EPSG:5254"), 41.0, 29.5)
    assert crs.describe("EPSG:5254") == "TUREF / TM30 (EPSG:5254)"


def test_crs_dialog_and_picker(qapp):
    pytest.importorskip("pyproj")
    from topolux.gui.crs import MORE, CrsDialog, CrsPicker

    dlg = CrsDialog(None, "EPSG:5254", 41.0, 29.0)
    assert dlg.code == "EPSG:5254" and dlg.list.currentItem().data(0x0100) == "EPSG:5254"
    dlg.search_box.setText("ED50 TM30")
    dlg._refresh()
    dlg.accept()
    assert dlg.code == "EPSG:2320"
    dlg = CrsDialog(None, None, 41.0, 29.0)
    from pyproj import CRS

    dlg.custom.setText(CRS.from_epsg(32635).to_wkt())
    dlg._use_custom()
    assert dlg.code == "EPSG:32635"  # a WKT of a known system becomes its code
    proj = "+proj=tmerc +lat_0=0 +lon_0=30.5 +k=1 +x_0=500000 +y_0=0 +ellps=GRS80 +units=m +no_defs"
    dlg = CrsDialog(None, None, 41.0, 29.0)
    dlg.custom.setText(proj)
    dlg._use_custom()
    assert dlg.code == proj
    dlg = CrsDialog(None, None)
    dlg.custom.setText("not a system")
    dlg._use_custom()
    assert dlg.code is None and dlg.custom_msg.text()

    p = CrsPicker(none_text="Same")
    got = []
    p.picked.connect(got.append)
    p.fill([("EPSG:5254", "TUREF")], None, 41.0, 29.0)
    assert p.findData(MORE) >= 0 and p.findData(None) >= 0 and p.value() is None
    p.setValue("EPSG:2320")
    assert got == ["EPSG:2320"] and p.currentData() == "EPSG:2320"


def test_world_outlines():
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from topolux.gui.crs import world_outlines

    coast, border = world_outlines()
    assert len(coast) > 1000 and len(border) > 200
    pts = np.concatenate([a for a, *_ in coast])
    assert pts[:, 0].min() >= -180.01 and pts[:, 0].max() <= 180.01
    assert pts[:, 1].min() >= -90.01 and pts[:, 1].max() <= 90.01
    # the Bosphorus coast is near Istanbul
    near = np.hypot(pts[:, 0] - 29.0, pts[:, 1] - 41.05) < 0.2
    assert near.any()


def test_scan_phone_folder_and_mode(tmp_path):
    import shutil

    from PIL import Image
    from topolux.gui import presets, scan

    shutil.copy(Path(__file__).parent / "data" / "phone.heic", tmp_path / "IMG_1.HEIC")
    (tmp_path / "IMG_1.MOV").write_bytes(b"live photo clip")
    Image.new("RGB", (40, 30)).save(tmp_path / "IMG_2.JPG")
    (tmp_path / "IMG_2.DNG").write_bytes(b"raw of the same shot")
    (tmp_path / "walk.mp4").write_bytes(b"a video")
    s = scan.scan_folder(tmp_path)
    assert [p.name for p in s.images] == ["IMG_1.HEIC", "IMG_2.JPG"] and s.converted == 1
    assert [p.name for p in s.videos] == ["walk.mp4"]
    assert "Apple iPhone 15 Pro" in s.cameras and scan.suggest_mode(s) == "closerange"
    drone = scan.SurveyScan(tmp_path, [tmp_path / "a.jpg"], with_gps=1)
    drone.cameras["DJI FC6310"] = 1
    assert scan.suggest_mode(drone) == "aerial"
    cfg = presets.with_mode(Config(), "closerange")
    assert cfg.mesh.backend == "poisson" and not cfg.dsm.enabled and cfg.video.scan
    back = presets.with_mode(cfg, "aerial")
    assert back.dsm.enabled and back.mesh.backend == "auto" and not back.video.scan


def test_wizard_with_videos(qapp, tmp_path):
    import topolux
    from topolux.gui.wizard import NewProjectWizard

    vids = []
    for n in ("a.mp4", "b.mov"):
        (tmp_path / n).write_bytes(b"not decoded here")
        vids.append(tmp_path / n)
    w = NewProjectWizard()
    w.choose_videos(vids)
    w.wait_scan()
    assert w.survey.count == 0 and len(w.survey.videos) == 2 and w.next_btn.isEnabled()
    assert w.mode == "closerange" and not w.switches["dsm"].isChecked() and w.switches["mesh"].isChecked()
    w._next()
    w._next()
    w._next()
    w._next()
    assert "Close range" in w.summary_text.text() and "a.mp4" in w.summary_text.text()
    w.start_box.setChecked(False)
    w.finish()
    assert w.project_path == tmp_path / "a" / "topolux.toml"
    cfg = topolux.Project(w.project_path).config
    assert cfg.project.mode == "closerange" and [p.name for p in cfg.video.files] == ["a.mp4", "b.mov"]
    assert (tmp_path / "a" / "images").is_dir() and not cfg.dsm.enabled


def test_report_page_video_frames(qapp, tmp_path):
    from PIL import Image
    from topolux.gui.report_page import ReportPage

    folder = tmp_path / "images" / "video_walk"
    folder.mkdir(parents=True)
    for k in range(9):
        Image.new("RGB", (64, 36), (k * 20, 0, 0)).save(folder / f"walk_{k * 500:08d}.jpg")
    rows = [{"video": str(tmp_path / "walk.mp4"), "folder": str(folder), "frames": 9, "duration_s": 12.0}]
    (tmp_path / "frames.json").write_text(json.dumps(rows))
    page = ReportPage()
    page.set_results({"frames": tmp_path / "frames.json"}, tmp_path)
    assert not page.frames_card.isHidden()
    thumbs = [w for w in page.frames_card.findChildren(__import__("PySide6.QtWidgets").QtWidgets.QLabel)
              if w.pixmap() is not None and not w.pixmap().isNull()]
    assert 1 <= len(thumbs) <= 6
    page.set_results({}, None)
    assert page.frames_card.isHidden()


def test_positions_card(qapp, sample, tmp_path):
    from topolux.gui.project_page import ProjectPage, parse_lever_arm

    assert parse_lever_arm("0.1, -0.2 0.3") == [0.1, -0.2, 0.3]
    assert parse_lever_arm("") == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        parse_lever_arm("1 2")
    cfg = Config.model_validate({"project": {"images": str(sample / "images")}})
    cfg.base_dir = tmp_path
    page = ProjectPage()
    seen = []
    page.changed.connect(seen.append)
    page.set_config(cfg)
    ov = page.overview
    assert ov.pos_source.currentData() == "exif" and not ov.pos_file.isVisibleTo(ov)
    (tmp_path / "ppk.csv").write_text("image,lat,lon,h\n")
    ov.pos_file.edit.setText("ppk.csv")
    ov.pos_file._typed()  # choosing a file switches the source to it
    page.set_config(seen[-1])
    assert seen[-1].positions.source == "file" and ov.pos_file.isVisibleTo(ov)
    ov.lever.setText("0.05, -0.1, 0.2")
    ov.lever.editingFinished.emit()
    assert seen[-1].positions.lever_arm == [0.05, -0.1, 0.2]
    ov.est_time.setChecked(True)
    assert seen[-1].positions.estimate_time_offset
    assert not ov.gnss_obs.isVisibleTo(ov)
    (tmp_path / "rove0010.24o").write_text("obs")
    ov.gnss_obs.edit.setText("rove0010.24o")
    ov.gnss_obs._typed()  # a receiver file switches the source to raw GNSS data
    page.set_config(seen[-1])
    assert seen[-1].positions.source == "gnss" and ov.gnss_obs.isVisibleTo(ov) and not ov.pos_file.isVisibleTo(ov)
    ov.gnss_mrk.edit.setText("flight_Timestamp.MRK")
    ov.gnss_mrk._typed()
    assert [p.name for p in seen[-1].gnss.events] == ["flight_Timestamp.MRK"]
    ov.gnss_mrk.edit.setText("")
    ov.gnss_mrk._typed()
    assert seen[-1].gnss.events == []


def test_volume_card(qapp, tmp_path):
    from topolux.gui.volume_card import VolumeCard

    calls = []

    class FakeProject:
        config = Config()

        def volume(self, path, **kw):
            calls.append((path, kw))
            return [{"polygon": "pile", "area_m2": 120.0, "cut_m3": 55.5, "fill_m3": 1.25, "net_m3": 54.25,
                     "uncertainty_m3": 2.0, "base_height_m": None}]

    card = VolumeCard()
    card.set_project(FakeProject(), {"dsm_grid": "x", "dsm": "y"})
    assert not card.isHidden()
    assert not card.base.model().item(card.base.findData("dtm")).isEnabled()  # no DTM yet
    card.calculate()
    assert not calls and card.status.text()  # no polygon file chosen
    card.path.setText(str(tmp_path / "piles.gpkg"))
    card.base.setCurrentIndex(card.base.findData("fixed"))
    card.height.setValue(12.5)
    card.calculate()
    assert calls[-1][1] == {"surface": "dsm", "base": "fixed", "base_z": 12.5}
    assert card.table.rowCount() == 1 and card.table.item(0, 4).text() == "54.2"
    card.base.setCurrentIndex(card.base.findData("file"))
    card.other.setText("old.tif")
    assert card.options() == {"surface": "dsm", "base": "surface", "base_surface": "old.tif"}
    card.set_project(None, {})
    assert card.isHidden()


# -- measuring tools (1.14.0) ---------------------------------------------------------------------------

def _measure_project(tmp_path):
    """A stand-in project: a sloping plane z = 50 + 0.1 x as DSM and 40 + 0.1 x as DTM, 100 m x 100 m."""
    from topolux.measure import Measurement, MeasurementStore, compute, export, summary
    from topolux.raster.grid import GridSpec
    from topolux.raster.volume import HeightSurface

    spec = GridSpec(1000.0, 2100.0, 0.5, 200, 200)
    x = spec.x_left + (np.arange(spec.ncols) + 0.5) * spec.res
    plane = np.tile(0.1 * (x - spec.x_left), (spec.nrows, 1)).astype(np.float32)
    surfaces = {"DSM": HeightSurface(plane + 50.0, spec, 0.0, "DSM"),
                "DTM": HeightSurface(plane + 40.0, spec, 0.0, "DTM")}
    store = MeasurementStore(tmp_path / "measurements.json", "EPSG:32635")

    class FakeProject:
        config = Config()

        def measurements(self):
            return store

        def measure(self, kind, coords, *, surface="dsm", name="", save=False, source="api", **opts):
            full = compute(kind, coords, surfaces, surface=surface, **opts)
            stored = dict(opts)
            if kind in ("distance", "area", "volume"):
                stored["surface"] = surface.upper()
            m = Measurement(kind, coords, name, stored, summary(full), source=source)
            m.details = full
            if save:
                store.add(m)
            return m

        def export_measurements(self, path, ids=None):
            return export(path, store.items, store.crs)

    return FakeProject(), store


def _height_tif(tmp_path):
    from topolux.raster.geotiff import GeoInfo, write_geotiff

    a = np.tile(np.linspace(50, 60, 200, dtype=np.float32), (200, 1))[..., None]
    tif = tmp_path / "dsm.tif"
    write_geotiff(tif, a, GeoInfo(1000.0, 2100.0, 0.5, "EPSG:32635", -9999.0))
    return tif


def test_map_sketching(qapp, tmp_path):
    from topolux.gui import data
    from topolux.gui.mapview import MapView

    view = MapView()
    view.resize(400, 300)
    assert view.set_layer(data.RasterLayer("dsm", "DSM", _height_tif(tmp_path), None))
    done = []
    view.sketch_done.connect(lambda kind, pts: done.append((kind, pts)))
    view.add_vertex(1010.0, 2090.0)  # no tool: ignored
    assert view.sketch == []
    view.set_tool("distance")
    view.add_vertex(1010.0, 2090.0)
    assert not view.finish_sketch() and not done  # one vertex is not a line
    view.add_vertex(1010.0, 2090.0)  # the same point twice counts once
    view.add_vertex(1050.0, 2090.0)
    view.add_vertex(1060.0, 2080.0)
    view.undo_vertex()
    assert view.finish_sketch()
    assert done[-1] == ("distance", [(1010.0, 2090.0), (1050.0, 2090.0)]) and view.sketch == []
    view.set_tool("area")
    for p in [(1010, 2090), (1050, 2090)]:
        view.add_vertex(*p)
    assert not view.finish_sketch()  # an area needs three
    view.cancel_sketch()
    assert view.sketch == []
    view.set_tool("point")
    view.add_vertex(1020.0, 2070.0)  # a point finishes at once
    assert done[-1] == ("point", [(1020.0, 2070.0)])
    view.set_shapes([{"kind": "area", "coords": np.array([[1010, 2090], [1050, 2090], [1050, 2050]]),
                      "label": "A", "chosen": True, "extra": []},
                     {"kind": "point", "coords": np.array([[1020, 2070]]), "label": "P", "chosen": False}])
    assert len(view._shape_items) == 4  # outline, label, dot, label
    view.fit_all()
    with pytest.raises(ValueError):
        view.set_tool("circle")
    view.set_tool(None)
    assert view.tool is None


def test_measure_panel(qapp, tmp_path):
    from topolux.gui.mapview import MapView
    from topolux.gui.measure_panel import MeasurePanel, main_figure, result_rows

    project, store = _measure_project(tmp_path)
    view = MapView()
    panel = MeasurePanel(view)
    panel.set_project(None, {})
    assert not panel.tool_buttons["distance"].isEnabled()
    panel.set_project(project, {"dsm_grid": "x"})
    assert panel.tool_buttons["distance"].isEnabled()
    assert not panel.surface.model().item(panel.surface.findData("dtm")).isEnabled()  # no DTM yet
    panel.set_project(project, {"dsm_grid": "x", "dtm_grid": "y"})

    panel.set_tool("distance")
    assert view.tool == "distance" and panel.tool_buttons["distance"].isChecked()
    view.add_vertex(1010.0, 2050.0)
    view.add_vertex(1050.0, 2050.0)
    view.finish_sketch()  # the map hands the line to the panel, which measures and saves it
    assert len(store.items) == 1 and panel.list.count() == 1
    m = panel.current
    assert m.kind == "distance" and m.source == "map" and m.result["length_2d_m"] == pytest.approx(40.0)
    assert m.result["dz_m"] == pytest.approx(4.0, abs=0.06)
    assert "40" in panel.list.item(0).text() and "40.00" in main_figure("distance", m.result)
    assert any("40" in v for _, v in result_rows("distance", m.result))

    panel.set_tool("sections")
    panel.interval.setValue(10.0)
    panel.width.setValue(8.0)
    assert panel.options("sections") == {"interval": 10.0, "width": 8.0}
    panel.measure_shape("sections", [(1010.0, 2050.0), (1050.0, 2050.0)])
    sec = panel.current
    assert sec.kind == "sections" and len(sec.details["sections"]) == 5
    assert not panel.nav.isHidden() and not panel.dxf_btn.isHidden()
    assert not panel.prev_btn.isEnabled() and panel.next_btn.isEnabled()
    panel.show_section(99)  # clipped to the last station
    assert panel.section_index == 4 and "0+040.00" in panel.section_label.text()
    assert "80.00" in panel.section_label.text()  # 10 m between DSM and DTM across an 8 m section
    shapes = panel.shapes()
    assert len(shapes) == 2 and shapes[1]["chosen"] and len(shapes[1]["extra"]) == 5
    assert panel.save_csv(tmp_path / "sec.csv").exists()
    assert panel.save_dxf(tmp_path / "sec.dxf").exists() and (tmp_path / "sec_sheet.dxf").exists()

    panel.set_tool("volume")
    panel.base.setCurrentIndex(panel.base.findData("dtm"))
    assert panel.options("volume") == {"surface": "dsm", "base": "surface", "base_surface": "dtm"}
    panel.measure_shape("volume", [(1010, 2090), (1030, 2090), (1030, 2070), (1010, 2070)])
    vol = panel.current
    assert vol.result["cut_m3"] == pytest.approx(4000.0, rel=0.01)  # 400 m² x 10 m between the models

    panel.measure_shape("area", [(1010, 2090)])  # too few vertices: the error shows, nothing is saved
    assert "Could not measure" in panel.status.text() and len(store.items) == 3

    # a saved profile is worked out again when it is chosen from the list
    panel.measure_shape("profile", [(1010.0, 2050.0), (1090.0, 2050.0)])
    pid = panel.current.id
    store.get(pid).details = None
    panel.list.setCurrentRow(0)
    panel.list.setCurrentRow(panel.list.count() - 1)
    assert panel.current.id == pid and panel.current.details["length_m"] == pytest.approx(80.0)
    assert not panel.chart.isHidden() and panel.chart.series

    out = panel.export_to(tmp_path / "all.gpkg")
    assert out is not None and out.exists()
    n = panel.list.count()
    panel.delete_current()
    assert panel.list.count() == n - 1 and panel.current is None
    panel.set_tool(None)
    assert view.tool is None


def test_profile_chart(qapp):
    from topolux.gui.measure_panel import ProfileChart

    chart = ProfileChart()
    chart.resize(320, 180)
    x = np.linspace(0, 50, 51)
    chart.set_data(x, {"DSM": 50 + 0.1 * x, "DTM": np.where(x > 20, np.nan, 40 + 0.1 * x)}, "distance (m)", [25.0])
    chart.grab()  # paints without errors
    chart.set_data(x, {"DSM": np.full_like(x, np.nan)})  # nothing to draw
    chart.grab()
    chart.clear()
    chart.grab()


def test_viewer_picking(qapp, tmp_path):
    from topolux.gui.viewer3d import ViewerPage

    project, store = _measure_project(tmp_path)
    page = ViewerPage()
    page.resize(640, 480)
    page.show()
    page.project = project
    rng = np.random.default_rng(3)
    xyz = np.column_stack([rng.uniform(-20, 20, 40000), rng.uniform(-20, 20, 40000), np.zeros(40000)])
    page._center = np.array([660_000.0, 4_540_000.0, 50.0])
    view = page.view
    view.set_cloud(xyz, np.full((len(xyz), 3), 180, np.uint8))
    view._render()
    p = view.pick(view.width() / 2, view.height() / 2)
    assert p is not None and abs(p[2]) < 0.2 and np.hypot(*(p[:2] - view.target[:2])) < 1.0
    assert view.pick(-50, -50) is None  # outside the image
    page._measure_toggled(True)
    assert view.measuring and not page.mbar.isHidden()
    view.picks += [np.array([0.0, 0.0, 0.0]), np.array([3.0, 4.0, 12.0])]
    view.picked.emit()
    assert "13.000" in page.mtext.text()
    m = page.save_measurement()
    assert m is not None and m.source == "3d" and m.result["length_3d_m"] == pytest.approx(13.0)
    assert store.items[0].coords[0, 0] == pytest.approx(660_000.0)
    page._undo_pick()
    assert len(view.picks) == 1 and page.save_btn.isEnabled() is False
    page._measure_toggled(False)
    assert view.picks == [] and page.mbar.isHidden()


def test_map_page_measuring(qapp, tmp_path):
    from topolux.gui.mapview import MapPage

    project, store = _measure_project(tmp_path)
    page = MapPage()
    page.set_outputs({"dsm": _height_tif(tmp_path), "dsm_grid": tmp_path / "dsm_grid.npy"}, tmp_path, project)
    assert page.view.raster is not None and page.panel.isHidden()
    page.measure_btn.setChecked(True)
    assert not page.panel.isHidden()
    page.panel.set_tool("area")
    for p in [(1010, 2090), (1030, 2090), (1030, 2070)]:
        page.view.add_vertex(*p)
    page.view.finish_sketch()
    assert store.items[0].result["area_2d_m2"] == pytest.approx(200.0)
    assert page.view._shape_items  # the saved area is drawn on the map
    page.measure_btn.setChecked(False)
    assert page.panel.isHidden() and page.view.tool is None


# -- vector digitizing (1.15.0) ---------------------------------------------------------------------------

def _vector_project(tmp_path):
    """A real Project on a stand-in run: the sloping DSM of the measuring tests and an NDVI map 0.1 ... 0.9 from
    west to east, beside a reflectance mosaic."""
    from topolux.api import Project
    from topolux.raster.geotiff import GeoInfo, write_geotiff
    from topolux.raster.grid import GridSpec
    from topolux.raster.volume import HeightSurface

    dsm = _height_tif(tmp_path)
    refl_dir = tmp_path / "reflectance"
    refl_dir.mkdir()
    geo = GeoInfo(1000.0, 2100.0, 0.5, "EPSG:32635", -9999.0)
    ndvi = np.tile(np.linspace(0.1, 0.9, 200, dtype=np.float32), (200, 1))[..., None]
    write_geotiff(refl_dir / "ndvi.tif", ndvi, geo)
    write_geotiff(refl_dir / "reflectance.tif", np.repeat(ndvi, 4, axis=2), geo)
    spec = GridSpec(1000.0, 2100.0, 0.5, 200, 200)
    x = spec.x_left + (np.arange(spec.ncols) + 0.5) * spec.res
    plane = np.tile(0.1 * (x - spec.x_left), (spec.nrows, 1)).astype(np.float32)
    outputs = {"dsm": dsm, "dsm_grid": tmp_path / "dsm_grid.npy", "reflectance": refl_dir / "reflectance.tif"}

    class StandIn(Project):
        def outputs(self):
            return dict(outputs)

        def _measure_frame(self):
            return (0.0, 0.0, 0.0), "EPSG:32635"

        def surfaces(self):
            return {"DSM": HeightSurface(plane + 50.0, spec, 0.0, "DSM")}

    project = StandIn(Config(base_dir=tmp_path))
    return project, outputs


def test_map_snapping_and_vertex_editing(qapp, tmp_path):
    from topolux.gui import data
    from topolux.gui.mapview import MapView

    view = MapView()
    view.resize(400, 300)
    assert view.set_layer(data.RasterLayer("dsm", "DSM", _height_tif(tmp_path), None))
    view.fit_all()
    square = np.array([[1010.0, 2090.0], [1050.0, 2090.0], [1050.0, 2050.0], [1010.0, 2050.0]])
    view.snap_targets = [(square, True)]
    view.snapping = False
    assert view.snapped(1010.2, 2089.9)[:2] == (1010.2, 2089.9)  # off: the click stays where it was
    view.snapping = True
    tol = view.snap_px * view.map_per_px()
    assert view.snapped(1010.0 + tol / 3, 2090.0 - tol / 3)[:2] == (1010.0, 2090.0)
    x, y = view.snapped(1030.0, 2090.0 + tol / 3)[:2]  # on the north edge
    assert x == pytest.approx(1030.0) and y == pytest.approx(2090.0)
    assert view.snapped(1030.0, 2070.0)[:2] == (1030.0, 2070.0)  # far from every edge
    view.set_tool("polygon")
    view.add_vertex(*view.snapped(1010.0 + tol / 4, 2090.0)[:2])
    assert view.sketch[0] == (1010.0, 2090.0)
    view.set_tool(None)

    changed = []
    view.edit_changed.connect(changed.append)
    view.begin_edit(square, True)
    assert view.edit_pts == [tuple(p) for p in square] and view.tool is None
    view.move_vertex(0, 1005.0, 2095.0)
    assert changed[-1][0] == (1005.0, 2095.0)
    view.insert_vertex(1, 1030.0, 2095.0)
    assert len(changed[-1]) == 5
    view.remove_vertex(1)
    view.remove_vertex(1)
    assert len(view.edit_pts) == 3
    view.remove_vertex(1)  # a polygon keeps three vertices
    assert len(view.edit_pts) == 3
    view.set_shapes([{"kind": "polygon", "coords": square, "holes": [square[:3] * 0 + [1020, 2080]],
                      "color": "#ff0000", "label": "", "chosen": False}])
    view.grab()
    view.end_edit()
    assert view.edit_pts is None


def test_digitize_panel(qapp, tmp_path):
    from topolux.gui.digitize_panel import DigitizePanel, keep_heights, parse_rates
    from topolux.gui.mapview import MapView

    assert parse_rates("120, 100 80") == [120.0, 100.0, 80.0]
    assert parse_rates("1,5; 2,5") == [1.5, 2.5] and parse_rates(" ") is None
    old = np.array([[0.0, 0.0, 5.0], [1.0, 0.0, 6.0]])
    assert np.allclose(keep_heights(old, [(0, 0), (2, 0)]), [[0, 0, 5], [2, 0, np.nan]], equal_nan=True)

    project, outputs = _vector_project(tmp_path)
    view = MapView()
    view.resize(500, 400)
    panel = DigitizePanel(view)
    panel.set_project(None, {})
    assert not panel.new_btn.isEnabled() and not panel.draw_btn.isEnabled()
    panel.set_project(project, outputs)
    assert panel.new_btn.isEnabled() and panel.layer_pick.count() == 0
    assert [panel.raster.itemData(i) for i in range(panel.raster.count())] == ["ndvi", "dsm"]
    assert not panel.heights.model().item(panel.heights.findData("dtm")).isEnabled()
    view.set_layer(__import__("topolux.gui.data", fromlist=["x"]).RasterLayer("dsm", "DSM", outputs["dsm"], None))
    view.fit_all()

    # a polygon layer, drawn on the map
    panel.show_new_form(True)
    assert not panel.new_form.isHidden() and panel.new_name.text() == "Layer"
    lay = panel.new_layer("Parcels", "Polygon", "#3fa7ff")
    assert lay is not None and panel.tool == "draw" and view.tool == "polygon" and panel.new_form.isHidden()
    for p in [(1010, 2090), (1050, 2090), (1050, 2050), (1010, 2050)]:
        view.add_vertex(*p)
    view.finish_sketch()
    for p in [(1060, 2090), (1090, 2090), (1090, 2050), (1060, 2050)]:
        view.add_vertex(*p)
    view.finish_sketch()
    store = project.vectors()
    assert len(store.layer("Parcels").features) == 2 and panel.table.rowCount() == 2
    assert panel.selected == 2 and "Parcels  ·  2" in panel.layer_pick.currentText()
    assert not panel.analysis.isHidden() and panel.stats_btn.isEnabled()

    # attributes: a field, then a value typed in the table; a wrong value comes back as it was
    assert panel.add_field("crop", "TEXT") and panel.add_field("visits", "INTEGER")
    assert not panel.add_field("crop")
    assert "crop" in panel.status.text()
    panel.table.item(0, 1).setText("wheat")
    assert store.layer("Parcels").get(1).props["crop"] == "wheat"
    panel.table.item(0, 2).setText("2.5")
    assert store.layer("Parcels").get(1).props.get("visits") is None and panel.table.item(0, 2).text() == ""
    panel.table.item(0, 2).setText("3")
    assert store.layer("Parcels").get(1).props["visits"] == 3

    # choosing on the map, editing vertices with the heights kept
    panel.set_tool(None)
    view.picked.emit(1030.0, 2070.0)
    assert panel.selected == 1 and panel.edit_btn.isEnabled()
    assert panel.feature_at(1075.0, 2070.0) == 2 and panel.feature_at(1055.0, 2020.0) is None
    panel.edit_btn.setChecked(True)
    assert panel.tool == "edit" and len(view.edit_pts) == 4 and view.edit_closed
    assert all(not s["chosen"] for s in panel.shapes())  # the handles show the edited shape
    assert len(view.snap_targets) == 1  # snaps to the other polygon only
    view.move_vertex(1, 1055.0, 2090.0)
    assert np.allclose(store.layer("Parcels").get(1).parts[0][1], [1055.0, 2090.0])
    panel.edit_btn.setChecked(False)
    assert view.edit_pts is None

    # index statistics and an application map
    rows = panel.run_stats()
    assert len(rows) == 2 and "ndvi_mean" in store.layer("Parcels").fields
    west, east = (store.layer("Parcels").get(i).props["ndvi_mean"] for i in (1, 2))
    assert 0.1 < west < east < 0.9 and "2" in panel.status.text()
    panel.cell.setValue(10.0)
    panel.zones.setValue(2)
    panel.rates.setText("100, 60, 20")
    assert panel.make_map() is None and "2" in panel.status.text()  # three rates for two zones
    panel.rates.setText("100, 60")
    r = panel.make_map()
    assert r is not None and r["layer"] == "Parcels application map"
    assert panel.layer_pick.currentData() == "Parcels application map"
    assert "Zone 1" in panel.status.text() and "Zone 2" in panel.status.text()
    colours = {s["color"] for s in panel.shapes() if s["kind"] == "polygon" and s["color"] != "#3fa7ff"}
    assert len(colours) == 2  # the application map is coloured by zone

    # a point layer with heights from the surface model
    panel.new_layer("Trees", "Point", "#5fd068")
    panel.heights.setCurrentIndex(panel.heights.findData("dsm"))
    assert view.tool == "point"
    view.add_vertex(1050.0, 2050.0)
    tree = store.layer("Trees").get(1)
    assert tree.has_z and tree.parts[0][0, 2] == pytest.approx(55.0, abs=0.05)
    panel._sketched("line", [(0, 0), (1, 1)])  # a line from another tool is not for a point layer
    assert len(store.layer("Trees").features) == 1

    # files
    out = panel.export_to(tmp_path / "trees.gpkg")
    assert out is not None and Path(out).exists() and "trees.gpkg" in panel.status.text()
    names = panel.import_from(tmp_path / "trees.gpkg")
    assert names and panel.layer_pick.currentData() == names[0]
    assert panel.import_from(tmp_path / "missing.gpkg") == [] and "import" in panel.status.text()
    out = panel.export_to(tmp_path / "all.dxf", all_layers=True)
    assert Path(out).exists()

    # deleting
    panel.layer_pick.setCurrentIndex(panel.layer_pick.findData("Trees"))
    panel.select_feature(1)
    panel.delete_feature()
    assert store.layer("Trees").features == [] and panel.selected is None
    n = panel.layer_pick.count()
    panel.delete_layer()
    assert panel.layer_pick.count() == n - 1 and "Trees" not in store.names()
    panel.set_project(None, {})
    assert panel.layer_pick.count() == 0 and panel.tool is None


def test_map_page_digitize_and_measure_take_turns(qapp, tmp_path):
    from topolux.gui.mapview import MapPage

    project, outputs = _vector_project(tmp_path)
    page = MapPage()
    page.set_outputs(outputs, tmp_path, project)
    page.digitize.new_layer("Fence", "LineString")
    page.digitize.set_tool(None)
    page.digitize_btn.setChecked(True)
    assert not page.digitize.isHidden() and page.panel.isHidden()
    page.digitize.set_tool("draw")
    assert page.view.tool == "line"
    for p in [(1010, 2090), (1050, 2090)]:
        page.view.add_vertex(*p)
    page.view.finish_sketch()
    assert len(project.vectors().layer("Fence").features) == 1
    page.measure_btn.setChecked(True)  # one panel at a time
    assert page.digitize.isHidden() and not page.panel.isHidden() and page.view.tool is None
    assert page.view._shape_items  # the drawn line stays on the map
    page.panel.set_tool("distance")
    for p in [(1010, 2050), (1030, 2050)]:
        page.view.add_vertex(*p)
    page.view.finish_sketch()
    assert len(project.vectors().layer("Fence").features) == 1  # measured, not drawn


def test_photo_folder_card_and_pause_bar(qapp, tmp_path):
    from topolux.core.config import load_config
    from topolux.gui.control_page import ControlPage
    from topolux.gui.project_page import FolderList

    (tmp_path / "images").mkdir()
    (tmp_path / "flight2").mkdir()
    (tmp_path / "topolux.toml").write_text('[project]\nimages = "images"\nextra_images = ["flight2"]\n')
    cfg = load_config(tmp_path / "topolux.toml")
    folders = FolderList()
    folders.set_config(cfg)
    assert folders.rows.count() == 2
    seen = []
    folders.edited.connect(lambda k, v: seen.append((k, v)))
    folders._remove(0)
    folders.recursive.setChecked(True)
    assert seen == [("project.extra_images", []), ("project.recursive", True)]

    page = ControlPage()
    page.set_project(cfg, reload=False)
    page.set_paused(True)
    assert not page.pause_bar.isHidden()
    page.set_paused(False)
    assert page.pause_bar.isHidden()


def test_control_points_typed_and_edited_in_the_table(qapp, tmp_path):
    """New points typed by hand, names and coordinates edited in the table, and the hint over the photo."""
    import csv

    from PIL import Image
    from PySide6.QtCore import Qt
    from topolux.core.config import load_config
    from topolux.gui.control_page import C_NAME, C_ROLE, C_X, C_Z, ControlPage, PointDialog, parse_number

    (tmp_path / "images").mkdir()
    for k in range(2):
        Image.new("RGB", (64, 48), (90, 90, 90)).save(tmp_path / "images" / f"p{k}.jpg")
    (tmp_path / "topolux.toml").write_text('[project]\nimages = "images"\n[crs]\ntarget = "EPSG:5256"\n')
    cfg = load_config(tmp_path / "topolux.toml")
    page = ControlPage()
    page.set_project(cfg)
    page.wait_metadata()
    assert page.new_btn.isEnabled() and "Select a point" in page.hint_text()

    assert parse_number(" 4 512 300,25 ") == pytest.approx(4512300.25) and parse_number("") is None
    with pytest.raises(ValueError):
        parse_number("abc")

    # the dialog checks what is typed before it closes
    dlg = PointDialog(page, None, "EPSG:5256", page.session.points)
    dlg.name.setText("K1")
    dlg.xyz[0].setText("452100,5")
    dlg.xyz[1].setText("4280200.25")
    dlg.submit()
    assert dlg.values is None and "Z" in dlg.msg.text()
    dlg.xyz[2].setText("1105.3")
    dlg.sigma[2].setText("0")
    dlg.submit()
    assert dlg.values is None
    dlg.sigma[2].setText("0.05")
    dlg.submit()
    assert dlg.values == {"name": "K1", "role": "gcp", "xyz": (452100.5, 4280200.25, 1105.3),
                          "sigma": (0.02, 0.02, 0.05)}

    assert page.new_point(dlg.values) == "K1" and page.point == "K1"
    assert page.new_point({"name": "K1", "xyz": (1, 2, 3)}) is None and "K1" in page.table_msg.text()
    assert page.new_point({"name": "K2", "xyz": (452150.0, 4280250.0, 1101.0), "role": "cp"}) == "K2"
    assert page.table.rowCount() == 2
    assert "Click the centre of the target of K2" in page.hint_text()

    def row_of(name):
        return next(i for i in range(page.table.rowCount()) if page.table.item(i, C_NAME).data(Qt.UserRole) == name)

    # a coordinate and a name typed in the cells
    page.table.item(row_of("K1"), C_Z).setText("1106,0")
    qapp.processEvents()
    assert page.session.points["K1"].xyz[2] == pytest.approx(1106.0)
    page.table.item(row_of("K1"), C_X).setText("east")
    qapp.processEvents()
    assert page.session.points["K1"].xyz[0] == pytest.approx(452100.5) and "number" in page.table_msg.text()
    assert page.point == "K1"
    page.view.placed.emit(30.0, 20.0)
    assert len(page.session.marks_of("K1")) == 1 and "is marked in this photo" not in page.hint_text()
    page.photos.setCurrentRow(0)
    assert "K1 is marked in this photo" in page.hint_text()
    page.table.item(row_of("K1"), C_NAME).setText("BM1")
    qapp.processEvents()
    assert "K1" not in page.session.points and len(page.session.marks_of("BM1")) == 1 and page.point == "BM1"
    page.table.item(row_of("BM1"), C_NAME).setText("K2")  # taken: refused, nothing changes
    qapp.processEvents()
    assert set(page.session.points) == {"BM1", "K2"} and "K2" in page.table_msg.text()
    assert page.table.cellWidget(row_of("K2"), C_ROLE).currentData() == "cp"

    # a tie point has no coordinates to edit until it gets some
    t = page.add_tie_point()
    assert not page.table.item(row_of(t), C_X).flags() & Qt.ItemIsEditable
    assert "tie point" in page.hint_text()
    assert page.edit_point(t, xyz=(452120.0, 4280220.0, 1100.0)) == t and page.session.points[t].role == "gcp"

    with open(tmp_path / "control_points.csv") as fh:
        rows = {r["name"]: r for r in csv.DictReader(fh)}
    assert set(rows) == {"BM1", "K2", t} and float(rows["BM1"]["z"]) == pytest.approx(1106.0)
    assert rows["K2"]["role"] == "cp"
    with open(tmp_path / "control_marks.csv") as fh:
        assert [r["point"] for r in csv.DictReader(fh)] == ["BM1"]


def test_columns_dialog_and_control_page_column_pick(qapp, tmp_path, monkeypatch):
    """A points file whose header Topolux cannot read: the page offers the column picker."""
    from topolux.core.config import load_config
    from topolux.gui import columns as colmod
    from topolux.gui.control_page import ControlPage

    known = tmp_path / "known.csv"
    known.write_text("Label,Longitude,Latitude,Elevation\n1,412345.67,4567890.13,45.32\n")
    dlg = colmod.ColumnsDialog(None, known)
    assert dlg.fields() == ["name", "lon", "lat", "z"] and dlg.ok.isEnabled()
    dlg.boxes[2].setCurrentIndex([f for f, _ in colmod.CHOICES].index("lon"))
    assert not dlg.ok.isEnabled() and dlg.note.text()
    dlg.accept()
    assert dlg.columns is None
    assert colmod.problem(["name", "", "", "z"]) is not None and colmod.problem(["x", "y", "z"]) is None

    (tmp_path / "images").mkdir()
    (tmp_path / "pts.csv").write_text("naam;oost;noord;hoogte\nA;452100,5;4280200,25;1105,3\nB;452150;4280250;1101\n")
    (tmp_path / "topolux.toml").write_text('[project]\nimages = "images"\n[crs]\ntarget = "EPSG:5256"\n'
                                           '[control]\nfile = "pts.csv"\ncrs = "EPSG:5256"\n')
    cfg = load_config(tmp_path / "topolux.toml")
    page = ControlPage()
    page.set_project(cfg, reload=False)
    assert not page.columns_btn.isHidden()
    monkeypatch.setattr(colmod, "ask_columns", lambda parent, path, message=None: ["name", "x", "y", "z"])
    monkeypatch.setattr(page, "_ask_crs", lambda path, columns=None: "EPSG:5256")
    page.pick_columns()
    assert set(page.session.points) == {"A", "B"}
    assert page.session.points["A"].xyz[0] == pytest.approx(452100.5)
    assert page.columns_btn.isHidden()


def test_wizard_keeps_control_columns(sample, tmp_path):
    pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    import topolux
    from topolux.gui.wizard import create_project

    pts = tmp_path / "pts.csv"
    pts.write_text("naam,oost,noord,hoogte\nA,1,2,3\n")
    p = create_project(tmp_path / "proj", sample / "images", "Demo", crs="EPSG:5254", control=pts,
                       control_columns=["name", "x", "y", "z"])
    assert topolux.Project(p).config.control.columns == ["name", "x", "y", "z"]


def test_marking_shows_expected_area_line_checks_and_overview(qapp, tmp_path):
    """Prediction with its area, the line of sight after one mark, a flagged mark and the overview."""
    import numpy as np
    from PySide6.QtCore import Qt
    from synthetic import BROWN, CRS, E0, N0, H, W, make_scene
    from topolux.core.model import Camera, Frame, ImageRecord, Reconstruction
    from topolux.georef.marking import MarkingSession
    from topolux.gui.control_page import ControlPage
    from topolux.io.control import read_observations_csv

    sc = make_scene(tmp_path)
    recon = Reconstruction(cameras={1: Camera(1, "OPENCV", W, H, BROWN[:8], "test")},
                           frame=Frame(CRS, (E0 + 2.0, N0 - 1.0, 0.0)))
    for i, (name, pose) in enumerate(zip(sc.names, sc.poses), 1):
        recon.images[i] = ImageRecord(i, name, name, 1, W, H)
        recon.poses[i] = pose
    recon.save(tmp_path / "model")
    truth = {(o.point, o.image): np.asarray(o.uv, float) for o in read_observations_csv(tmp_path / "gcp_obs.csv")}
    page = ControlPage()
    page.resize(1400, 900)
    page.show()
    page.session = MarkingSession.open(tmp_path / "images", tmp_path / "gcp.csv", None, CRS,
                                       model_dir=tmp_path / "model")
    page._fill_points()
    page.select_point("G1")
    qapp.processEvents()
    v = page.view
    assert v.guess.isVisible() and v.area.isVisible() and not v.line.isVisible()
    r = v.area.rect()
    g = truth[("G1", page.image)]
    assert np.hypot(r.center().x() - g[0], r.center().y() - g[1]) < r.width() / 2  # the true spot is inside
    assert "estimate" in page.hint_text()
    assert not v.overview.isVisible()  # a small photo: all of it is in view
    v.zoom_to(g, 60)
    assert v.overview.isVisible()  # zoomed in: the overview shows where
    fr = v.overview.visible_rect()
    assert fr.width() < W and fr.contains(g[0], g[1]) and not v.overview.grab().isNull()
    page.overview_btn.setChecked(False)
    assert not v.overview.isVisible()
    page.overview_btn.setChecked(True)
    page._fit()
    assert not v.overview.isVisible()  # the whole photo is in view

    # one mark: the line of sight through it shows in the other photos
    imgs = [k[1] for k in truth if k[0] == "G1"]
    page.session.recon.frame = Frame(None)
    page.session.set_mark("G1", imgs[0], tuple(truth[("G1", imgs[0])]))
    page._refresh_after_edit()
    row = next(i for i in range(page.photos.count()) if page.photos.item(i).data(Qt.UserRole)[0] == imgs[1])
    page.photos.setCurrentRow(row)
    assert v.line.isVisible() and "line of sight" in page.hint_text()

    # a mark on another target is flagged in the photo list and in the table
    page.session.recon.frame = Frame(CRS, (E0, N0, 0.0))
    for img in imgs[1:3]:
        page.session.set_mark("G1", img, tuple(truth[("G1", img)]))
    page.session.set_mark("G1", imgs[3], tuple(truth[("G1", imgs[3])] + (40.0, 0.0)))
    page._refresh_after_edit()
    items = {page.photos.item(i).data(Qt.UserRole)[0]: page.photos.item(i) for i in range(page.photos.count())}
    assert "px" in items[imgs[0]].text()
    assert "other target" in items[imgs[3]].toolTip() and "other target" not in items[imgs[1]].toolTip()
    page.photos.setCurrentItem(items[imgs[3]])
    assert "other target" in page.hint_text()
    trow = next(i for i in range(page.table.rowCount()) if page.table.item(i, 0).data(Qt.UserRole) == "G1")
    assert imgs[3] in page.table.item(trow, 5).toolTip()
    page.close()


def test_control_page_names_a_point_that_does_not_fit(qapp, tmp_path):
    """A point marked on another target is named in the table and in the summary."""
    import numpy as np
    from PySide6.QtCore import Qt
    from synthetic import BROWN, CRS, E0, N0, H, W, make_scene
    from topolux.core.model import Camera, Frame, ImageRecord, Reconstruction
    from topolux.georef.marking import MarkingSession
    from topolux.gui.control_page import ControlPage
    from topolux.io.control import read_observations_csv

    sc = make_scene(tmp_path)
    recon = Reconstruction(cameras={1: Camera(1, "OPENCV", W, H, BROWN[:8], "test")},
                           frame=Frame(CRS, (E0, N0, 0.0)))
    for i, (name, pose) in enumerate(zip(sc.names, sc.poses), 1):
        recon.images[i] = ImageRecord(i, name, name, 1, W, H)
        recon.poses[i] = pose
    recon.save(tmp_path / "model")
    truth = {(o.point, o.image): np.asarray(o.uv, float) for o in read_observations_csv(tmp_path / "gcp_obs.csv")}
    page = ControlPage()
    page.session = s = MarkingSession.open(tmp_path / "images", tmp_path / "gcp.csv", None, CRS,
                                           model_dir=tmp_path / "model")
    for name in s.points:
        for img in [k[1] for k in truth if k[0] == name][:2]:
            uv = truth[(name, img)] + ((60.0, 0.0) if name == "G2" else (0.0, 0.0))
            s.set_mark(name, img, tuple(uv))
    page._fill_points()
    chk = s.check_points()
    assert chk["suspects"] == ["G2"]
    row = next(i for i in range(page.table.rowCount()) if page.table.item(i, 0).data(Qt.UserRole) == "G2")
    assert "another target" in page.table.item(row, 0).toolTip()
    assert "G2" in page.rmse.text()
    page.close()


def test_photo_list_waits_for_the_photo_positions(qapp, tmp_path):
    """While the photo tags are read before an alignment, only marked photos are listed, with a note."""
    from concurrent.futures import Future

    from topolux.core.model import ControlPoint
    from topolux.georef.marking import MarkingSession, _Photo
    from topolux.gui.control_page import ControlPage

    page = ControlPage()
    s = MarkingSession(tmp_path, crs="EPSG:32635")
    s.points["G1"] = ControlPoint("G1", (500000.0, 4500000.0, 120.0))
    for i in range(30):
        n = f"IMG_{i:03d}.JPG"
        s.photos[n] = _Photo(n, tmp_path / n)
    s.marks[("G1", "IMG_007.JPG")] = (10.0, 20.0)
    page.session = s
    page._meta = Future()  # still reading
    page.point = "G1"
    page._fill_photos()
    assert page.photos.count() == 1 and "Reading the positions of the 30 photos" in page.photo_note.text()
    page.all_photos.setChecked(True)
    assert page.photos.count() == 30
    page.all_photos.setChecked(False)
    page._meta.set_result(None)
    page._poll_meta()
    assert page._meta is None and page.photos.count() == 30
    assert "no GPS positions" in page.photo_note.text()
