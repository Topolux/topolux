"""Scenarios: built-in and user setups for kinds of work, CLI and GUI."""

from __future__ import annotations

import pytest
from topolux import scenarios as SC
from topolux.cli import main
from topolux.core.config import Config, default_config_toml, load_config, tomllib


@pytest.fixture
def user_dir(tmp_path, monkeypatch):
    d = tmp_path / "scenarios"
    monkeypatch.setenv("TOPOLUX_SCENARIOS", str(d))
    return d


@pytest.mark.parametrize("key", list(SC.BUILTIN))
def test_builtin_scenarios_apply_cleanly(key, tmp_path):
    sc = SC.BUILTIN[key]
    assert sc.builtin and sc.title and sc.summary and sc.mode in ("aerial", "closerange")
    assert sc.quality in ("", *SC.QUALITIES) and sc.needs in SC.NEEDS
    assert SC.check(sc) == []  # every setting is known to this version
    cfg = SC.apply(Config(), sc)
    assert cfg.project.scenario == key and cfg.project.mode == sc.mode
    assert SC.changes(cfg, sc) == []
    for k, v in sc.values.items():
        sec, name = k.split(".", 1)
        assert getattr(getattr(cfg, sec), name) == v, k
    # a starter project file written for it reads back as the same setup
    text = SC.starter_toml(default_config_toml(), sc, tmp_path)
    back = Config.model_validate(tomllib.loads(text))
    assert back.project.scenario == key and back.project.mode == sc.mode
    assert SC.changes(back, sc) == []


def test_builtin_scenarios_are_distinct():
    titles = [sc.title for sc in SC.BUILTIN.values()]
    assert len(set(titles)) == len(titles) == 11
    setups = {(sc.mode, sc.quality, repr(sorted(sc.values.items(), key=str))) for sc in SC.BUILTIN.values()}
    assert len(setups) == len(SC.BUILTIN)
    assert SC.BUILTIN["agriculture"].needs == "multispectral" and SC.BUILTIN["thermal"].needs == "thermal"


def test_scenario_label_leaves_fingerprints_alone():
    cfg = Config()
    tagged = cfg.model_copy(update={"project": cfg.project.model_copy(update={"scenario": "map"})})
    assert cfg.section("project") == tagged.section("project")


def test_user_scenario_round_trip(user_dir):
    cfg = SC.apply(Config(), SC.BUILTIN["volume"])
    cfg = cfg.model_copy(update={"dsm": cfg.dsm.model_copy(update={"resolution": 0.07})})
    cfg = cfg.model_copy(update={"project": cfg.project.model_copy(update={"images": "photos", "name": "Q"})})
    sc = SC.from_config(cfg, "Quarry, monthly", "north pit", hints=["same control points"])
    assert sc.key == "user:quarry-monthly" and not sc.builtin
    assert sc.values["dsm.resolution"] == 0.07 and sc.values["dsm.reducer"] == "mean"
    assert not any(k.startswith("project.") and k.split(".")[1] in ("images", "name") for k in sc.values)
    path = SC.save(sc)
    assert path.parent == user_dir and path.name == "quarry-monthly.toml"
    with pytest.raises(FileExistsError):
        SC.save(sc)
    back = SC.read(path)
    assert (back.key, back.title, back.summary, back.mode, back.quality, back.hints) == (
        sc.key, sc.title, sc.summary, sc.mode, sc.quality, sc.hints)
    assert back.values == sc.values
    assert SC.find("Quarry, monthly").key == sc.key == SC.find("quarry-monthly").key
    assert [s.key for s in SC.all_scenarios()][-1] == sc.key
    fresh = SC.apply(Config(), back)
    assert fresh.dsm.resolution == 0.07 and SC.changes(fresh, back) == []
    SC.remove(back)
    assert SC.user_scenarios() == []
    with pytest.raises(ValueError):
        SC.remove(SC.BUILTIN["map"])


def test_turkish_names_make_ascii_keys():
    assert SC.slug("Ocak ayı taş ocağı") == "ocak-ayi-tas-ocagi"
    assert SC.slug("Çatı / ÖZEL İş") == "cati-ozel-is"
    assert SC.slug("  ") == "scenario"


def test_user_scenario_checks(tmp_path, user_dir, caplog):
    f = tmp_path / "s.toml"
    f.write_text('[scenario]\nname = "Old"\nmode = "aerial"\n\n[settings.dsm]\nresolution = 0.2\nnot_a_setting = 1\n'
                 '\n[settings.project]\nimages = "elsewhere"\n', encoding="utf-8")
    sc = SC.read(f)
    assert "not a setting" not in caplog.text and "not_a_setting" in caplog.text
    assert set(SC.check(sc)) == {"dsm.not_a_setting", "project.images"}
    cfg = SC.apply(Config(), sc)
    assert cfg.dsm.resolution == 0.2 and str(cfg.project.images) != "elsewhere"
    imported = SC.import_file(f)
    assert imported.path.parent == user_dir and SC.import_file(imported.path).key == imported.key
    with pytest.raises(FileExistsError):
        SC.import_file(f)
    for body in ('[scenario]\nmode = "aerial"\n', '[scenario]\nname = "x"\nmode = "space"\n',
                 '[scenario]\nname = "x"\nquality = "best"\n', 'not toml ['):
        f.write_text(body, encoding="utf-8")
        with pytest.raises(ValueError):
            SC.read(f)
    f.write_text('[scenario]\nname = "Bad"\n\n[settings.dsm]\nresolution = "wide"\n', encoding="utf-8")
    with pytest.raises(ValueError, match="dsm.resolution"):
        SC.apply(Config(), SC.read(f))
    bad = user_dir / "broken.toml"
    bad.write_text("[scenario", encoding="utf-8")
    assert [s.title for s in SC.user_scenarios()] == ["Old"]  # the broken file is skipped


def test_changes_lists_what_differs():
    sc = SC.BUILTIN["topo"]
    cfg = SC.apply(Config(), sc)
    cfg = cfg.model_copy(update={"dtm": cfg.dtm.model_copy(update={"cell": 2.0})})
    assert SC.changes(cfg, sc) == ["dtm.cell"]
    assert "project.mode" in SC.changes(SC.apply(Config(), SC.BUILTIN["object"]), sc)


def test_patch_toml_keeps_comments():
    text = ('# my project\n[project]\nname = "a"  # the name\n\n[dsm]\ncell = 0.1\nbands = [\n  1,\n  2,\n]\n'
            'tile = 3\n')
    out = SC.patch_toml(text, {"project": {"mode": "closerange"}, "dsm": {"cell": 0.5, "bands": [3]},
                               "mesh": {"enabled": False}})
    data = tomllib.loads(out)
    assert data["project"] == {"mode": "closerange", "name": "a"}
    assert data["dsm"] == {"cell": 0.5, "bands": [3], "tile": 3}
    assert data["mesh"] == {"enabled": False}
    assert out.startswith("# my project\n") and "# the name" in out


def test_cli_init_and_scenarios(tmp_path, user_dir, capsys):
    assert main(["scenarios"]) == 0
    out = capsys.readouterr().out
    assert all(k in out for k in SC.BUILTIN)
    assert main(["init", str(tmp_path / "p"), "--scenario", "topo"]) == 0
    cfg = load_config(tmp_path / "p" / "topolux.toml")
    assert cfg.project.scenario == "topo" and cfg.dtm.enabled and SC.changes(cfg, SC.BUILTIN["topo"]) == []
    assert "Topographic survey" in capsys.readouterr().out
    assert main(["init", str(tmp_path / "h"), "--scenario", "heritage", "--more-images", "ground"]) == 0
    cfg = load_config(tmp_path / "h" / "topolux.toml")
    assert cfg.project.mode == "closerange" and cfg.project.scenario == "heritage"
    assert [str(p) for p in cfg.project.extra_images] == ["ground"]
    assert main(["init", str(tmp_path / "x"), "--scenario", "nothing"]) == 2
    assert main(["init", str(tmp_path / "x"), "--scenario", "object", "--mode", "aerial"]) == 2
    capsys.readouterr()
    assert main(["scenarios", "show", "corridor"]) == 0
    shown = capsys.readouterr().out
    assert tomllib.loads(shown)["scenario"]["name"] == "Corridor"
    assert main(["scenarios", "save", str(tmp_path / "p"), "--title", "My survey", "--summary", "s"]) == 0
    assert (user_dir / "my-survey.toml").is_file()
    assert main(["scenarios", "save", str(tmp_path / "p"), "--title", "My survey"]) == 1
    assert main(["init", str(tmp_path / "q"), "--scenario", "My survey"]) == 0
    assert load_config(tmp_path / "q" / "topolux.toml").project.scenario == "user:my-survey"
    f = tmp_path / "shared.toml"
    f.write_text(shown.replace("Corridor", "Shared"), encoding="utf-8")
    assert main(["scenarios", "import", str(f)]) == 0
    assert main(["init", str(tmp_path / "r"), "--scenario", str(f)]) == 0
    assert main(["scenarios", "folder"]) == 0
    assert str(user_dir) in capsys.readouterr().out


@pytest.fixture
def qapp(tmp_path_factory):
    qt = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
    from PySide6.QtCore import QSettings

    QSettings.setPath(QSettings.NativeFormat, QSettings.UserScope, str(tmp_path_factory.mktemp("qsettings")))
    app = qt.QApplication.instance() or qt.QApplication([])
    from topolux.gui import i18n

    i18n.set_language("en")
    yield app


def test_wizard_scenario_step(qapp, tmp_path, user_dir):
    import topolux
    from topolux.gui.wizard import STEPS, NewProjectWizard, create_project

    assert STEPS[0] == "Scenario"
    w = NewProjectWizard()
    assert w.pages.currentIndex() == 0 and w.next_btn.isEnabled()
    assert set(SC.BUILTIN) <= set(w.sc_buttons) and w.sc_buttons[""].isChecked()
    w.choose_scenario("thermal")
    assert w.mode == "aerial" and w.preset() == "fast" and not w.switches["mesh"].isChecked()
    assert "thermal" in w.sc_detail.text()
    w.choose_scenario("object")
    assert w.mode == "closerange" and w.preset() == "quality" and w.switches["mesh"].isChecked()
    w._next()  # photos: nothing chosen yet
    assert not w.next_btn.isEnabled()
    w.choose_scenario("")
    assert w.scenario is None and w.mode == "aerial"
    w.done(0)
    p = create_project(tmp_path / "p", None, "demo", scenario=SC.BUILTIN["corridor"], preset="fast",
                       outputs={"mesh": True})
    cfg = topolux.Project(p).config
    assert cfg.project.scenario == "corridor" and cfg.sfm.neighbors == SC.BUILTIN["corridor"].values["sfm.neighbors"]
    assert cfg.mesh.enabled and SC.changes(cfg, SC.BUILTIN["corridor"])  # changed by the user's choices


def test_project_page_scenario_card(qapp, tmp_path, user_dir):
    import topolux
    from topolux.gui.project_page import ProjectPage
    from topolux.gui.wizard import create_project

    p = create_project(tmp_path / "p", None, "demo", scenario=SC.BUILTIN["topo"])
    page = ProjectPage()
    seen = []
    page.changed.connect(seen.append)
    page.set_config(topolux.Project(p).config)
    o = page.overview
    assert o.sc_combo.currentData() == "topo" and not o.sc_chip.isVisibleTo(o)
    page._output("mesh", True)
    assert o.sc_chip.isVisibleTo(o) and o.sc_again.isVisibleTo(o)
    page.use_scenario("topo")
    assert not page.cfg.mesh.enabled and not o.sc_chip.isVisibleTo(o)
    page.use_scenario("interior")
    assert page.cfg.project.mode == "closerange" and page.cfg.project.scenario == "interior"
    path = page.save_scenario("Rooms, ours")
    assert path.parent == user_dir and page.cfg.project.scenario == "user:rooms-ours"
    assert o.sc_combo.currentData() == "user:rooms-ours"
    page.use_scenario("")
    assert page.cfg.project.scenario == "" and page.cfg.project.mode == "closerange"  # settings stay
    page.use_scenario("user:gone")
    assert page.cfg.project.scenario == "" and "gone" in o.notes.text()
    other = tmp_path / "other.toml"
    other.write_text('[scenario]\nname = "From a colleague"\n', encoding="utf-8")
    sc = page.import_scenario(other)
    assert o.sc_combo.findData(sc.key) > 0
    assert seen and seen[-1].project.scenario == ""
