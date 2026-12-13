"""Finding, downloading and replacing COLMAP: locator, Windows installer, pycolmap fallback."""

import hashlib
import io
import json
import zipfile

import pytest
from topolux.cli import main as cli_main
from topolux.sfm import colmap as colmap_mod
from topolux.sfm import install, locate, pycolmap_runner
from topolux.sfm.colmap import ColmapError, ColmapRunner, colmap_runner
from topolux.sfm.pycolmap_runner import PycolmapRunner


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """No real COLMAP, PATH or data folder leaks into these tests."""
    monkeypatch.setenv("TOPOLUX_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(locate, "WINDOWS", False)
    monkeypatch.setattr(locate, "_which", lambda name: None)
    monkeypatch.setattr(locate, "usual_folders", lambda: [])


def _program(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#!/bin/sh\necho 'COLMAP 4.2.1 (Commit abc without CUDA)'\n")
    path.chmod(0o755)
    return path


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return buf.getvalue()


class FakeWeb:
    """Stands in for urllib.request.urlopen: the release list and one download."""

    def __init__(self, releases, payload: bytes, fail_api=False):
        self.releases, self.payload, self.fail_api = releases, payload, fail_api
        self.urls = []

    def __call__(self, req, timeout=None):
        url = req.full_url
        self.urls.append(url)
        if url.startswith(install.RELEASES_API.split("?")[0]):
            if self.fail_api:
                raise OSError("rate limited")
            return _Resp(json.dumps(self.releases).encode())
        return _Resp(self.payload)


class _Resp(io.BytesIO):
    headers: dict = {}


def _release(tag, payload, digest=True, name="colmap-x64-windows-cuda.zip"):
    a = {"name": name, "size": len(payload), "browser_download_url": f"https://example.invalid/{tag}/{name}"}
    if digest:
        a["digest"] = "sha256:" + hashlib.sha256(payload).hexdigest()
    return {"tag_name": tag, "draft": False, "prerelease": False, "assets": [a]}


# -- locator -----------------------------------------------------------------------------------
def test_find_nothing():
    assert locate.find_colmap() is None


def test_find_configured_file_and_folder(tmp_path):
    exe = _program(tmp_path / "c" / "bin" / "colmap")
    assert locate.find_colmap(str(exe)) == locate.ColmapLocation(str(exe), "config")
    assert locate.find_colmap(str(tmp_path / "c")).path == str(exe)  # a folder works too
    assert locate.find_colmap(str(tmp_path / "missing")) is None


def test_find_on_path_and_usual_folder(tmp_path, monkeypatch):
    monkeypatch.setattr(locate, "_which", lambda name: "/usr/bin/colmap" if name == "colmap" else None)
    assert locate.find_colmap() == locate.ColmapLocation("/usr/bin/colmap", "path")
    monkeypatch.setattr(locate, "_which", lambda name: None)
    exe = _program(tmp_path / "opt" / "bin" / "colmap")
    monkeypatch.setattr(locate, "usual_folders", lambda: [tmp_path / "nothing", tmp_path / "opt"])
    assert locate.find_colmap() == locate.ColmapLocation(str(exe), "folder")


def test_windows_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(locate, "WINDOWS", True)
    root = tmp_path / "COLMAP"
    (root / "bin").mkdir(parents=True)
    (root / "COLMAP.bat").write_text("@echo off\n")
    assert locate.exe_in(root) == root / "COLMAP.bat"
    (root / "bin" / "colmap.exe").write_bytes(b"MZ")
    assert locate.exe_in(root) == root / "bin" / "colmap.exe"  # the program itself comes first
    nested = tmp_path / "unzipped"
    (nested / "colmap-x64-windows-cuda" / "bin").mkdir(parents=True)
    (nested / "colmap-x64-windows-cuda" / "bin" / "colmap.exe").write_bytes(b"MZ")
    assert locate.exe_in(nested).name == "colmap.exe"  # one folder level down is searched


def test_data_dir_override(tmp_path):
    assert locate.data_dir() == tmp_path / "home"
    assert locate.colmap_home() == tmp_path / "home" / "colmap"


# -- installer ---------------------------------------------------------------------------------
def test_install_from_release(monkeypatch):
    monkeypatch.setattr(install, "can_download", lambda: True)
    payload = _zip({"COLMAP.bat": b"x", "bin/colmap": b"#!/bin/sh\n", "plugins/a.dll": b"y"})
    web = FakeWeb([{"tag_name": "models-x-v1", "assets": []},
                   {"tag_name": "4.3.0-rc1", "prerelease": True, "assets": []},
                   _release("4.2.1", payload)], payload)
    seen = []
    rec = install.install_colmap(cuda=True, progress=lambda d, t: seen.append((d, t)), opener=web, verify=False)
    assert rec["version"] == "4.2.1" and rec["variant"] == "cuda"
    assert web.urls[-1].endswith("/4.2.1/colmap-x64-windows-cuda.zip")
    assert seen[0] == (0, len(payload)) and seen[-1] == (len(payload), len(payload))
    loc = locate.find_colmap()
    assert loc.source == "topolux" and loc.path == rec["exe"]
    assert not list(locate.colmap_home().glob("*.zip")) and not list(locate.colmap_home().glob("*.partial"))
    # a second call finds the unpacked build and downloads nothing
    web.urls.clear()
    install.install_colmap(cuda=True, opener=web, verify=False)
    assert all("example.invalid" not in u for u in web.urls)
    assert install.remove_colmap() and locate.find_colmap() is None


def test_install_falls_back_to_known_release(monkeypatch):
    monkeypatch.setattr(install, "can_download", lambda: True)
    payload = _zip({"bin/colmap": b"#!/bin/sh\n"})
    web = FakeWeb([], payload, fail_api=True)
    rec = install.install_colmap(cuda=False, opener=web, verify=False)
    assert rec["variant"] == "nocuda" and rec["version"] == install.FALLBACK_TAG
    assert web.urls[-1] == install.DOWNLOAD_URL.format(tag=install.FALLBACK_TAG,
                                                       asset="colmap-x64-windows-nocuda.zip")


def test_install_rejects_bad_downloads(monkeypatch):
    monkeypatch.setattr(install, "can_download", lambda: True)
    good = _zip({"bin/colmap": b"#!/bin/sh\n"})
    rel = _release("4.2.1", good)
    with pytest.raises(install.InstallError, match="SHA-256"):
        install.install_colmap(cuda=True, opener=FakeWeb([rel], good[:-1] + b"!"), verify=False)
    with pytest.raises(install.InstallError, match="no COLMAP program"):
        empty = _zip({"readme.txt": b"hi"})
        install.install_colmap(cuda=True, opener=FakeWeb([_release("4.2.1", empty)], empty), verify=False)
    with pytest.raises(install.InstallError, match="unsafe path"):
        evil = _zip({"../evil/bin/colmap": b"x", "bin/colmap": b"x"})
        install.install_colmap(cuda=True, opener=FakeWeb([_release("4.2.1", evil)], evil), verify=False)
    assert locate.find_colmap() is None
    assert not (locate.colmap_home().parent / "evil").exists()


def test_install_only_on_windows(monkeypatch):
    monkeypatch.setattr(install, "can_download", lambda: False)
    with pytest.raises(install.InstallError, match="only on 64-bit Windows"):
        install.install_colmap(cuda=True)


# -- choosing the runner -----------------------------------------------------------------------
def test_runner_prefers_program(tmp_path, monkeypatch):
    exe = _program(tmp_path / "bin" / "colmap")
    r = colmap_runner(str(exe), auto_download=False)
    assert isinstance(r, ColmapRunner) and r.exe == str(exe)


def test_runner_falls_back_to_pycolmap(monkeypatch):
    monkeypatch.setattr(colmap_mod, "_should_download", lambda: False)
    monkeypatch.setattr(pycolmap_runner, "available", lambda: True)
    monkeypatch.setattr(pycolmap_runner, "PycolmapRunner", lambda log_path=None: ("pycolmap", log_path))
    assert colmap_runner("colmap")[0] == "pycolmap"
    monkeypatch.setattr(pycolmap_runner, "available", lambda: False)
    with pytest.raises(ColmapError, match="not found"):
        colmap_runner("colmap")


def test_runner_downloads_when_needed(tmp_path, monkeypatch):
    monkeypatch.setattr(colmap_mod, "_should_download", lambda: True)
    calls = []

    def fake_install(progress=None, **kw):
        calls.append(progress)
        exe = _program(locate.colmap_home() / "4.2.1-cuda" / "bin" / "colmap")
        (locate.colmap_home() / "installed.json").write_text(json.dumps({"exe": str(exe)}))
        return {}

    monkeypatch.setattr(install, "install_colmap", fake_install)
    r = colmap_runner("colmap")
    assert isinstance(r, ColmapRunner) and r.exe.endswith("colmap") and len(calls) == 1
    assert colmap_runner("colmap") and len(calls) == 1  # found from now on, no second download


def test_should_download(monkeypatch):
    monkeypatch.setattr(install, "can_download", lambda: True)
    monkeypatch.setattr(colmap_mod, "nvidia_gpu_count", lambda: 1)
    monkeypatch.setattr(pycolmap_runner, "available", lambda: True)
    assert colmap_mod._should_download()
    monkeypatch.setenv("TOPOLUX_NO_DOWNLOAD", "1")
    assert not colmap_mod._should_download()
    monkeypatch.delenv("TOPOLUX_NO_DOWNLOAD")
    monkeypatch.setattr(colmap_mod, "nvidia_gpu_count", lambda: 0)
    assert not colmap_mod._should_download()  # pycolmap covers a computer without a GPU
    monkeypatch.setattr(pycolmap_runner, "available", lambda: False)
    assert colmap_mod._should_download()
    monkeypatch.setattr(install, "can_download", lambda: False)
    assert not colmap_mod._should_download()


# -- pycolmap runner ---------------------------------------------------------------------------
class _Opts:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class FakePycolmap:
    __version__ = "4.2.1"
    has_cuda = False

    class Device:
        cpu, cuda = "cpu", "cuda"

    class CameraMode:
        SINGLE, AUTO = "single", "auto"

    def __init__(self):
        self.calls = []

    def ImageReaderOptions(self):  # noqa: N802 - pycolmap naming
        return _Opts(camera_model="SIMPLE_RADIAL", camera_params="")

    def FeatureExtractionOptions(self):  # noqa: N802
        return _Opts(max_image_size=3200, num_threads=-1, use_gpu=True, sift=_Opts(max_num_features=8192,
                                                                                    peak_threshold=0.0067))

    def extract_features(self, **kw):
        self.calls.append(("extract_features", kw))


def test_pycolmap_runner_interface(tmp_path):
    pc = FakePycolmap()
    r = PycolmapRunner(tmp_path / "log.txt", gpus=lambda: 1, module=pc)
    assert r.has_command("mapper") and r.has_command("global_mapper") and not r.has_command("delaunay_mesher")
    assert not r.gpu_usable() and "without CUDA" in r.help()
    assert r.pick("feature_extractor", "SiftExtraction.use_gpu", "FeatureExtraction.use_gpu") == \
        "FeatureExtraction.use_gpu"
    lst = tmp_path / "list.txt"
    lst.write_text("a.jpg\nb.jpg\n")
    r("feature_extractor", {"database_path": tmp_path / "db", "image_path": tmp_path, "image_list_path": lst},
      {("ImageReader.camera_model",): "OPENCV", ("ImageReader.single_camera",): True,
       ("FeatureExtraction.max_image_size", "SiftExtraction.max_image_size"): 1600,
       ("SiftExtraction.max_num_features",): 4000, ("FeatureExtraction.use_gpu",): True},
      {"SiftExtraction.peak_threshold": "0.01", "SiftExtraction.unknown_option": 1})
    (name, kw), = pc.calls
    assert kw["image_names"] == ["a.jpg", "b.jpg"] and kw["camera_mode"] == "single"
    assert kw["reader_options"].camera_model == "OPENCV"
    ext = kw["extraction_options"]
    assert ext.max_image_size == 1600 and ext.sift.max_num_features == 4000 and ext.sift.peak_threshold == 0.01
    assert ext.use_gpu is False and kw["device"] == "cpu"  # no CUDA in this pycolmap
    assert "pycolmap feature_extractor" in (tmp_path / "log.txt").read_text()
    with pytest.raises(ColmapError, match="cannot run"):
        r("delaunay_mesher", {})


@pytest.mark.parametrize("platform, threads", [("darwin", 1), ("linux", 4), ("win32", 4)])
def test_pycolmap_poisson_threads(tmp_path, monkeypatch, platform, threads):
    """pycolmap's Poisson aborts now and then on several threads on macOS, so macOS uses one."""
    import topolux.sfm.pycolmap_runner as runner_mod

    pc = FakePycolmap()
    pc.PoissonMeshingOptions = lambda: _Opts(depth=13, trim=10.0, num_threads=-1)
    pc.poisson_meshing = lambda **kw: pc.calls.append(("poisson_meshing", kw))
    monkeypatch.setattr(runner_mod.sys, "platform", platform)
    PycolmapRunner(module=pc)("poisson_mesher", {"input_path": tmp_path / "a.ply", "output_path": tmp_path / "b.ply"},
                              {("PoissonMeshing.depth",): 9, ("PoissonMeshing.num_threads",): 4})
    (name, kw), = pc.calls
    assert name == "poisson_meshing" and kw["options"].depth == 9 and kw["options"].num_threads == threads


def test_pycolmap_errors_are_colmap_errors(tmp_path):
    pc = FakePycolmap()

    def boom(**kw):
        raise RuntimeError("no features")

    pc.extract_features = boom
    with pytest.raises(ColmapError, match="no features"):
        PycolmapRunner(module=pc)("feature_extractor", {"database_path": "db", "image_path": tmp_path})


def test_real_pycolmap_sfm(tmp_path):
    """The sample survey through pycolmap, without any COLMAP program."""
    pytest.importorskip("pycolmap")
    from topolux.api import Project
    from topolux.sample import SampleSpec, make_sample

    make_sample(tmp_path, SampleSpec(nx=3, ny=3, width=640, height=480, focal_px=700.0), threads=2)
    ctx = Project(tmp_path / "topolux.toml").run(until="sfm")
    m = ctx.metrics["sfm"]
    assert m["colmap"] == "pycolmap"
    assert m["registered"] >= 8 and m["points"] > 300 and m["reprojection_px"]["mean"] < 1.5


# -- command line ------------------------------------------------------------------------------
def test_cli_setup_and_doctor(capsys, monkeypatch):
    monkeypatch.setattr(install, "can_download", lambda: False)
    monkeypatch.setattr(locate, "pycolmap_version", lambda: "4.2.1")
    assert cli_main(["setup"]) == 0
    assert "pycolmap 4.2.1" in capsys.readouterr().out
    monkeypatch.setattr(locate, "pycolmap_version", lambda: None)
    assert cli_main(["setup"]) == 1
    assert cli_main(["doctor"]) == 1
    assert "SfM cannot run" in capsys.readouterr().out


def test_cli_setup_downloads_on_windows(capsys, monkeypatch):
    monkeypatch.setattr(install, "can_download", lambda: True)
    got = {}

    def fake_install(cuda=None, version=None, progress=None, force=False):
        got.update(cuda=cuda, version=version, force=force)
        progress(5, 10)
        progress(10, 10)
        return {"version": "4.2.1", "variant": "nocuda", "exe": "C:/x/bin/colmap.exe"}

    monkeypatch.setattr(install, "install_colmap", fake_install)
    assert cli_main(["setup", "colmap", "--cuda", "no", "--version", "4.2.1"]) == 0
    assert got == {"cuda": False, "version": "4.2.1", "force": False}
    cap = capsys.readouterr()
    assert "is ready: C:/x/bin/colmap.exe" in cap.out and "100 %" in cap.err


# -- progress from COLMAP's output -------------------------------------------------------------
def test_step_progress_patterns():
    from topolux.sfm.colmap import StepProgress

    t = StepProgress(passes=2)
    assert not t.feed("Reading workspace...") and t.fraction is None
    assert t.feed("==============\nProcessing view 1 / 4 for a.jpg")
    assert t.fraction == 0.0 and t.message == "depth map 1 of 4 (photometric)"
    for k in (2, 3, 4, 1):
        t.feed(f"Processing view {k} / 4 for x.jpg")
    assert t.fraction == 4 / 8 and t.message == "depth map 1 of 4 (geometric)"
    f = StepProgress()
    f.feed("I20261212 12:00:00 fusion.cc:287] Fusing image [41/86] with index 40")
    assert abs(f.fraction - 40 / 86) < 1e-9 and f.message == "fusing image 41 of 86"
    f.feed("Undistorting image [3/10]")
    assert f.message == "undistorting image 3 of 10"


@pytest.mark.skipif(__import__("sys").platform == "win32", reason="uses a POSIX script as the COLMAP program")
def test_runner_reports_per_image_progress(tmp_path):
    import sys

    from topolux.core.events import reset_progress_hook, set_progress_hook

    exe = tmp_path / "colmap"
    exe.write_text(f"#!{sys.executable}\n"
                   "import sys, time\n"
                   "if sys.argv[1:2] == ['-h'] or '-h' in sys.argv: print('COLMAP 4.2.1 (with CUDA)'); sys.exit(0)\n"
                   "for k in range(1, 5):\n"
                   "    print(f'Processing view {k} / 4 for img{k}.jpg', flush=True); time.sleep(0.4)\n")
    exe.chmod(0o755)
    seen = []
    token = set_progress_hook(lambda frac, msg: seen.append((frac, msg)))
    try:
        r = ColmapRunner(str(exe), tmp_path / "log.txt")
        r("patch_match_stereo", {"workspace_path": tmp_path}, {("PatchMatchStereo.geom_consistency",): False},
          span=(0.1, 0.9))
    finally:
        reset_progress_hook(token)
    fracs = [f for f, m in seen if f is not None and "depth map" in m]
    assert fracs and all(0.1 <= f <= 0.9 for f in fracs) and fracs == sorted(fracs)
    assert any("depth map 3 of 4" in m or "depth map 4 of 4" in m for _, m in seen)
    assert seen[-1][0] == 0.9 and seen[0][0] == 0.1
    assert "Processing view 4 / 4" in (tmp_path / "log.txt").read_text()
