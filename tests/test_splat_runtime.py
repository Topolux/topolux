"""Gaussian splatting without PyTorch in Topolux: the Python that Topolux installs, and training there."""

import hashlib
import io
import json
import subprocess
import sys
import tarfile

import numpy as np
import pytest
from topolux.cli import main as cli_main
from topolux.sfm.install import InstallError
from topolux.splat import engines, gsplat_train, install
from topolux.splat.engines import GsplatTrainer, SplatError, TrainOptions
from topolux.splat.gaussians import Gaussians
from topolux.splat.views import View

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in python is a shell script")
NAME = install.PY_ASSETS["linux-x86_64"].format(v=install.PY_VERSION, r=install.PY_RELEASE)


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("TOPOLUX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("TOPOLUX_NO_DOWNLOAD", raising=False)
    monkeypatch.delenv("TOPOLUX_SPLAT_SKIP_GPU_CHECK", raising=False)
    monkeypatch.setattr(install, "platform_tag", lambda: "linux-x86_64")
    monkeypatch.setattr(engines, "in_process", lambda: False)


def _tar(files: dict[str, str], links: dict[str, str] | None = None) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, text in files.items():
            data = text.encode()
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755
            tf.addfile(info, io.BytesIO(data))
        for name, target in (links or {}).items():
            info = tarfile.TarInfo(name)
            info.type, info.linkname = tarfile.SYMTYPE, target
            tf.addfile(info)
    return buf.getvalue()


class _Resp(io.BytesIO):
    headers: dict = {}


class FakeWeb:
    def __init__(self, payload: bytes, api: bool = True):
        self.payload, self.api, self.urls = payload, api, []

    def __call__(self, req, timeout=None):
        self.urls.append(req.full_url)
        if "api.github.com" in req.full_url:
            if not self.api:
                raise OSError("offline")
            return _Resp(json.dumps({"assets": [
                {"name": NAME, "size": len(self.payload), "browser_download_url": "https://example.invalid/py.tgz",
                 "digest": "sha256:" + hashlib.sha256(self.payload).hexdigest()}]}).encode())
        return _Resp(self.payload)


def test_gpu_check(monkeypatch):
    with pytest.raises(InstallError, match="needs an NVIDIA GPU"):
        install.check_gpu("windows-x86_64", [])
    with pytest.raises(InstallError, match="527.41 or newer"):
        install.check_gpu("windows-x86_64", [("NVIDIA GeForce GTX 1060", "472.12", 6144)])
    ok = install.check_gpu("windows-x86_64", [("NVIDIA GeForce RTX 4050 Laptop GPU", "566.36", 6141)])
    assert ok.startswith("NVIDIA GeForce RTX 4050") and "6 GB" in ok
    assert "525.60.13" in pytest.raises(InstallError, install.check_gpu, "linux-x86_64",
                                        [("Tesla T4", "525.60.11", 15360)]).value.args[0]
    monkeypatch.setenv("TOPOLUX_SPLAT_SKIP_GPU_CHECK", "1")
    assert install.check_gpu("windows-x86_64", []) == "GPU check skipped"


def test_gpus_from_nvidia_smi(monkeypatch):
    monkeypatch.setattr(install, "_nvidia_smi", lambda: "nvidia-smi")

    def run(args, **kw):
        assert "--query-gpu=name,driver_version,memory.total" in args
        return subprocess.CompletedProcess(args, 0, "NVIDIA GeForce RTX 4050 Laptop GPU, 566.36, 6141\n", "")

    assert install.gpus(run) == [("NVIDIA GeForce RTX 4050 Laptop GPU", "566.36", 6141)]
    monkeypatch.setattr(install, "_nvidia_smi", lambda: None)
    assert install.gpus(run) == []


def test_python_asset_checksum():
    payload = b"archive"
    a = install.python_asset("linux-x86_64", FakeWeb(payload))
    assert a.name == NAME and a.sha256 == hashlib.sha256(payload).hexdigest() and a.size == len(payload)
    b = install.python_asset("windows-x86_64" if False else "linux-x86_64", FakeWeb(payload, api=False))
    assert b.sha256 is None and b.url.endswith(NAME) and install.PY_RELEASE in b.url


def test_unpack_python(tmp_path):
    good = tmp_path / "good.tar.gz"
    good.write_bytes(_tar({"python/bin/python3.10": "#!/bin/sh\n"}, {"python/bin/python3": "python3.10"}))
    py = install.unpack_python(good, tmp_path / "a")
    assert py == tmp_path / "a" / "python" / "bin" / "python3"
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(_tar({"../evil": "x"}))
    with pytest.raises(InstallError, match="unsafe path"):
        install.unpack_python(bad, tmp_path / "b")
    link = tmp_path / "link.tar.gz"
    link.write_bytes(_tar({"python/bin/python3.10": "x"}, {"python/bin/python3": "../../../../etc/passwd"}))
    with pytest.raises(InstallError, match="link out of its folder"):
        install.unpack_python(link, tmp_path / "c")


def test_pip_reports_downloads(tmp_path):
    lines = ["Looking in indexes: https://download.pytorch.org/whl/cu124, https://pypi.org/simple\n",
             "Collecting torch==2.4.1+cu124\n",
             "  Downloading https://download.pytorch.org/whl/cu124/torch-2.4.1%2Bcu124-cp310-cp310-linux_x86_64.whl"
             " (797.1 MB)\n",
             "Progress 1048576 of 797100000\n", "Progress 797100000 of 797100000\n",
             "Installing collected packages: numpy, torch, gsplat\n", "Successfully installed torch-2.4.1+cu124\n"]
    seen = {}

    class Proc:
        stdout = iter(lines)

        def wait(self):
            return 0

    def popen(args, **kw):
        seen["args"] = args
        return Proc()

    def run(args, **kw):
        return subprocess.CompletedProcess(args, 0, "pip 25.2 from /x (python 3.10)\n", "")

    progress, status = [], []
    install.pip_install(tmp_path / "python", progress=lambda d, t: progress.append((d, t)), status=status.append,
                        log_path=tmp_path / "install.log", popen=popen, run=run)
    a = seen["args"]
    assert a[a.index("--progress-bar") + 1] == "raw" and a[a.index("--index-url") + 1] == install.TORCH_INDEX
    assert install.GSPLAT_INDEX in a and f"gsplat=={install.GSPLAT}+pt24{install.CUDA}" in a
    assert progress == [(1048576, 797100000), (797100000, 797100000)]
    assert status == ["downloading torch (797.1 MB)", "installing PyTorch and gsplat"]
    assert "Successfully installed" in (tmp_path / "install.log").read_text()

    class Fails(Proc):
        stdout = iter(["ERROR: No matching distribution found for gsplat==1.5.3+pt24cu124\n"])

        def wait(self):
            return 1

    with pytest.raises(InstallError, match="No matching distribution"):
        install.pip_install(tmp_path / "python", popen=lambda a, **k: Fails(), run=run)


@POSIX
def test_install_find_and_remove(tmp_path, monkeypatch):
    monkeypatch.setenv("TOPOLUX_SPLAT_SKIP_GPU_CHECK", "1")
    payload = _tar({"python/bin/python3.10": "#!/bin/sh\necho python\n"}, {"python/bin/python3": "python3.10"})
    web = FakeWeb(payload)
    pip_calls = []
    rec = install.install_runtime(opener=web, verify=False, pip=lambda py, **kw: pip_calls.append(py))
    folder = tmp_path / "home" / "splat" / install.RUNTIME
    assert rec["folder"] == str(folder) and rec["torch"] == install.TORCH and rec["gpu"] == "GPU check skipped"
    assert pip_calls == [tmp_path / "home" / "splat" / (install.RUNTIME + ".partial") / "python" / "bin" / "python3"]
    assert any("api.github.com" in u for u in web.urls)
    rt = install.find_runtime()
    assert rt.python == folder / "python" / "bin" / "python3" and "gsplat" in rt.describe()
    assert not (tmp_path / "home" / "splat" / (install.RUNTIME + ".partial")).exists()
    # a second call finds it and downloads nothing
    assert install.install_runtime(opener=FakeWeb(b"broken"), verify=False, pip=None)["folder"] == str(folder)
    # a record of another runtime (an older Topolux) does not count
    f = tmp_path / "home" / "splat" / "installed.json"
    f.write_text(json.dumps({**json.loads(f.read_text()), "runtime": "py3.10.0-old"}))
    assert install.find_runtime() is None
    assert install.remove_runtime() and not (tmp_path / "home" / "splat").exists()


def test_install_stops_early(tmp_path, monkeypatch):
    monkeypatch.setattr(install, "platform_tag", lambda: None)
    with pytest.raises(InstallError, match="only on 64-bit Windows and Linux"):
        install.install_runtime()
    monkeypatch.setattr(install, "platform_tag", lambda: "windows-x86_64")
    monkeypatch.setattr(install, "gpus", lambda: [])
    with pytest.raises(InstallError, match="NVIDIA GPU"):
        install.install_runtime()
    monkeypatch.setenv("TOPOLUX_NO_DOWNLOAD", "1")
    with pytest.raises(InstallError, match="topolux setup splat"):
        install.ensure_runtime()


def test_trainer_script_is_standalone():
    script = install.trainer_script()
    src = script.read_text()
    assert script.name == "gsplat_train.py"
    assert "topolux" not in "".join(ln for ln in src.splitlines() if ln.startswith(("import", "from")))


def _views_and_init(n=3):
    rng = np.random.default_rng(1)
    views = [View(f"v{i}", rng.integers(0, 255, (8, 10, 3), dtype=np.uint8), np.eye(3), np.eye(4),
                  np.ones((8, 10), bool)) for i in range(n)]
    m = 5
    init = Gaussians(rng.normal(size=(m, 3)), np.zeros((m, 3)), np.tile([1.0, 0, 0, 0], (m, 1)), np.zeros(m),
                     np.zeros((m, 1, 3)), np.zeros((m, 3, 3)))
    return views, init


FAKE_TRAINER = """
import json, sys
import numpy as np
job, out = sys.argv[1:]
z = np.load(job)
opt = json.loads(str(z["options"]))
n = len(z["K"])
assert z["image0"].dtype == np.uint8 and z["mask0"].dtype == bool and z["viewmat"].shape == (n, 4, 4)
if opt["iterations"] == 13:
    print("@error the GPU ran out of memory", flush=True)
    sys.exit(2)
if opt["iterations"] == 14:
    print("Traceback: something broke", flush=True)
    sys.exit(1)
for k in range(3):
    print(f"@progress {(k + 1) / 3:.4f} step {k + 1}/3", flush=True)
g = {k: z["init_" + k] for k in ("means", "scales", "quats", "opacities", "sh0", "shN")}
g["means"] = g["means"] + 1.0
np.savez(out, loss=np.float64(0.5), views=np.int64(n), **g)
"""


def test_training_in_the_runtime_python(tmp_path, monkeypatch):
    script = tmp_path / "trainer.py"
    script.write_text(FAKE_TRAINER)
    rt = install.Runtime(__import__("pathlib").Path(sys.executable), {"torch": "2.4.1", "cuda": "cu124",
                                                                       "gsplat": "1.5.3", "folder": "x"})
    monkeypatch.setattr(install, "ensure_runtime", lambda **kw: rt)
    monkeypatch.setattr(install, "trainer_script", lambda: script)
    monkeypatch.setattr(sys, "flags", sys.flags)  # the stand-in runs with -I like the real one
    views, init = _views_and_init()
    seen = []
    g = GsplatTrainer().train(views, init, TrainOptions(iterations=30), lambda f, m: seen.append((f, m)))
    np.testing.assert_allclose(g.means, init.means + 1.0)
    assert g.shN.shape == init.shN.shape
    with pytest.raises(SplatError, match="ran out of memory"):
        GsplatTrainer().train(views, init, TrainOptions(iterations=13))
    with pytest.raises(SplatError, match="something broke"):
        GsplatTrainer().train(views, init, TrainOptions(iterations=14))
    with pytest.raises(SplatError, match="no training views"):
        GsplatTrainer().train([], init, TrainOptions())


def test_job_file_round_trip(tmp_path):
    views, init = _views_and_init(2)
    g = {k: getattr(init, k) for k in gsplat_train.GAUSSIAN_KEYS}
    gsplat_train.write_job(tmp_path / "job.npz", [v.image for v in views], [v.mask for v in views],
                           [v.K for v in views], [v.viewmat for v in views], g, {"iterations": 7, "device": "cuda"})
    images, masks, Ks, vms, init2, opt = gsplat_train.read_job(tmp_path / "job.npz")
    assert len(images) == 2 and opt == {"iterations": 7, "device": "cuda"}
    np.testing.assert_array_equal(images[1], views[1].image)
    np.testing.assert_allclose(init2["shN"], init.shN)
    assert gsplat_train.explain(RuntimeError("CUDA out of memory. Tried to allocate")) is not None
    assert gsplat_train.explain(RuntimeError("other")) is None


def test_install_failure_becomes_splat_error(monkeypatch):
    def fail(**kw):
        raise InstallError("Gaussian splatting needs an NVIDIA GPU with its driver, and none was found")

    monkeypatch.setattr(install, "ensure_runtime", fail)
    views, init = _views_and_init()
    with pytest.raises(SplatError, match="needs an NVIDIA GPU"):
        GsplatTrainer().train(views, init, TrainOptions())


def test_cli_setup_and_doctor(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(install, "gpus", lambda: [("NVIDIA GeForce RTX 4050 Laptop GPU", "566.36", 6141)])
    assert cli_main(["doctor"]) in (0, 1)
    assert "installs itself on first use for NVIDIA GeForce RTX 4050" in capsys.readouterr().out
    calls = []

    def fake_install(progress=None, status=None, force=False):
        calls.append(force)
        folder = tmp_path / "home" / "splat" / install.RUNTIME / "python"
        (folder / "bin").mkdir(parents=True)
        (folder / "bin" / "python3").write_text("")
        rec = {"runtime": install.RUNTIME, "folder": str(folder.parent), "torch": install.TORCH, "cuda": "cu124",
               "gsplat": install.GSPLAT, "packages": list(install.PACKAGES),
               "gpu": "RTX 4050", "check": "PyTorch 2.4.1+cu124 (CUDA 12.4), gsplat 1.5.3"}
        (tmp_path / "home" / "splat" / "installed.json").write_text(json.dumps(rec))
        return rec

    monkeypatch.setattr(install, "install_runtime", fake_install)
    assert cli_main(["setup", "splat"]) == 0
    assert "Gaussian splatting is ready: PyTorch 2.4.1+cu124" in capsys.readouterr().out
    assert cli_main(["setup", "splat"]) == 0 and calls == [False]
    assert "ready" in capsys.readouterr().out
    cli_main(["doctor"])
    assert "gsplat     PyTorch 2.4.1 (CUDA cu124), gsplat 1.5.3 in" in capsys.readouterr().out
    assert cli_main(["setup", "splat", "--remove"]) == 0
    assert "removed" in capsys.readouterr().out and install.find_runtime() is None


@POSIX
def test_older_install_is_repaired(tmp_path, monkeypatch):
    """An install without the packages a newer Topolux adds gets them in place, without a new download."""
    monkeypatch.setenv("TOPOLUX_SPLAT_SKIP_GPU_CHECK", "1")
    payload = _tar({"python/bin/python3.10": "#!/bin/sh\n"}, {"python/bin/python3": "python3.10"})
    install.install_runtime(opener=FakeWeb(payload), verify=False, pip=lambda py, **kw: None)
    f = tmp_path / "home" / "splat" / "installed.json"
    rec = json.loads(f.read_text())
    assert rec["packages"] == list(install.PACKAGES) and "packaging" in rec["packages"]
    del rec["packages"]  # as 1.9.1 wrote it
    f.write_text(json.dumps(rec))
    assert not install.up_to_date(install.find_runtime().record)
    calls = []
    rec2 = install.install_runtime(opener=FakeWeb(b"no download expected"), verify=False,
                                   pip=lambda py, **kw: calls.append(py))
    assert calls == [install.find_runtime().python] and install.up_to_date(rec2)
    assert json.loads(f.read_text())["packages"] == list(install.PACKAGES)


def test_check_runtime_runs_the_trainer_check(tmp_path):
    seen = {}

    def run(args, **kw):
        seen["args"] = args
        return subprocess.CompletedProcess(args, 0, "@ok torch 2.4.1+cu124 cuda 12.4 gsplat 1.5.3\n", "")

    assert install.check_runtime(tmp_path / "python", run=run) == "PyTorch 2.4.1+cu124 (CUDA 12.4), gsplat 1.5.3"
    assert seen["args"][-1] == "--check" and seen["args"][-2].endswith("gsplat_train.py")

    def broken(args, **kw):
        return subprocess.CompletedProcess(args, 1, "", "ModuleNotFoundError: No module named 'packaging'\n")

    with pytest.raises(InstallError, match="No module named 'packaging'"):
        install.check_runtime(tmp_path / "python", run=broken)
