"""PRIDE PPP-AR: finding it, downloading Topolux's build and running pdp3 from it."""

import hashlib
import io
import json
import sys
import tarfile

import numpy as np
import pytest
from test_gnss import _kin_text
from topolux.cli import main as cli_main
from topolux.gnss import GnssJob, install
from topolux.gnss.pride import PridePppAr

POSIX = pytest.mark.skipif(sys.platform == "win32", reason="the stand-in pdp3 is a shell script")
FOLDER = "pride-pppar-3.2.14-linux-x86_64"
PDP3 = """#!/bin/sh
case " $* " in *" -H "*) echo "Usage: pdp3 [options] <obs-file>"; exit 0;; esac
echo "$@" > args.txt
mkdir -p 2024/001
cp "$KIN_SRC" 2024/001/kin_2024001_rove
"""
TEMPLATE = "## Config of PRIDE PPP-AR\nSession time      = -YYYY- -DOY-\nTable directory   = Default\nEnd\n"


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """No real pdp3 or data folder leaks into these tests."""
    monkeypatch.setenv("TOPOLUX_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    monkeypatch.delenv("TOPOLUX_NO_DOWNLOAD", raising=False)
    monkeypatch.setattr(install, "platform_tag", lambda: "linux-x86_64")


def _tar(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in files.items():
            data = data.encode() if isinstance(data, str) else data
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o755
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def _build() -> bytes:
    return _tar({f"{FOLDER}/bin/pdp3": PDP3, f"{FOLDER}/bin/lsq": "x", f"{FOLDER}/config_template": TEMPLATE,
                 f"{FOLDER}/table/file_name": "x", f"{FOLDER}/LICENSE.txt": "GPL"})


class _Resp(io.BytesIO):
    headers: dict = {}


class FakeWeb:
    def __init__(self, releases, payload: bytes):
        self.releases, self.payload, self.urls = releases, payload, []

    def __call__(self, req, timeout=None):
        self.urls.append(req.full_url)
        if req.full_url.startswith(install.RELEASES_API.split("?")[0]):
            return _Resp(json.dumps(self.releases).encode())
        return _Resp(self.payload)


def _asset(name, payload):
    return {"name": name, "size": len(payload), "browser_download_url": f"https://example.invalid/{name}",
            "digest": "sha256:" + hashlib.sha256(payload).hexdigest()}


def _releases(payload):
    return [{"tag_name": "v1.9.1", "draft": True, "prerelease": False, "assets": [_asset(FOLDER + ".tar.gz", b"no")]},
            {"tag_name": "v1.9.0", "draft": False, "prerelease": False,
             "assets": [_asset("topolux-1.9.0.tar.gz", b"x"), _asset("pride-pppar-3.2.14-macos-arm64.tar.gz", b"m"),
                        _asset(FOLDER + ".tar.gz", payload)]}]


def test_find_asset_for_this_platform():
    payload = _build()
    a = install.find_asset("linux-x86_64", FakeWeb(_releases(payload), payload))
    assert a.tag == "3.2.14" and a.name == FOLDER + ".tar.gz" and a.size == len(payload)
    with pytest.raises(install.InstallError, match="windows"):
        install.find_asset("windows-x86_64", FakeWeb(_releases(payload), payload))


def test_nothing_found_without_download(monkeypatch):
    monkeypatch.setenv("TOPOLUX_NO_DOWNLOAD", "1")
    assert install.find_pride() is None
    assert install.ensure_pride() is None


@POSIX
def test_install_and_find(tmp_path):
    payload = _build()
    rec = install.install_pride(opener=FakeWeb(_releases(payload), payload))
    assert rec["version"] == "3.2.14" and "Usage" in rec["banner"]
    cmd = install.find_pride()
    assert cmd.source == "topolux" and cmd.prefix[0].endswith("bin/pdp3")
    cfg = cmd.config.read_text()
    assert f"Table directory   = {tmp_path.as_posix()}/home/pride/3.2.14-linux-x86_64/{FOLDER}/table" in cfg
    assert "Session time      = -YYYY- -DOY-" in cfg  # the rest of the template is kept
    # a configured program wins over the downloaded one
    other = tmp_path / "mine" / "pdp3"
    other.parent.mkdir()
    other.write_text("#!/bin/sh\n")
    assert install.find_pride(str(other)).prefix == [str(other)]


def test_unsafe_archive(tmp_path):
    payload = _tar({"../evil": "x", f"{FOLDER}/bin/pdp3": PDP3})
    with pytest.raises(install.InstallError, match="unsafe"):
        install.install_pride(opener=FakeWeb(_releases(payload), payload))
    payload = _tar({f"{FOLDER}/README": "x"})
    with pytest.raises(install.InstallError, match="no PRIDE"):
        install.install_pride(opener=FakeWeb(_releases(payload), payload))


def test_corrupt_download():
    payload = _build()
    rel = _releases(payload)
    rel[1]["assets"][2]["digest"] = "sha256:" + "0" * 64
    with pytest.raises(install.InstallError, match="SHA-256"):
        install.install_pride(opener=FakeWeb(rel, payload))


@POSIX
def test_solver_downloads_and_runs_pdp3(tmp_path, monkeypatch):
    payload = _build()
    web = FakeWeb(_releases(payload), payload)
    real_install = install.install_pride
    monkeypatch.setattr(install, "install_pride", lambda **kw: real_install(opener=web, **kw))
    kin = tmp_path / "kin.txt"
    kin.write_text(_kin_text())
    monkeypatch.setenv("KIN_SRC", str(kin))
    obs = tmp_path / "rove0010.24o"
    obs.write_text("obs")
    traj = PridePppAr().solve(GnssJob(obs, tmp_path / "out"))
    assert len(traj) == 10 and np.all(traj.quality == 1)
    args = (tmp_path / "out" / "pride" / "args.txt").read_text().split()
    cfg = str(install.find_pride().config)
    assert args[:4] == ["-m", "K", "-cfg", cfg] and args[-1].endswith("data/rove0010.24o")
    assert any(u.endswith(".tar.gz") for u in web.urls)


@POSIX
def test_cli_setup_and_doctor(tmp_path, monkeypatch, capsys):
    payload = _build()
    web = FakeWeb(_releases(payload), payload)
    real_install = install.install_pride
    monkeypatch.setattr(install, "install_pride", lambda **kw: real_install(opener=web, **kw))
    assert cli_main(["setup", "pride"]) == 0
    assert "PRIDE PPP-AR 3.2.14 is ready" in capsys.readouterr().out
    assert cli_main(["setup", "pride"]) == 0
    assert "use --force" in capsys.readouterr().out  # found, not downloaded again
    cli_main(["doctor"])
    out = capsys.readouterr().out
    assert "downloaded by Topolux" in out and "PRIDE PPP-AR 3.2.14" in out
    assert cli_main(["setup", "pride", "--remove"]) == 0
    assert install.find_pride() is None


def test_windows_command(tmp_path, monkeypatch):
    monkeypatch.setattr(install.sys, "platform", "win32")
    cmd = install.command_for(tmp_path / "p")
    assert cmd.prefix[0].endswith("bash.exe") and cmd.prefix[1].endswith("p/bin/pdp3") and "\\" not in cmd.prefix[1]
    assert cmd.path == [str(tmp_path / "p" / "bin")] and cmd.config.name == install.CONFIG_NAME


def test_config_has_unix_line_ends(tmp_path):
    (tmp_path / "config_template").write_bytes(TEMPLATE.replace("\n", "\r\n").encode())
    out = install.write_config(tmp_path)
    assert b"\r" not in out.read_bytes() and f"= {tmp_path.as_posix()}/table".encode() in out.read_bytes()


def test_read_real_kin_lines(tmp_path):
    from topolux.gnss.pride import read_kin

    body = ("58849      0.00    2919785.7811 -5383744.9416  1774604.8548   16.26230677118  298.47246451243"
            "      -25.5825     26 09 04 07 00 06 00   1.04\n"
            "58849     30.00    2919785.7819 -5383744.9469  1774604.8565   16.26230677305  298.47246449545"
            "      -25.5772     26 09 04 07 00 06 00   1.04\n")
    k = tmp_path / "kin_2020001_abmf"
    k.write_text("abmf    STATION\n                         END OF HEADER\n" + body)
    t, xyz, nsat = read_kin(k)
    assert len(t) == 2 and t[1] - t[0] == 30.0 and list(nsat) == [26, 26]
    assert np.allclose(xyz[0], [2919785.7811, -5383744.9416, 1774604.8548])
