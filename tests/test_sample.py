"""Synthetic sample survey: files, EXIF, control measurements and the CLI."""

import csv
import json

import numpy as np
import pytest
from PIL import Image
from topolux.cli import main as cli_main
from topolux.core.config import load_config
from topolux.io.exif import read_image_meta
from topolux.sample import SampleSpec, make_sample

SMALL = dict(nx=2, ny=3, width=360, height=270, focal_px=420.0, flight_height=60.0, buildings=2)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    root = tmp_path_factory.mktemp("sample")
    return root, make_sample(root, SampleSpec(**SMALL), threads=2)


def test_sample_files(small):
    tmp_path, s = small
    assert len(s.names) == 6 and len(s.gcps) == 6
    for f in ("topolux.toml", "gcp.csv", "gcp_obs.csv", "truth/cameras.csv", "truth/dsm.tif", "truth/info.json"):
        assert (tmp_path / f).exists(), f
    cfg = load_config(tmp_path / "topolux.toml")
    assert cfg.control.file is not None
    info = json.loads((tmp_path / "truth/info.json").read_text())
    assert info["images"] == 6
    buildings = json.loads((tmp_path / "truth/buildings.json").read_text())
    assert len(buildings) == info["buildings"]
    roof = np.array(buildings[0]["roof"])
    assert roof.shape == (4, 3) and np.ptp(roof[:, 2]) == 0
    assert (roof[:, 2] > np.array(buildings[0]["base"])[:, 2]).all()

    meta = read_image_meta(tmp_path / "images" / s.names[0])
    assert meta.width == 360 and abs(meta.focal_px - 420.0) < 1.0
    assert meta.lat is not None and meta.alt is not None and meta.timestamp is not None


def test_targets_at_measurements(small):
    """Each control measurement sits on the centre of a black and white target."""
    tmp_path, _ = small
    with open(tmp_path / "gcp_obs.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for r in rows[:6]:
        img = np.asarray(Image.open(tmp_path / "images" / r["image"]).convert("L"), dtype=float)
        u, v = int(round(float(r["u"]) - 0.5)), int(round(float(r["v"]) - 0.5))
        win = img[v - 2:v + 3, u - 2:u + 3]
        # the window straddles the target centre: dark and bright quadrants
        assert win.max() - win.min() > 80, (r, win)


def test_sample_cli(tmp_path, capsys):
    out = tmp_path / "s"
    assert cli_main(["-q", "sample", str(out), "--strips", "2", "--images-per-strip", "2",
                    "--image-size", "320x240"]) == 0
    assert len(list((out / "images").glob("*.JPG"))) == 4
    assert cli_main(["-q", "sample", str(out)]) == 1  # will not overwrite


def test_rolling_shutter_sample(tmp_path):
    """Photos taken in flight: DJI FC330 metadata, flight speeds, sub-second times, targets where measured."""
    s = make_sample(tmp_path, SampleSpec(**SMALL, rolling_shutter=True, speed=12.0), threads=2)
    metas = [read_image_meta(tmp_path / "images" / n) for n in s.names]
    assert {(m.make, m.model) for m in metas} == {("DJI", "FC330")}
    assert all(m.speed is not None and 10 < np.hypot(m.speed[0], m.speed[1]) < 14 for m in metas)
    gap = metas[1].timestamp - metas[0].timestamp
    assert 0 < gap < 10 and gap % 1 != 0  # times from the distance flown, with milliseconds
    assert 'rolling_shutter = "auto"' in (tmp_path / "topolux.toml").read_text()
    with open(tmp_path / "gcp_obs.csv") as fh:
        rows = list(csv.DictReader(fh))
    assert rows
    for r in rows[:6]:  # the measurements follow the row-by-row rendering
        img = np.asarray(Image.open(tmp_path / "images" / r["image"]).convert("L"), dtype=float)
        u, v = int(round(float(r["u"]) - 0.5)), int(round(float(r["v"]) - 0.5))
        win = img[v - 2:v + 3, u - 2:u + 3]
        assert win.max() - win.min() > 80, (r, win)
