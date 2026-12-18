"""COLMAP PatchMatch that stops on an error: readable messages, a second run, and the fallbacks."""

import sys

import numpy as np
import pytest
from test_dense_speed import FakeRunner, block
from topolux.core.config import DenseSection
from topolux.core.model import Observations
from topolux.dense.base import DenseInput
from topolux.dense.engines import ColmapDense
from topolux.dense.plan import geometric_sources, map_files, maps_done, read_stereo_cfg
from topolux.georef.helmert import Similarity
from topolux.sfm.colmap import ColmapError, ColmapRunner, describe_exit, error_lines

WIN_CHECK = 0xC0000409  # what a Windows program returns when it stops itself after a failed check


def test_exit_codes_in_plain_words():
    assert "internal check" in describe_exit(WIN_CHECK) and "0xC0000409" in describe_exit(WIN_CHECK)
    assert "memory access" in describe_exit(0xC0000005)
    assert "memory access" in describe_exit(-11) and "signal 9" in describe_exit(137)
    assert describe_exit(1) == "exit code 1"
    log = ["I20261218 12:00:00.1 1 a.cc:1] reading", "W20261218 12:00:01.1 1 a.cc:2] skipping one",
           "E20261218 12:00:02.1 1 a.cc:3] Missing image or map dependency", "Check failed: ok"]
    assert error_lines(log) == (log[2], "Check failed: ok")


def test_runner_reports_how_colmap_stopped(tmp_path):
    r = ColmapRunner(sys.executable, tmp_path / "colmap.log")
    script = "import sys; print('E20261218 10:00:00.0 1 x.cc:1] no sources left'); sys.exit(3)"
    with pytest.raises(ColmapError) as err:
        r._subprocess([sys.executable, "-c", script], False)
    assert err.value.code == 3 and err.value.messages == ("E20261218 10:00:00.0 1 x.cc:1] no sources left",)
    assert "no sources left" in str(err.value) and "abort" in str(err.value)


def _with_tracks(rec):
    """Tie points of each image of a block: the points that project into it."""
    from topolux.dense.plan import visible_points

    for i in rec.poses:
        vis = visible_points(rec, i, rec.points)
        rec.observations[i] = Observations(np.zeros((len(vis), 2)), rec.point_ids[vis])
    return rec


def test_geometric_sources_come_from_the_depth_maps_only():
    rec = _with_tracks(block())
    names = [im.name for im in rec.images.values()]
    refs = names[::3]
    src = geometric_sources(rec, refs, 6)
    assert set(src) <= set(refs) and len(src) >= len(refs) - 2
    assert all(set(s) <= set(refs) and n not in s and 0 < len(s) <= 6 for n, s in src.items())
    # the nearest of the other depth maps is always among the sources
    by_name = {im.name: i for i, im in rec.images.items()}
    for n, s in src.items():
        near = min((m for m in refs if m != n),
                   key=lambda m: np.linalg.norm(rec.poses[by_name[n]].center - rec.poses[by_name[m]].center))
        assert near in s
    # same place, same direction: no angle between the rays, so no pair
    assert geometric_sources(rec, [names[0], names[0]], 6) == {}


def test_geometric_sources_without_tie_point_lists():
    rec = block()
    names = [im.name for im in rec.images.values()]
    src = geometric_sources(rec, names[::2], 4)
    assert src and all(len(s) <= 4 for s in src.values())


class CrashingRunner(FakeRunner):
    """Writes the maps of a share of the references of a pass, then stops like COLMAP on Windows."""

    def __init__(self, fail: dict):
        super().__init__()
        self.fail = fail  # pass number (1, 2, ...) -> share of the maps written before it stops
        self.passes = 0

    def __call__(self, cmd, required, optional=None, extra=None, span=(0, 1), passes=None):
        if cmd != "patch_match_stereo":
            return super().__call__(cmd, required, optional, extra, span, passes)
        self.passes += 1
        opts = {names[0]: v for names, v in (optional or {}).items()}
        self.calls.append((cmd, opts))
        ws = required["workspace_path"]
        refs = read_stereo_cfg(ws / "stereo" / "patch-match.cfg")
        self.refs = refs
        kind = "geometric" if opts.get("PatchMatchStereo.geom_consistency") else "photometric"
        share = self.fail.get(self.passes, 1.0)
        for n in refs[: int(round(share * len(refs)))]:
            for f in map_files(ws, n, kind):
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"map")
        if self.passes in self.fail:
            raise ColmapError("colmap patch_match_stereo failed", command="patch_match_stereo", code=WIN_CHECK,
                              messages=("E20261218 x.cc:1] stopped",))


def _run(tmp_path, runner, gpus=((0, 5800),), **dense):
    rec = _with_tracks(block())
    model = tmp_path / "model"
    model.mkdir(exist_ok=True)
    inp = DenseInput(rec, Similarity.identity(), tmp_path, tmp_path / "work", model, 2)
    return ColmapDense(runner=runner, gpus=list(gpus)).run(inp, DenseSection(**dense))


def _fusion(runner):
    return [o for c, o in runner.calls if c == "stereo_fusion"]


def test_a_stop_after_all_maps_were_written_goes_on(tmp_path):
    run = CrashingRunner({2: 1.0})  # the geometric pass writes every map, then stops
    res = _run(tmp_path, run)
    assert run.passes == 2 and res.info["fused_maps"] == "geometric"
    assert res.info["depth_maps"] == len(run.refs) and "warnings" not in res.info


def test_a_stop_half_way_runs_the_rest_with_one_gpu_job(tmp_path):
    run = CrashingRunner({2: 0.4})
    res = _run(tmp_path, run)
    pm = [o for c, o in run.calls if c == "patch_match_stereo"]
    assert len(pm) == 3 and "," in pm[1]["PatchMatchStereo.gpu_index"]
    assert pm[2]["PatchMatchStereo.gpu_index"] == "0"
    assert res.info["fused_maps"] == "geometric" and "one GPU job" in res.info["warnings"][0]


def test_geometric_pass_that_keeps_failing_falls_back_to_photometric_maps(tmp_path):
    run = CrashingRunner({2: 0.1, 3: 0.0})
    res = _run(tmp_path, run)
    assert len(_fusion(run)) == 1 and res.info["fused_maps"] == "photometric"
    ws = tmp_path / "work" / "colmap_dense"
    fused = (ws / "stereo" / "fusion.cfg").read_text().split()
    assert fused == maps_done(ws, fused, "photometric") and len(fused) == res.info["depth_maps"]
    assert "photometric depth maps" in res.info["warnings"][0] and "0xC0000409" in res.info["warnings"][0]


def test_photometric_pass_that_keeps_failing_says_why(tmp_path):
    run = CrashingRunner({1: 0.1, 2: 0.0})
    with pytest.raises(ColmapError) as err:
        _run(tmp_path, run)
    msg = str(err.value)
    assert "photometric pass" in msg and "internal check" in msg and "workers = 1" in msg
    assert "stopped" in msg and _fusion(run) == []


def test_one_gpu_job_is_not_run_twice(tmp_path):
    run = CrashingRunner({1: 0.1})
    with pytest.raises(ColmapError, match="photometric pass"):
        _run(tmp_path, run, workers=1)
    assert run.passes == 1


def test_missing_undistorted_images_are_named(tmp_path):
    class Undistorted(FakeRunner):
        def __call__(self, cmd, required, optional=None, extra=None, span=(0, 1), passes=None):
            super().__call__(cmd, required, optional, extra, span, passes)
            if cmd == "image_undistorter":
                images = required["output_path"] / "images"
                images.mkdir(parents=True, exist_ok=True)
                for k in range(1, 70):  # three of the 72 images could not be read
                    (images / f"IMG_{k:04d}.JPG").write_bytes(b"x")

    with pytest.raises(ColmapError, match=r"read 3 of the 72 images for dense matching \(first: IMG_0070.JPG\)"):
        _run(tmp_path, Undistorted())
