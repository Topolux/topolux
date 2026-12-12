"""Progress events, cancel and background jobs."""

import time

import pytest
from topolux.api import Project
from topolux.core.config import Config, dump_config, tomllib
from topolux.core.events import Cancelled, CancelToken, report_progress, reset_progress_hook, set_progress_hook
from topolux.core.pipeline import BaseStage, Pipeline


class StageA(BaseStage):
    name = "a"
    provides = ("a_out",)

    def run(self, ctx):
        for k in range(5):
            ctx.progress(k / 5, "")
        p = ctx.stage_dir(self.name) / "a.txt"
        p.write_text("a")
        return {"a_out": p}


class StageB(BaseStage):
    name = "b"
    requires = ("a_out",)
    provides = ("b_out",)
    delay = 0.0
    fail = False

    def run(self, ctx):
        for k in range(50):
            report_progress(k / 50, "working" if k == 0 else "")
            time.sleep(self.delay)
        if self.fail:
            raise ValueError("boom")
        p = ctx.stage_dir(self.name) / "b.txt"
        p.write_text("b")
        return {"b_out": p}


def _project(tmp_path, delay=0.0, fail=False):
    cfg = Config()
    cfg.base_dir = tmp_path
    project = Project(cfg)
    stage_b = type("B", (StageB,), {"delay": delay, "fail": fail})
    project._pipeline = Pipeline(cfg, [StageA, stage_b])
    return project


def test_events_and_skip(tmp_path):
    project = _project(tmp_path)
    events = []
    project.run(on_event=events.append)
    kinds = [(e.kind, e.stage) for e in events]
    assert kinds[0] == ("run_start", None) and kinds[-1] == ("run_done", None)
    assert kinds.index(("stage_start", "a")) < kinds.index(("stage_done", "a")) < kinds.index(("stage_start", "b"))
    assert ("stage_progress", "b") in kinds
    assert any(e.message == "working" for e in events)  # message changes are never dropped
    events.clear()
    project.run(on_event=events.append)
    assert [e.kind for e in events if e.stage] == ["stage_skip", "stage_skip"]


def test_job_cancel_and_resume(tmp_path):
    project = _project(tmp_path, delay=0.02)
    job = project.start()
    for ev in job.events(timeout=5):
        if ev.kind == "stage_progress" and ev.stage == "b":
            job.cancel()
    assert job.wait(5) and job.state == "cancelled"
    with pytest.raises(Cancelled):
        job.result()
    manifest = project.pipeline.load_manifest()["stages"]
    assert "a" in manifest and "b" not in manifest
    log = (tmp_path / "topolux_out" / "events.jsonl").read_text()
    assert log.count('"kind": "cancelled", "stage": "b"') == 1
    project._pipeline.stages["b"].delay = 0.0
    job = project.start()
    ctx = job.result()
    assert job.state == "done" and ctx.artifacts["b_out"].read_text() == "b"
    assert job.stage_fraction == {"a": 1.0, "b": 1.0}


def test_job_failure(tmp_path):
    project = _project(tmp_path, fail=True)
    job = project.start()
    errors = [e for e in job.events(timeout=5) if e.kind == "stage_error"]
    assert job.wait(5) and job.state == "failed"
    assert errors and errors[0].stage == "b" and "boom" in errors[0].message
    with pytest.raises(ValueError):
        job.result()


def test_report_progress_without_run_is_silent():
    report_progress(0.5, "nothing listens")
    token = CancelToken()
    hook = set_progress_hook(lambda f, m: token.check())
    try:
        report_progress(0.1)
        token.cancel()
        with pytest.raises(Cancelled):
            report_progress(0.2)
    finally:
        reset_progress_hook(hook)


def test_cancel_stops_external_process(tmp_path):
    import shutil

    from topolux.sfm.colmap import ColmapRunner

    sleep = shutil.which("sleep")
    if sleep is None:
        pytest.skip("no sleep command")
    runner = ColmapRunner(sleep, log_path=tmp_path / "log.txt")
    token = CancelToken()
    calls = []

    def hook(fraction, message):
        calls.append(message)
        if len(calls) > 2:
            token.cancel()
        token.check()

    h = set_progress_hook(hook)
    t0 = time.perf_counter()
    try:
        with pytest.raises(Cancelled):
            runner("30", {})
    finally:
        reset_progress_hook(h)
    assert time.perf_counter() - t0 < 5


def test_config_dump_roundtrip(tmp_path):
    cfg = Config.model_validate({
        "project": {"name": 'quote " and \\ slash'},
        "sfm": {"extra_args": {"feature_extractor": {"SiftExtraction.peak_threshold": 0.004}}},
        "adjust": {"refine_intrinsics": ["f", "k1"]},
        "dsm": {"resolution": 0.05},
    })
    text = dump_config(cfg)
    assert "[ortho]" not in text  # defaults are left out
    back = Config.model_validate(tomllib.loads(text))
    assert back.model_dump() == cfg.model_dump()
    full = Config.model_validate(tomllib.loads(dump_config(Config(), full=True)))
    assert full.model_dump() == Config().model_dump()
    project = Project.create(tmp_path / "p")
    project.config.dsm.resolution = 0.2
    project.save()
    project.reload()
    assert project.config.dsm.resolution == 0.2
