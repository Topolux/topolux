"""Replacing a file that another program holds open for a moment."""

import os

import pytest
from topolux.core import files
from topolux.core.files import replace_file


def test_replace_file_tries_again_while_the_target_is_held(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    src.write_text("new")
    dst.write_text("old")
    real, calls = os.replace, []

    def held(a, b):
        calls.append(1)
        if len(calls) < 3:
            raise PermissionError(13, "Access is denied")
        real(a, b)

    monkeypatch.setattr(files.os, "replace", held)
    monkeypatch.setattr(files.time, "sleep", lambda s: None)
    assert replace_file(src, dst) == dst
    assert dst.read_text() == "new" and not src.exists() and len(calls) == 3


def test_replace_file_gives_up_after_a_while(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a.json"
    src.write_text("new")

    def held(a, b):
        raise PermissionError(13, "Access is denied")

    waits = []
    monkeypatch.setattr(files.os, "replace", held)
    monkeypatch.setattr(files.time, "sleep", waits.append)
    with pytest.raises(PermissionError):
        replace_file(src, dst)
    assert waits == list(files.REPLACE_WAITS) and sum(waits) < 3
