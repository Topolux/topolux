from topolux.cli import main


def test_init_status_plugins(tmp_path, capsys):
    assert main(["init", str(tmp_path), "--crs", "EPSG:5254", "--control", "gcp.csv"]) == 0
    text = (tmp_path / "topolux.toml").read_text()
    assert 'target = "EPSG:5254"' in text and 'file = "gcp.csv"' in text
    assert main(["init", str(tmp_path)]) == 1  # no overwrite
    assert main(["status", "-c", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "sfm" in out and "control" in out
    assert main(["plugins"]) == 0
    assert "colmap" in capsys.readouterr().out


def test_run_reports_errors(tmp_path):
    main(["init", str(tmp_path)])
    assert main(["-q", "run", "-c", str(tmp_path)]) == 1  # no image folder


def test_format_times_lists_slowest_first():
    from topolux.cli import format_times

    out = format_times({"dsm": 2.0, "dense": 40.25, "mesh": 9.0}, 45.0).splitlines()
    assert [ln.split()[0] for ln in out] == ["dense", "mesh", "dsm", "total"]
    assert out[0].split()[1] == "40.2" or out[0].split()[1] == "40.3"
    assert out[-1].split()[1] == "45.0"
    assert "up to date" in format_times({}, 0.1)
