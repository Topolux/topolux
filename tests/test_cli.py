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
