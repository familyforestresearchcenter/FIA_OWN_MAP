from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin


RUNNER_PATH = Path(__file__).resolve().parents[4] / "run_collapse_forest_raster.py"


def write_encoded(path: Path) -> None:
    array = np.resize(np.array([0, 1, 5, 2, 19, 23, 20, 3], dtype=np.uint8), (20, 20))
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=20,
        width=20,
        count=1,
        dtype="uint8",
        crs="EPSG:5070",
        transform=from_origin(0, 600, 30, 30),
        nodata=0,
    ) as destination:
        destination.write(array, 1)


def run_runner(monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", [str(RUNNER_PATH), *args])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(RUNNER_PATH), run_name="__main__")
    return int(exit_info.value.code)


def test_runner_collapses_and_writes_default_log_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "encoded.tif"
    output_path = tmp_path / "collapsed.tif"
    write_encoded(input_path)

    got_code = run_runner(monkeypatch, "--input-path", str(input_path), "--output-path", str(output_path))

    captured = capsys.readouterr().out
    log = json.loads((tmp_path / "collapsed_log.json").read_text(encoding="utf-8"))
    assert 0 == got_code
    assert output_path.is_file()
    assert (tmp_path / "collapsed_dictionary.csv").is_file()
    assert "[started] collapse_forest_raster" in captured
    assert "[completed] collapse_forest_raster" in captured
    assert log["events"]["ERROR"] == []


def test_runner_refuses_existing_output_without_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    input_path = tmp_path / "encoded.tif"
    output_path = tmp_path / "collapsed.tif"
    write_encoded(input_path)
    output_path.write_bytes(b"existing")
    args = ("--input-path", str(input_path), "--output-path", str(output_path))

    got_refused_code = run_runner(monkeypatch, *args)
    got_refused_error = capsys.readouterr().err
    got_untouched = output_path.read_bytes()
    got_overwrite_code = run_runner(monkeypatch, *args, "--overwrite")

    assert 1 == got_refused_code
    assert "[failed] collapse_forest_raster" in got_refused_error
    assert b"existing" == got_untouched
    assert 0 == got_overwrite_code
    with rasterio.open(output_path) as output:
        assert "uint8" == output.dtypes[0]
