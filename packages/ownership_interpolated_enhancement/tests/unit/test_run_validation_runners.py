from __future__ import annotations

import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pytest
import rasterio
from rasterio.transform import Affine

from synthetic_rasters import TRANSFORM, forest_array, read_array, write_class_raster


REPO_ROOT = Path(__file__).resolve().parents[4]
VALIDATION_RUNNER = REPO_ROOT / "run_make_validation_raster.py"
GAP_RUNNER = REPO_ROOT / "run_measure_gap_sizes.py"


def run_runner(monkeypatch: pytest.MonkeyPatch, runner: Path, *args: str) -> int:
    monkeypatch.setattr(sys, "argv", [str(runner), *args])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_path(str(runner), run_name="__main__")
    return int(exit_info.value.code)


def validation_args(tmp_path: Path, *extra: str) -> tuple[str, ...]:
    return (
        "--input-path", str(tmp_path / "c.tif"),
        "--output-dir", str(tmp_path / "out"),
        "--seed", "5",
        "--holdout-fraction", "0.05",
        "--max-patch-area", "60",
        "--buffer-px", "3",
        "--tile-size", "64",
        *extra,
    )


def test_validation_runner_writes_named_outputs_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_class_raster(tmp_path / "c.tif", forest_array())
    out = tmp_path / "out"
    expected_names = {
        "US_Final_Collapsed_Forest_validation_s5.tif",
        "US_Final_Collapsed_Forest_validation_s5_truth.tif",
        "US_Final_Collapsed_Forest_validation_s5_manifest.json",
        "US_Final_Collapsed_Forest_validation_s5_dictionary.csv",
        "US_Final_Collapsed_Forest_validation_s5_log.json",
    }

    got_code = run_runner(monkeypatch, VALIDATION_RUNNER, *validation_args(tmp_path, "--window", "10,10,150,150"))
    captured = capsys.readouterr()
    windowed = out / "US_Final_Collapsed_Forest_validation_s5.tif"
    got_window_shape = read_array(windowed).shape
    with rasterio.open(windowed) as cropped:
        got_window_transform = cropped.transform
    expected_transform = TRANSFORM * Affine.translation(10, 10)
    got_refused = run_runner(monkeypatch, VALIDATION_RUNNER, *validation_args(tmp_path))
    refused_err = capsys.readouterr().err
    got_overwrite = run_runner(monkeypatch, VALIDATION_RUNNER, *validation_args(tmp_path, "--overwrite"))

    assert 0 == got_code
    assert (150, 150) == got_window_shape
    assert expected_transform == got_window_transform
    assert "[started] make_validation_raster" in captured.out
    assert "[completed] make_validation_raster" in captured.out
    assert expected_names == {p.name for p in out.iterdir()}
    assert 1 == got_refused
    assert "[failed] make_validation_raster" in refused_err
    assert 0 == got_overwrite
    assert (200, 200) == read_array(out / "US_Final_Collapsed_Forest_validation_s5.tif").shape


def test_validation_runner_reports_failure_for_bad_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    write_class_raster(tmp_path / "c.tif", forest_array())

    got_code = run_runner(monkeypatch, VALIDATION_RUNNER, *validation_args(tmp_path, "--window", "0,0,999,10"))

    assert 1 == got_code
    assert "[failed] make_validation_raster" in capsys.readouterr().err


def test_gap_runner_measures_window_and_refuses_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    array = forest_array()
    write_class_raster(tmp_path / "c.tif", array)
    out_path = tmp_path / "dist.json"
    args = ("--input-path", str(tmp_path / "c.tif"), "--output-path", str(out_path), "--band-rows", "16")

    got_code = run_runner(monkeypatch, GAP_RUNNER, *args, "--window", "0,0,200,120")
    captured = capsys.readouterr()
    got_refused = run_runner(monkeypatch, GAP_RUNNER, *args)
    refused_err = capsys.readouterr().err
    got_overwrite = run_runner(monkeypatch, GAP_RUNNER, *args, "--overwrite")

    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert 0 == got_code
    assert "[started] measure_gap_sizes" in captured.out
    assert "[completed] measure_gap_sizes" in captured.out
    assert 1 == got_refused
    assert "[failed] measure_gap_sizes" in refused_err
    assert 0 == got_overwrite
    assert [0, 0, 200, 200] == written["window"]
    assert 2 == written["component_count"]
    assert (tmp_path / "dist_log.json").is_file()
