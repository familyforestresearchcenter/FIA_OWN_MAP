import os
from pathlib import Path
from time import perf_counter

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
from shapely.geometry import Polygon

from input_parcels.src.helpers.logging import LoggingSettings, StructuredLogger
from input_parcels.src.helpers.skip_ranges import _scan_layer_bad_ranges, find_gdb_skip_ranges, layer_skip_ranges


def test_layer_skip_ranges_returns_first_matching_layer_or_none() -> None:
    scan = {"Parcels": [(1, 3)], "PropertyPoints": [(4, 6)]}

    assert layer_skip_ranges(scan, "parcels", "Parcels") == [(1, 3)]
    assert layer_skip_ranges(scan, "Propertypoints") is None


def test_find_gdb_skip_ranges_returns_empty_map_when_scan_is_healthy(tmp_path: Path, monkeypatch) -> None:
    gdb_path = tmp_path / "DE.gdb"
    gdb_path.mkdir()
    logger = StructuredLogger(
        state_or_region="DE",
        settings=LoggingSettings(
            json_path=tmp_path / "DE_pipeline_log.json",
            debug_enabled=True,
            console_output=False,
        ),
    )

    monkeypatch.setattr(
        "input_parcels.src.helpers.skip_ranges.pyogrio.list_layers",
        lambda path: np.array([["Parcels", "MultiPolygon"]], dtype=object),
    )
    monkeypatch.setattr(
        "input_parcels.src.helpers.skip_ranges.pyogrio.read_info",
        lambda path, *, layer: {"features": 2, "fields": np.array(["PRCLDMPID"], dtype=object)},
    )
    monkeypatch.setattr(
        "input_parcels.src.helpers.skip_ranges.gpd.read_file",
        lambda path, *, layer, engine, rows, **kwargs: gpd.GeoDataFrame(
            {
                "PRCLDMPID": [f"id-{index}" for index in range(rows.start, rows.stop)],
                "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]) for _ in range(rows.start, rows.stop)],
            },
            geometry="geometry",
            crs="EPSG:4326",
        ),
    )
    skip_ranges = find_gdb_skip_ranges(gdb_path, logger=logger, chunk_size=1, probe_timeout_seconds=None)

    payload = logger.settings.json_path.read_text(encoding="utf-8")
    assert skip_ranges == {}
    assert '"used_repaired_copy": false' in payload
    assert "GDB_PREP_SCAN_PROGRESS" in payload


def test_find_gdb_skip_ranges_reports_bad_ranges_when_scan_fails(tmp_path: Path, monkeypatch) -> None:
    gdb_path = tmp_path / "AZ.gdb"
    gdb_path.mkdir()
    logger = StructuredLogger(
        state_or_region="AZ",
        settings=LoggingSettings(
            json_path=tmp_path / "AZ_pipeline_log.json",
            debug_enabled=True,
            console_output=False,
        ),
    )

    monkeypatch.setattr(
        "input_parcels.src.helpers.skip_ranges.pyogrio.list_layers",
        lambda path: np.array([["Parcels", "MultiPolygon"], ["Propertypoints", "Point"]], dtype=object),
    )

    def fake_read_info(path, *, layer):
        return {
            "features": 4 if layer == "Propertypoints" else 2,
            "fields": np.array(["PRCLDMPID"], dtype=object),
        }

    monkeypatch.setattr("input_parcels.src.helpers.skip_ranges.pyogrio.read_info", fake_read_info)

    def fake_read_file(path, *, layer, engine, rows, columns=None, ignore_geometry=False):
        start = rows.start
        stop = rows.stop
        if layer == "Propertypoints" and start == 2 and stop == 4:
            raise RuntimeError("bad chunk")
        size = stop - start
        return gpd.GeoDataFrame(
            {
                "PRCLDMPID": [f"id-{index}" for index in range(start, stop)],
                "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]) for _ in range(size)],
            },
            geometry="geometry",
            crs="EPSG:4326",
        )

    monkeypatch.setattr(    "input_parcels.src.helpers.skip_ranges.gpd.read_file", fake_read_file)
    skip_ranges = find_gdb_skip_ranges(gdb_path, logger=logger, chunk_size=2, window_size=2, probe_timeout_seconds=None)

    payload = logger.settings.json_path.read_text(encoding="utf-8")
    assert skip_ranges == {"Propertypoints": [(2, 4)]}
    assert '"used_repaired_copy": false' in payload
    assert "GDB_PREP_SCAN_FAILED" in payload
    assert "GDB_PREP_SCAN_PROGRESS" in payload
    assert "GDB_PREP_WINDOW_PROGRESS" in payload
    assert "GDB_PREP_RANGE_SKIPPED" in payload
    assert '"chunks_scanned": 2' in payload


def test_scan_layer_bad_ranges_skips_failed_windows_without_row_probes(monkeypatch, tmp_path: Path) -> None:
    logger = StructuredLogger(
        state_or_region="AZ",
        settings=LoggingSettings(
            json_path=tmp_path / "AZ_pipeline_log.json",
            debug_enabled=True,
            console_output=False,
        ),
    )
    row_probes: list[tuple[int, int]] = []

    def fake_read_file(path, *, layer, engine, rows, columns=None, ignore_geometry=False):
        start = rows.start
        stop = rows.stop
        if (start, stop) == (0, 8):
            raise RuntimeError("bad chunk")
        if (start, stop) == (4, 6):
            raise RuntimeError("bad window")
        if stop - start == 1:
            row_probes.append((start, stop))
        size = stop - start
        return gpd.GeoDataFrame(
            {
                "PRCLDMPID": [f"id-{index}" for index in range(start, stop)],
                "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]) for _ in range(size)],
            },
            geometry="geometry",
            crs="EPSG:4326",
        )

    monkeypatch.setattr(    "input_parcels.src.helpers.skip_ranges.gpd.read_file", fake_read_file)

    bad_ranges = _scan_layer_bad_ranges(Path("AZ.gdb"), "Propertypoints", 8, 8, 2, None, logger)

    assert bad_ranges == [(4, 6)]
    assert row_probes == []


def test_scan_layer_bad_ranges_marks_timed_out_window_as_bad_range(tmp_path: Path, monkeypatch) -> None:
    logger = StructuredLogger(
        state_or_region="AZ",
        settings=LoggingSettings(
            json_path=tmp_path / "AZ_pipeline_log.json",
            debug_enabled=True,
            console_output=False,
        ),
    )

    def fake_run_probe(gdb_path, layer_name, start, stop, *, timeout_seconds):
        if (start, stop) == (0, 8):
            return False, False
        if (start, stop) == (4, 6):
            return False, True
        return True, False

    monkeypatch.setattr("input_parcels.src.helpers.skip_ranges._run_probe", fake_run_probe)

    bad_ranges = _scan_layer_bad_ranges(Path("AZ.gdb"), "Propertypoints", 8, 8, 2, 2.0, logger)

    assert bad_ranges == [(4, 6)]


def test_az_propertypoints_corruption_regression_is_opt_in(tmp_path: Path) -> None:
    if os.environ.get("OWNERSHIP_PIPELINE_ENABLE_AZ_CORRUPTION") != "1":
        pytest.skip("Set OWNERSHIP_PIPELINE_ENABLE_AZ_CORRUPTION=1 to run the local AZ corruption regression.")
    gdb_env = os.environ.get("OWNERSHIP_PIPELINE_AZ_CORRUPTION_GDB")
    if not gdb_env:
        pytest.skip("Set OWNERSHIP_PIPELINE_AZ_CORRUPTION_GDB to the preserved AZ.gdb path.")

    gdb_path = Path(gdb_env)
    if not gdb_path.exists():
        pytest.skip(f"Missing AZ corruption fixture: {gdb_path}")

    chunk_start = int(os.environ.get("OWNERSHIP_PIPELINE_AZ_CORRUPTION_START", "2937500"))
    chunk_stop = int(os.environ.get("OWNERSHIP_PIPELINE_AZ_CORRUPTION_STOP", "2940625"))
    window_size = int(os.environ.get("OWNERSHIP_PIPELINE_AZ_CORRUPTION_WINDOW", "1024"))
    probe_timeout_seconds = float(os.environ.get("OWNERSHIP_PIPELINE_AZ_CORRUPTION_TIMEOUT", "2"))
    logger = StructuredLogger(
        state_or_region="AZ",
        settings=LoggingSettings(
            json_path=tmp_path / "AZ_corruption_regression_log.json",
            debug_enabled=True,
            console_output=False,
        ),
    )

    started = perf_counter()
    feature_count = int(pyogrio.read_info(str(gdb_path), layer="Propertypoints")["features"])
    bad_ranges = _scan_layer_bad_ranges(
        gdb_path,
        "Propertypoints",
        feature_count,
        chunk_stop - chunk_start,
        window_size,
        probe_timeout_seconds,
        logger,
        scan_start=chunk_start,
        scan_stop=chunk_stop,
    )
    elapsed = perf_counter() - started
    print({"elapsed_seconds": elapsed, "bad_range_count": len(bad_ranges), "first_bad_ranges": bad_ranges[:10]})

    assert bad_ranges
    payload = logger.settings.json_path.read_text(encoding="utf-8")
    assert "GDB_PREP_SCAN_FAILED" in payload
