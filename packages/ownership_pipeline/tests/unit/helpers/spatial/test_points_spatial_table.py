from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from ownership_pipeline.logging import default_structured_logger
from ownership_pipeline.helpers.spatial.points_spatial_table import apply_points_to_parcels, read_points


INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", Path(__file__).resolve().parents[6] / "INPUTS"))
DE_GDB_PATH = INPUTS_ROOT / "State_GDBs" / "Completed" / "DE.gdb"


def test_points_spatial_table_reads_real_layer() -> None:
    if not DE_GDB_PATH.exists():
        pytest.skip(f"Missing real test fixture: {DE_GDB_PATH}")
    result = read_points(
        DE_GDB_PATH,
        keep_columns=("PRCLDMPID", "OWN1", "OWN2", "geometry"),
        rows=100,
    )

    assert "PRCLDMPID" in result.columns
    assert "OWN1" in result.columns
    assert "OWN2" in result.columns
    assert len(result) == 100


def test_points_spatial_table_joins_to_parcels() -> None:
    parcel_gdf = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["a", "b"],
            "geometry": [
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(2, 0), (2, 1), (3, 1), (3, 0)]),
            ],
            "JOIN_INDEX": [0, 1],
            "Centroid": [Point(0.5, 0.5), Point(2.5, 0.5)],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )
    points_gdf = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["a", "b"],
            "OWN1": ["ALPHA LLC", "BETA LLC"],
            "OWN2": ["", ""],
            "geometry": [Point(0.5, 0.5), Point(2.5, 0.5)],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )

    result = apply_points_to_parcels(parcel_gdf, points_gdf)

    assert list(result["OWN1"]) == ["ALPHA LLC", "BETA LLC"]


def test_points_spatial_table_recovers_from_unreadable_rows(monkeypatch, tmp_path: Path) -> None:
    def fake_read_info(path, *, layer):
        assert layer == "Propertypoints"
        return {"features": 6}

    def fake_read_file(path, *, layer, engine, columns, rows=None, ignore_geometry=False):
        start = rows.start
        stop = rows.stop
        if start == 0 and stop == 6:
            raise RuntimeError("full read failed")
        if start == 3 and stop == 6:
            raise RuntimeError("bad chunk")
        if start == 4 and stop == 6:
            raise RuntimeError("contains bad row")
        if start == 4 and stop == 5:
            raise RuntimeError("bad row")
        size = stop - start
        frame = gpd.GeoDataFrame(
            {
                "PRCLDMPID": [f"id-{index}" for index in range(start, stop)],
                "OWN1": [f"owner-{index}" for index in range(start, stop)],
                "OWN2": [""] * size,
                "MCAREOFNAM": [""] * size,
                "MHSNUMB": [""] * size,
                "MPREDIR": [""] * size,
                "MSTNAME": [""] * size,
                "MMODE": [""] * size,
                "geometry": [Point(float(index), float(index)) for index in range(start, stop)],
            },
            geometry="geometry",
            crs="EPSG:4269",
        )
        return frame

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.pyogrio.read_info", fake_read_info)
    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.gpd.read_file", fake_read_file)
    logger = default_structured_logger(
        base_dir=tmp_path,
        debug=True,
        console_output=False,
        issue_registry_path=Path(__file__).resolve().parents[6] / "config" / "fixed_issues.csv",
    )

    result = read_points(Path("AZ.gdb"), logger=logger, keep_columns=("PRCLDMPID", "OWN1", "OWN2", "geometry"))

    assert len(result) == 5
    assert "id-4" not in set(result["PRCLDMPID"])
    assert [event["issue_code"] for event in logger.issues["stage"]] == ["PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS"]
    metric_names = [record["name"] for record in logger.metrics["preprocessing"]]
    assert metric_names == ["fallback_row_count"]


def test_points_spatial_table_uses_chunked_recovery_for_large_full_reads(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []

    def fake_read_info(path, *, layer):
        assert layer == "Propertypoints"
        return {"features": 6}

    def fake_read_file(path, *, layer, engine, columns, rows=None, ignore_geometry=False):
        if rows is None:
            raise AssertionError("full-layer read should be skipped for large recovery path")
        start = rows.start
        stop = rows.stop
        calls.append((start, stop))
        size = stop - start
        return gpd.GeoDataFrame(
            {
                "PRCLDMPID": [f"id-{index}" for index in range(start, stop)],
                "OWN1": [f"owner-{index}" for index in range(start, stop)],
                "OWN2": [""] * size,
                "MCAREOFNAM": [""] * size,
                "MHSNUMB": [""] * size,
                "MPREDIR": [""] * size,
                "MSTNAME": [""] * size,
                "MMODE": [""] * size,
            }
        )

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.pyogrio.read_info", fake_read_info)
    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.gpd.read_file", fake_read_file)
    logger = default_structured_logger(
        base_dir=tmp_path,
        debug=True,
        console_output=False,
        issue_registry_path=Path(__file__).resolve().parents[6] / "config" / "fixed_issues.csv",
    )

    result = read_points(
        Path("AZ.gdb"),
        keep_columns=("PRCLDMPID", "OWN1", "OWN2"),
        include_geometry=False,
        recovery_chunk_size=2,
        chunked_recovery_feature_threshold=1,
        recovery_log_every_n_chunks=1,
        logger=logger,
    )

    payload = logger.settings.json_path.read_text(encoding="utf-8")
    assert len(result) == 6
    assert calls == [(0, 2), (2, 4), (4, 6)]
    assert "PROPERTY_POINTS_READ_STARTED" in payload
    assert "PROPERTY_POINTS_READ_PROGRESS" in payload
    assert "PROPERTY_POINTS_READ_COMPLETED" in payload


def test_points_spatial_table_logs_failed_chunk_ranges(monkeypatch, tmp_path: Path) -> None:
    def fake_read_info(path, *, layer):
        return {"features": 4}

    def fake_read_file(path, *, layer, engine, columns, rows=None, ignore_geometry=False):
        if rows is None:
            raise AssertionError("expected chunked recovery path")
        if rows.start == 2 and rows.stop == 4:
            raise RuntimeError("bad chunk")
        if rows.start == 2 and rows.stop == 3 and list(columns) != ["PRCLDMPID"]:
            raise RuntimeError("bad row")
        size = rows.stop - rows.start
        return gpd.GeoDataFrame(
            {
                "PRCLDMPID": [f"id-{index}" for index in range(rows.start, rows.stop)],
                "OWN1": [f"owner-{index}" for index in range(rows.start, rows.stop)],
                "OWN2": [""] * size,
                "MCAREOFNAM": [""] * size,
                "MHSNUMB": [""] * size,
                "MPREDIR": [""] * size,
                "MSTNAME": [""] * size,
                "MMODE": [""] * size,
            }
        )

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.pyogrio.read_info", fake_read_info)
    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.gpd.read_file", fake_read_file)
    logger = default_structured_logger(
        base_dir=tmp_path,
        debug=True,
        console_output=False,
        issue_registry_path=Path(__file__).resolve().parents[6] / "config" / "fixed_issues.csv",
    )

    result = read_points(
        Path("AZ.gdb"),
        keep_columns=("PRCLDMPID", "OWN1", "OWN2"),
        include_geometry=False,
        recovery_chunk_size=2,
        chunked_recovery_feature_threshold=1,
        recovery_log_every_n_chunks=1,
        logger=logger,
    )

    payload = logger.settings.json_path.read_text(encoding="utf-8")
    assert len(result) == 3
    assert "PROPERTY_POINTS_CHUNK_FAILED" in payload
    assert "PROPERTY_POINTS_ROW_SKIPPED" in payload
    assert '"prcldmpid": "id-2"' in payload


def test_points_spatial_table_skips_known_bad_ranges_without_reading_them(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []

    def fake_read_info(path, *, layer):
        return {"features": 6}

    def fake_read_file(path, *, layer, engine, columns, rows=None, ignore_geometry=False):
        calls.append((rows.start, rows.stop))
        if rows.start == 2 and rows.stop == 4:
            raise AssertionError("known bad range should be skipped")
        size = rows.stop - rows.start
        return gpd.GeoDataFrame(
            {
                "PRCLDMPID": [f"id-{index}" for index in range(rows.start, rows.stop)],
                "OWN1": [f"owner-{index}" for index in range(rows.start, rows.stop)],
                "OWN2": [""] * size,
                "MCAREOFNAM": [""] * size,
                "MHSNUMB": [""] * size,
                "MPREDIR": [""] * size,
                "MSTNAME": [""] * size,
                "MMODE": [""] * size,
            }
        )

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.pyogrio.read_info", fake_read_info)
    monkeypatch.setattr("ownership_pipeline.helpers.spatial.points_spatial_table.gpd.read_file", fake_read_file)
    logger = default_structured_logger(
        base_dir=tmp_path,
        debug=True,
        console_output=False,
        issue_registry_path=Path(__file__).resolve().parents[6] / "config" / "fixed_issues.csv",
    )

    result = read_points(
        Path("AZ.gdb"),
        keep_columns=("PRCLDMPID", "OWN1", "OWN2"),
        include_geometry=False,
        skip_ranges=[(2, 4)],
        recovery_chunk_size=2,
        logger=logger,
    )

    payload = logger.settings.json_path.read_text(encoding="utf-8")
    assert len(result) == 4
    assert set(result["PRCLDMPID"]) == {"id-0", "id-1", "id-4", "id-5"}
    assert calls == [(0, 2), (4, 6)]
    assert "PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS" in payload
