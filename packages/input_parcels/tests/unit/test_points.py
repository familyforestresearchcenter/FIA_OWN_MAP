from __future__ import annotations

import os
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import Point, Polygon

from input_parcels.src.helpers.logging import default_structured_logger
from input_parcels.src.helpers.points import apply_points_to_parcels, read_points


INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", Path(__file__).resolve().parents[4] / "INPUTS"))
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


def _fake_frame(start: int, stop: int) -> gpd.GeoDataFrame:
    size = stop - start
    return gpd.GeoDataFrame(
        {
            "PRCLDMPID": [f"id-{index}" for index in range(start, stop)],
            "OWN1": [f"owner-{index}" for index in range(start, stop)],
            "OWN2": [""] * size,
        }
    )


def test_points_spatial_table_skips_known_bad_ranges_without_reading_them(monkeypatch, tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []

    def fake_read_file(path, *, layer, engine, columns, rows=None, ignore_geometry=False):
        calls.append((rows.start, rows.stop))
        if rows.start == 2 and rows.stop == 4:
            raise AssertionError("known bad range should be skipped")
        return _fake_frame(rows.start, rows.stop)

    monkeypatch.setattr("input_parcels.src.helpers.points.pyogrio.read_info", lambda path, *, layer: {"features": 6})
    monkeypatch.setattr("input_parcels.src.helpers.points.gpd.read_file", fake_read_file)
    logger = default_structured_logger(
        base_dir=tmp_path,
        debug=True,
        console_output=False,
        issue_registry_path=Path(__file__).resolve().parents[4] / "config" / "fixed_issues.csv",
    )

    result = read_points(
        Path("AZ.gdb"),
        keep_columns=("PRCLDMPID", "OWN1", "OWN2"),
        include_geometry=False,
        skip_ranges=[(2, 4)],
        logger=logger,
    )

    assert len(result) == 4
    assert set(result["PRCLDMPID"]) == {"id-0", "id-1", "id-4", "id-5"}
    assert calls == [(0, 2), (4, 6)]
    assert [event["issue_code"] for event in logger.issues["stage"]] == ["PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS"]
    assert [record["name"] for record in logger.metrics["preprocessing"]] == ["fallback_row_count"]
    assert logger.issues["stage"][0]["details"]["skipped_row_count"] == 2


def test_points_read_failure_logs_error_type_only(monkeypatch, tmp_path: Path) -> None:
    def failing_read_file(*args, **kwargs):
        raise RuntimeError("secret detail")

    monkeypatch.setattr("input_parcels.src.helpers.points.gpd.read_file", failing_read_file)
    logger = default_structured_logger(
        base_dir=tmp_path,
        console_output=False,
        issue_registry_path=Path(__file__).resolve().parents[4] / "config" / "fixed_issues.csv",
    )

    with pytest.raises(RuntimeError, match="Unable to read property-point layer"):
        read_points(Path("AZ.gdb"), keep_columns=("PRCLDMPID",), include_geometry=False, logger=logger)

    details = logger.events_by_level["ERROR"][0]["details"]
    assert details["last_error_type"] == "RuntimeError"
    assert "secret detail" not in str(details)
