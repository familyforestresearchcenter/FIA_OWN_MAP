from pathlib import Path
import json

import geopandas as gpd
import pandas as pd
from pandas.testing import assert_frame_equal
from shapely.geometry import Point, Polygon

from input_parcels import LoggingSettings, StructuredLogger, build_parcel_table
from input_parcels import assembly as preprocessing_module


def test_build_parcel_table_logs_unreported_failure_once(tmp_path: Path, monkeypatch) -> None:
    logger = StructuredLogger(settings=LoggingSettings(json_path=tmp_path / "logs" / "preprocessing.json"))

    def failing_preprocess(*args, **kwargs):
        raise RuntimeError("C:\\private\\path failed")

    monkeypatch.setattr(preprocessing_module, "preprocess_parcels_from_gdb", failing_preprocess)

    try:
        build_parcel_table("gdb", "county", "tribal", "pad", logger=logger)
    except RuntimeError:
        pass
    else:
        raise AssertionError("expected RuntimeError")

    errors = logger.events_by_level["ERROR"]
    assert [event["issue_code"] for event in errors] == ["PARCEL_TABLE_BUILD_FAILED"]
    assert errors[0]["details"] == {"exception_type": "RuntimeError"}


def test_build_parcel_table_runs_full_preparation(tmp_path: Path, monkeypatch) -> None:
    logger = StructuredLogger(
        settings=LoggingSettings(json_path=tmp_path / "logs" / "preprocessing.json", debug_enabled=True)
    )
    parcel_table = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["1"],
            "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])],
            "JOIN_INDEX": [0],
            "Centroid": [Point(0.5, 0.5)],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )
    points_table = pd.DataFrame(
        {
            "PRCLDMPID": ["1"],
            "OWN1": ["ALPHA LLC"],
            "OWN2": [""],
            "MCAREOFNAM": [""],
            "MHSNUMB": [""],
            "MPREDIR": [""],
            "MSTNAME": [""],
            "MMODE": [""],
            "MUNITPRFX": [""],
            "MUNITNUM": [""],
            "MCITY": [""],
            "MSTATE": [""],
            "MZIP": [""],
            "MZIP4": [""],
        }
    )
    county_table = gpd.GeoDataFrame(
        {"COUNTYFP": ["001"], "NAME": ["Alpha"], "geometry": [Polygon([(-1, -1), (-1, 2), (2, 2), (2, -1)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )
    tribal_table = gpd.GeoDataFrame(
        {"Name": ["Tribe"], "IL_Flag": [1], "geometry": [Polygon([(-1, -1), (-1, 2), (2, 2), (2, -1)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )
    pad_table = gpd.GeoDataFrame(
        {"GOV_Flag": [2], "geometry": [Polygon([(-1, -1), (-1, 2), (2, 2), (2, -1)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )

    observed = {}

    def fake_preprocess_parcels_from_gdb(*args, **kwargs):
        observed["parcel_skip_ranges"] = kwargs.get("skip_ranges")
        return parcel_table

    def fake_read_points(*args, **kwargs):
        observed["point_skip_ranges"] = kwargs.get("skip_ranges")
        return points_table

    monkeypatch.setattr(preprocessing_module, "preprocess_parcels_from_gdb", fake_preprocess_parcels_from_gdb)
    monkeypatch.setattr(preprocessing_module, "read_counties", lambda *args, **kwargs: county_table)
    monkeypatch.setattr(preprocessing_module, "read_tribal_footprint", lambda *args, **kwargs: tribal_table)
    monkeypatch.setattr(preprocessing_module, "read_pad_footprint", lambda *args, **kwargs: pad_table)
    monkeypatch.setattr(preprocessing_module, "read_points", fake_read_points)

    result = build_parcel_table(
        "gdb",
        "county",
        "tribal",
        "pad",
        parcel_skip_ranges=[(1, 3)],
        point_skip_ranges=[(4, 6)],
        logger=logger,
    )

    assert result.loc[0, "OWN1"] == "ALPHA LLC"
    assert observed == {"parcel_skip_ranges": [(1, 3)], "point_skip_ranges": [(4, 6)]}
    assert logger.settings.json_path.exists()
    payload = json.loads(logger.settings.json_path.read_text(encoding="utf-8"))
    debug_events = payload["events"]["DEBUG"]
    step_names = [event["details"].get("step_name") for event in debug_events if event["issue_code"] == "STEP_TIMING_CAPTURED"]
    assert "points_read" in step_names
    assert "points_clean" in step_names
    assert "points_overlay" in step_names
    warn_events = [event for event in payload["events"]["WARN"] if event["issue_code"] == "PARCEL_ROWS_SKIPPED"]
    assert [event["details"]["skipped_row_count"] for event in warn_events] == [2]

def test_build_parcel_table_chunking_matches_unchunked_output(tmp_path: Path, monkeypatch) -> None:
    logger = StructuredLogger(
        settings=LoggingSettings(json_path=tmp_path / "logs" / "preprocessing_chunked.json", debug_enabled=True)
    )
    full_parcel_table = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["2", "1", "3"],
            "geometry": [
                Polygon([(2, 0), (2, 1), (3, 1), (3, 0)]),
                Polygon([(0, 0), (0, 1), (1, 1), (1, 0)]),
                Polygon([(4, 0), (4, 1), (5, 1), (5, 0)]),
            ],
            "JOIN_INDEX": [0, 1, 2],
            "Centroid": [Point(2.5, 0.5), Point(0.5, 0.5), Point(4.5, 0.5)],
        },
        geometry="geometry",
        crs="EPSG:4269",
    )
    points_table = pd.DataFrame(
        {
            "PRCLDMPID": ["1", "2", "3"],
            "OWN1": ["ALPHA LLC", "BETA LLC", "GAMMA LLC"],
            "OWN2": ["", "", ""],
            "MCAREOFNAM": ["", "", ""],
            "MHSNUMB": ["", "", ""],
            "MPREDIR": ["", "", ""],
            "MSTNAME": ["", "", ""],
            "MMODE": ["", "", ""],
            "MUNITPRFX": ["", "", ""],
            "MUNITNUM": ["", "", ""],
            "MCITY": ["", "", ""],
            "MSTATE": ["", "", ""],
            "MZIP": ["", "", ""],
            "MZIP4": ["", "", ""],
        }
    )
    county_table = gpd.GeoDataFrame(
        {"COUNTYFP": ["001"], "NAME": ["Alpha"], "geometry": [Polygon([(-1, -1), (-1, 2), (6, 2), (6, -1)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )
    tribal_table = gpd.GeoDataFrame(
        {"Name": ["Tribe"], "IL_Flag": [1], "geometry": [Polygon([(-1, -1), (-1, 2), (6, 2), (6, -1)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )
    pad_table = gpd.GeoDataFrame(
        {"GOV_Flag": [2], "geometry": [Polygon([(-1, -1), (-1, 2), (6, 2), (6, -1)])]},
        geometry="geometry",
        crs="EPSG:4269",
    )
    monkeypatch.setattr(preprocessing_module, "parcel_feature_count", lambda *args, **kwargs: 3)
    monkeypatch.setattr(preprocessing_module, "point_feature_count", lambda *args, **kwargs: 3)
    monkeypatch.setattr(preprocessing_module, "read_parcel_id_order", lambda *args, **kwargs: pd.Index(["2", "1", "3"]))
    monkeypatch.setattr(preprocessing_module, "preprocess_parcels_from_gdb", _fake_preprocess_parcels(full_parcel_table))
    monkeypatch.setattr(preprocessing_module, "read_counties", lambda *args, **kwargs: county_table)
    monkeypatch.setattr(preprocessing_module, "read_tribal_footprint", lambda *args, **kwargs: tribal_table)
    monkeypatch.setattr(preprocessing_module, "read_pad_footprint", lambda *args, **kwargs: pad_table)
    monkeypatch.setattr(preprocessing_module, "read_points", _fake_read_points(points_table))

    unchunked = build_parcel_table("gdb", "county", "tribal", "pad", logger=logger)
    chunked = build_parcel_table("gdb", "county", "tribal", "pad", parcel_chunk_size=2, logger=logger)

    assert_frame_equal(pd.DataFrame(unchunked), pd.DataFrame(chunked), check_dtype=False)


def _fake_preprocess_parcels(parcel_table: gpd.GeoDataFrame):
    def _preprocess(*args, rows=None, **kwargs):
        if rows is None:
            return parcel_table.copy()
        if isinstance(rows, int):
            return parcel_table.iloc[:rows].copy()
        chunk = parcel_table.iloc[rows.start : rows.stop].copy()
        return chunk.iloc[::-1].reset_index(drop=True)

    return _preprocess


def _fake_read_points(points_table: pd.DataFrame):
    def _read_points(*args, rows=None, **kwargs):
        if rows is None:
            return points_table.copy()
        if isinstance(rows, int):
            return points_table.iloc[:rows].copy()
        return points_table.iloc[rows.start : rows.stop].copy()

    return _read_points
