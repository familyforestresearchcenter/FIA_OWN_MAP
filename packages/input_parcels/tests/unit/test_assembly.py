from pathlib import Path
import json

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point, Polygon

from input_parcels import LoggingSettings, StructuredLogger, build_parcel_table
from input_parcels.src.scripts import assembly as preprocessing_module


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


