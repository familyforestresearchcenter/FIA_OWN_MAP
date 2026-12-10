import os
import json
import shutil
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import geopandas as gpd
import numpy as np
import pyogrio
import pytest
from shapely.geometry import Point, Polygon, box

from ownership_pipeline.helpers.spatial.gdb_prep import (
    _scan_layer_bad_ranges, find_gdb_skip_ranges, load_prepared_gdb_manifest,
    prepare_state_gdb, prepared_input_provenance, write_prepared_gdb_manifest,
)
from ownership_pipeline.helpers.spatial.points_spatial_table import DEFAULT_POINT_COLUMNS
from ownership_pipeline.helpers.spatial.points_spatial_table import apply_points_to_parcels, clean_points, read_points
from ownership_pipeline.helpers.spatial.parcel_spatial_table import read_parcels
from ownership_pipeline.dataset import OwnershipDataset
from ownership_pipeline.logging import LogDefinitions, LoggingSettings, StructuredLogger
from ownership_pipeline.orchestrator import default_ownership_pipeline_orchestrator


@pytest.fixture
def prep_logger(tmp_path: Path) -> StructuredLogger:
    return StructuredLogger(
        state_or_region="AZ",
        settings=LoggingSettings(
            json_path=tmp_path / "input_log.json", debug_enabled=True, console_output=False,
            issue_registry_path=Path(__file__).resolve().parents[6] / "config" / "fixed_issues.csv",
            fail_on_unknown_issue_code=True,
        ),
    )


def _write_county(
    source: Path, fips: str, *, point: bool = False, apns=None, owners=None, geometries=None, ids=None,
) -> Path:
    source.mkdir(parents=True, exist_ok=True)
    apns = ["0007"] if apns is None else apns
    columns = {"FIPS": [fips] * len(apns), "PARCELAPN": apns}
    if ids is not None:
        columns["PRCLDMPID"] = ids
    if point:
        columns.update({column: [""] * len(apns) for column in DEFAULT_POINT_COLUMNS if column != "MCAREOFNAM"})
        columns["OWN1"] = ["SYNTHETIC OWNER"] * len(apns) if owners is None else owners
    geometries = geometries if geometries is not None else [
        Point(index + 0.5, 0.5) if point else box(index, 0, index + 1, 1) for index in range(len(apns))
    ]
    table = gpd.GeoDataFrame(columns, geometry=geometries, crs="EPSG:4269")
    path = source / f"{'ParcelPoints' if point else 'Parcels'}_{fips}.shp"
    pyogrio.write_dataframe(table, path, driver="ESRI Shapefile")
    return path


def test_prepare_state_gdb_appends_counties_and_preserves_join_identity(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    for fips in ("04003", "04005"):
        _write_county(source, fips)
        _write_county(source, fips, point=True, owners=["A" if fips == "04003" else "A LONGER SYNTHETIC OWNER NAME"])
    (source / "Parcels_04003.zip").write_bytes(b"companion ZIP is not imported")
    original_files = {path.name: path.read_bytes() for path in source.iterdir()}
    output = tmp_path / "prepared" / "AZ.gdb"

    actual_path = prepare_state_gdb(source, output, logger=prep_logger)

    assert output == actual_path
    parcels = pyogrio.read_dataframe(output, layer="parcels", fid_as_index=True)
    points = pyogrio.read_dataframe(output, layer="Propertypoints", fid_as_index=True)
    expected = ["04003:0007", "04005:0007"]
    assert expected == parcels["PRCLDMPID"].tolist()
    assert expected == points["PRCLDMPID"].tolist()
    assert ["04003", "04005"] == parcels["FIPS"].tolist()
    assert ["0007", "0007"] == parcels["PARCELAPN"].tolist()
    assert ["A", "A LONGER SYNTHETIC OWNER NAME"] == points["OWN1"].tolist()
    actual_join = apply_points_to_parcels(
        read_parcels(output),
        clean_points(read_points(output, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert expected == actual_join["PRCLDMPID"].tolist()
    assert ["A", "A LONGER SYNTHETIC OWNER NAME"] == actual_join["OWN1"].tolist()
    assert points["MCAREOFNAM"].fillna("").eq("").all()
    assert parcels.crs.to_epsg() == points.crs.to_epsg() == 4269
    assert parcels.geometry.bounds.values.tolist() == [[0.0, 0.0, 1.0, 1.0]] * 2
    assert points.index.is_unique and parcels.index.is_unique
    assert {path.name: path.read_bytes() for path in source.iterdir()} == original_files
    assert any(event["issue_code"] == "STATE_INPUT_WARNING" for event in prep_logger.events)
    assert all("SYNTHETIC OWNER" not in str(event) for event in prep_logger.events)
    completed = prep_logger.events[-1]
    assert "STATE_INPUT_COMPLETED" == completed["issue_code"]
    assert {"parcels": 2, "Propertypoints": 2} == completed["details"]["feature_counts"]
    assert completed["details"]["elapsed_seconds"] >= 0
    assert prep_logger.metrics["state_input"]
    inventory = [record for record in prep_logger.metrics["state_input"] if record["name"] == "county_layer_count"]
    assert 1 == len(inventory)
    assert 4 == inventory[0]["value"]
    assert "layers" == inventory[0]["unit"]
    assert {"point_layer_count": 2, "polygon_layer_count": 2} == inventory[0]["details"]
    assert not list(output.parent.glob(".AZ_prepare_*"))


def test_prepare_state_gdb_passes_existing_state_through_without_rewriting(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")
    _write_county(source, "04003", point=True)
    prepared = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)
    before = {p.name: p.read_bytes() for p in prepared.iterdir() if p.is_file()}
    unused = tmp_path / "unused" / "AZ.gdb"

    actual = prepare_state_gdb(prepared, prepared, logger=prep_logger)

    assert prepared == actual
    assert before == {p.name: p.read_bytes() for p in prepared.iterdir() if p.is_file()}
    assert not unused.exists()
    assert prep_logger.events[-1]["details"]["compiled"] is False


def test_prepared_manifest_survives_transfer_and_preserves_scan_ranges(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "source"
    _write_county(source, "04003")
    _write_county(source, "04003", point=True)
    prepared = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)
    archive = tmp_path / "2015.7z"
    archive.write_bytes(b"synthetic source archive")
    provenance = prepared_input_provenance(archive)
    manifest_path = tmp_path / "prepared_input.json"
    write_prepared_gdb_manifest(
        prepared, manifest_path, year=2015, skip_ranges={"parcels": [(0, 1)]}, provenance=provenance,
    )
    transferred = tmp_path / "transfer" / "AZ.gdb"
    shutil.copytree(prepared, transferred)

    actual = load_prepared_gdb_manifest(transferred, manifest_path, year=2015, provenance=provenance)

    assert {"parcels": [[0, 1]]} == actual["skip_ranges"]
    assert {"parcels": 1, "Propertypoints": 1} == actual["feature_counts"]
    assert "AZ" == actual["state"]
    assert actual["gdb_files"]
    assert all(not Path(name).is_absolute() for name in actual["gdb_files"])
    assert str(tmp_path) not in manifest_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("problem", [
    "year", "state", "status", "version", "counts", "boolean_counts", "hash", "extra_file", "provenance",
    "missing_ranges", "unknown_layer", "negative_range", "reversed_range", "outside_range",
    "boolean_range", "overlapping_ranges", "malformed_json",
])
def test_prepared_manifest_rejects_stale_or_invalid_inputs(tmp_path: Path, prep_logger, problem: str) -> None:
    source = tmp_path / "source"
    _write_county(source, "04003")
    prepared = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)
    path = tmp_path / "prepared_input.json"
    provenance = {"source": "synthetic"}
    manifest = write_prepared_gdb_manifest(prepared, path, year=2015, skip_ranges={}, provenance=provenance)
    if problem in ("year", "state", "status", "version"):
        field, value = {
            "year": ("year", 2025), "state": ("state", "DE"),
            "status": ("status", "pending"), "version": ("schema_version", 2),
        }[problem]
        manifest[field] = value
    elif problem == "counts":
        manifest["feature_counts"]["parcels"] = 2
    elif problem == "boolean_counts":
        manifest["feature_counts"]["parcels"] = True
    elif problem == "hash":
        manifest["gdb_files"][next(iter(manifest["gdb_files"]))] = "incorrect"
    elif problem == "extra_file":
        (prepared / "unrecorded.txt").write_text("unexpected", encoding="utf-8")
    elif problem == "provenance":
        manifest["provenance"] = {"source": "different"}
    else:
        manifest["skip_ranges"] = {
            "missing_ranges": None, "unknown_layer": {"other": []},
            "negative_range": {"parcels": [[-1, 1]]}, "reversed_range": {"parcels": [[1, 0]]},
            "outside_range": {"parcels": [[0, 2]]}, "boolean_range": {"parcels": [[False, 1]]},
            "overlapping_ranges": {"parcels": [[0, 1], [0, 1]]}, "malformed_json": {},
        }[problem]
    path.write_text("{" if problem == "malformed_json" else json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError):
        load_prepared_gdb_manifest(prepared, path, year=2015, provenance=provenance)


def test_prepare_state_gdb_excludes_blank_point_apns_without_losing_parcels(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003", apns=["0007", "0008", "0009"])
    _write_county(
        source, "04003", point=True, apns=[" 0007 ", None, "", "   ", "0008"],
        owners=["FIRST OWNER", "EXCLUDED OWNER", "EXCLUDED OWNER", "EXCLUDED OWNER", "SECOND OWNER"],
    )
    original_files = {path.name: path.read_bytes() for path in source.iterdir()}
    output = tmp_path / "prepared" / "AZ.gdb"

    actual = prepare_state_gdb(source, output, logger=prep_logger)

    points = pyogrio.read_dataframe(actual, layer="Propertypoints")
    assert ["04003:0007", "04003:0008"] == points["PRCLDMPID"].tolist()
    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert ["04003:0007", "04003:0008", "04003:0009"] == joined["PRCLDMPID"].tolist()
    assert ["FIRST OWNER", "SECOND OWNER"] == joined["OWN1"].iloc[:2].tolist()
    assert bool(joined["OWN1"].isna().iloc[2])
    warnings = [
        event for event in prep_logger.events
        if event["details"].get("reason") == "missing_point_apn"
    ]
    assert 1 == len(warnings)
    assert "WARN" == warnings[0]["level"]
    expected = {
        "reason": "missing_point_apn", "source_name": "ParcelPoints_04003.shp",
        "layer_name": "Propertypoints", "county_fips": "04003",
        "source_row_count": 5, "excluded_row_count": 3, "retained_row_count": 2,
    }
    assert expected == warnings[0]["details"]
    assert {"parcels": 3, "Propertypoints": 2} == prep_logger.events[-1]["details"]["feature_counts"]
    assert original_files == {path.name: path.read_bytes() for path in source.iterdir()}
    payload = prep_logger.settings.json_path.read_text(encoding="utf-8")
    assert "EXCLUDED OWNER" not in payload
    assert "FIRST OWNER" not in payload


@pytest.mark.parametrize("with_valid_county", [False, True])
def test_prepare_state_gdb_handles_county_with_only_blank_point_apns(
    tmp_path: Path, prep_logger, with_valid_county: bool,
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")
    _write_county(source, "04003", point=True, apns=[None, "", "   "])
    if with_valid_county:
        _write_county(source, "04005")
        _write_county(source, "04005", point=True)

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    expected = {"parcels": 2, "Propertypoints": 1} if with_valid_county else {"parcels": 1, "Propertypoints": 0}
    assert expected == prep_logger.events[-1]["details"]["feature_counts"]
    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert expected["parcels"] == len(joined)
    assert bool(joined["OWN1"].isna().iloc[0])
    if with_valid_county:
        assert "SYNTHETIC OWNER" == joined["OWN1"].iloc[1]
    warnings = [
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "missing_point_apn"
    ]
    assert 3 == warnings[0]["source_row_count"] == warnings[0]["excluded_row_count"]
    assert 0 == warnings[0]["retained_row_count"]


@pytest.mark.parametrize("fips", [None, "", "04005"])
def test_prepare_state_gdb_rejects_invalid_fips_even_when_point_apn_is_blank(
    tmp_path: Path, prep_logger, fips: str | None,
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")
    point_path = _write_county(source, "04003", point=True, apns=[""])
    table = pyogrio.read_dataframe(point_path).assign(FIPS=fips)
    pyogrio.write_dataframe(table, point_path, driver="ESRI Shapefile")
    output = tmp_path / "prepared" / "AZ.gdb"

    with pytest.raises(ValueError, match="FIPS inconsistent"):
        prepare_state_gdb(source, output, logger=prep_logger)

    assert not output.exists()
    assert "STATE_INPUT_FAILED" == prep_logger.events[-1]["issue_code"]
    inventory = [record for record in prep_logger.metrics["state_input"] if record["name"] == "county_layer_count"]
    assert 2 == inventory[0]["value"]
    assert {"point_layer_count": 1, "polygon_layer_count": 1} == inventory[0]["details"]


@pytest.mark.parametrize("apn", [None, "", "   "])
def test_prepare_state_gdb_retains_blank_key_polygons_with_synthetic_ids(tmp_path: Path, prep_logger, apn: str | None) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003", apns=[apn])
    output = tmp_path / "prepared" / "AZ.gdb"

    actual = prepare_state_gdb(source, output, logger=prep_logger)

    parcels = pyogrio.read_dataframe(actual, layer="parcels")
    assert ["SYNTHETIC:04003:1"] == parcels["PRCLDMPID"].tolist()
    assert parcels["PARCELAPN"].fillna("").eq("").all()
    assert 0 == pyogrio.read_info(actual, layer="Propertypoints")["features"]
    assert "STATE_INPUT_COMPLETED" == prep_logger.events[-1]["issue_code"]
    payload = json.loads(prep_logger.settings.json_path.read_text(encoding="utf-8"))
    inventory = [record for record in payload["metrics"]["state_input"] if record["name"] == "county_layer_count"]
    assert 1 == inventory[0]["value"]
    assert {"point_layer_count": 0, "polygon_layer_count": 1} == inventory[0]["details"]


@pytest.mark.parametrize("geometry_case", ["missing", "empty", "all_missing"])
def test_prepare_state_gdb_preserves_unlocated_point_attributes_for_id_joins(
    tmp_path: Path, prep_logger, monkeypatch, geometry_case: str,
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003", apns=["0007", "0008", "0009"], ids=["SUPPLIED", None, None])
    point_path = _write_county(
        source, "04003", point=True, apns=["0007", "0008", None, "UNK", "0009"],
        ids=["SUPPLIED", None, None, None, None],
        owners=["FIRST OWNER", "SECOND OWNER", "EXCLUDED OWNER", "EXCLUDED OWNER", "THIRD OWNER"],
        geometries=[None, None, None, None, None if geometry_case == "all_missing" else Point(2.5, 0.5)],
    )
    original = {path.name: path.read_bytes() for path in source.iterdir()}
    if geometry_case == "empty":
        read_file = gpd.read_file

        def read_with_empty_point(path, *args, **kwargs):
            table = read_file(path, *args, **kwargs)
            if Path(path) == point_path:
                table.loc[1, "geometry"] = Point()
            return table

        monkeypatch.setattr(gpd, "read_file", read_with_empty_point)

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    points = pyogrio.read_dataframe(actual, layer="Propertypoints")
    expected = ["SUPPLIED", "04003:0008", "04003:0009"]
    assert expected == points["PRCLDMPID"].tolist()
    assert [True, True, geometry_case == "all_missing"] == points.geometry.isna().tolist()
    joined = apply_points_to_parcels(
        read_parcels(actual),
        clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS, include_geometry=False)),
    )
    assert expected == joined["PRCLDMPID"].tolist()
    assert ["FIRST OWNER", "SECOND OWNER", "THIRD OWNER"] == joined["OWN1"].tolist()
    assert {} == find_gdb_skip_ranges(actual, logger=prep_logger)
    prep_logger.flush()
    payload = json.loads(prep_logger.settings.json_path.read_text(encoding="utf-8"))
    warnings = [
        event for events in payload["events"].values() for event in events
        if event["details"].get("reason") == "unavailable_point_geometry"
    ]
    affected = 5 if geometry_case == "all_missing" else 4
    expected_warning = {
        "reason": "unavailable_point_geometry", "source_name": "ParcelPoints_04003.shp",
        "layer_name": "Propertypoints", "county_fips": "04003", "source_row_count": 5,
        "affected_row_count": affected, "missing_geometry_count": affected - (geometry_case == "empty"),
        "empty_geometry_count": int(geometry_case == "empty"), "incompatible_geometry_count": 0,
        "retained_unavailable_geometry_count": affected - 2, "excluded_unavailable_geometry_count": 2,
        "ownership_policy": "attribute_join_by_parcel_id",
    }
    assert [expected_warning] == [event["details"] for event in warnings]
    assert ["WARN"] == [event["level"] for event in warnings]
    assert "OWNER" not in json.dumps(payload)
    assert original == {path.name: path.read_bytes() for path in source.iterdir()}


@pytest.mark.parametrize(
    ("point", "geometry", "expected_counts", "expected_types"),
    [
        (False, None, [1, 0, 0], {}),
        (False, Polygon(), [0, 1, 0], {}),
        (False, Point(0, 0), [0, 0, 1], {"Point": 1}),
        (True, box(0, 0, 1, 1), [0, 0, 1], {"Polygon": 1}),
    ],
    ids=["missing_polygon", "empty_polygon", "wrong_polygon_type", "wrong_point_type"],
)
def test_prepare_state_gdb_reports_distinct_geometry_failure_counts(
    tmp_path: Path, prep_logger, monkeypatch, point: bool, geometry, expected_counts: list[int], expected_types: dict,
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")
    path = _write_county(source, "04003", point=True) if point else source / "Parcels_04003.shp"
    read_file = gpd.read_file

    def read_with_geometry_issue(source_path, *args, **kwargs):
        table = read_file(source_path, *args, **kwargs)
        if Path(source_path) == path:
            table.loc[0, "geometry"] = geometry
        return table

    monkeypatch.setattr(gpd, "read_file", read_with_geometry_issue)
    output = tmp_path / "prepared" / "AZ.gdb"

    with pytest.raises(ValueError, match="incompatible geometry"):
        prepare_state_gdb(source, output, logger=prep_logger)

    assert not output.exists()
    failures = [event for event in prep_logger.events if event["issue_code"] == "STATE_INPUT_FAILED"]
    assert 1 == len(failures)
    details = failures[0]["details"]
    assert "incompatible_geometry" == details["reason"]
    assert 1 == details["affected_row_count"]
    assert expected_counts == [
        details["missing_geometry_count"], details["empty_geometry_count"], details["incompatible_geometry_count"],
    ]
    assert expected_types == details["incompatible_geometry_type_counts"]
    assert path.name == details["source_name"]
    assert details["elapsed_seconds"] >= 0
    assert "SYNTHETIC OWNER" not in prep_logger.settings.json_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "unavailable_apns", [[None, "", None], [" unk ", "WATER", "uNk"], [" row ", "ROW", "Row"]],
    ids=["blank", "placeholder", "right_of_way"],
)
def test_prepare_state_gdb_collapses_missing_key_stacks_and_keeps_synthetic_parcels_unknown(
    tmp_path: Path, prep_logger, unavailable_apns: list[str | None],
) -> None:
    source = tmp_path / "AZ"
    _write_county(
        source, "04003", apns=["0007", *unavailable_apns],
        geometries=[
            box(0, 0, 1, 1), box(2, 0, 3, 1),
            Polygon([(2, 0), (2.5, 0), (3, 0), (3, 1), (2, 1)]), box(4, 0, 5, 1),
        ],
    )
    _write_county(
        source, "04003", point=True, apns=["0007", *unavailable_apns, "9999"],
        owners=["IDENTIFIED OWNER", "UNJOINABLE OWNER", "IGNORED OWNER", "OUTSIDE OWNER", "VALID UNMATCHED OWNER"],
        geometries=[Point(0.5, 0.5), Point(2.5, 0.5), Point(0.5, 0.5), Point(9, 0.5), Point(2.5, 0.5)],
    )
    original = {path.name: path.read_bytes() for path in source.iterdir()}

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    expected = ["04003:0007", "SYNTHETIC:04003:2", "SYNTHETIC:04003:4"]
    parcels = pyogrio.read_dataframe(actual, layer="parcels")
    points = pyogrio.read_dataframe(actual, layer="Propertypoints")
    assert expected == parcels["PRCLDMPID"].tolist()
    assert ["04003:0007", "04003:9999"] == points["PRCLDMPID"].tolist()
    assert ["0007", "9999"] == points["PARCELAPN"].tolist()
    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert expected == joined["PRCLDMPID"].tolist()
    assert "IDENTIFIED OWNER" == joined["OWN1"].iloc[0]
    assert joined["OWN1"].iloc[1:].isna().all()
    assert parcels.geometry.iloc[1].equals(box(2, 0, 3, 1))
    assert parcels.geometry.iloc[2].equals(box(4, 0, 5, 1))
    payload = json.loads(prep_logger.settings.json_path.read_text(encoding="utf-8"))
    limitations = [
        event["details"] for events in payload["events"].values() for event in events
        if event["details"].get("reason") == "missing_parcel_id"
    ]
    expected_limitation = {
        "reason": "missing_parcel_id", "county_fips": "04003",
        "missing_parcel_id_count": 3, "collapsed_row_count": 1, "synthetic_parcel_count": 2,
        "ownership_policy": "unknown_without_point_attributes",
    }
    assert [expected_limitation] == limitations
    assert {"parcels": 3, "Propertypoints": 2} == payload["events"]["DEBUG"][-1]["details"]["feature_counts"]
    assert all("OWNER" not in str(event) for events in payload["events"].values() for event in events)
    assert original == {path.name: path.read_bytes() for path in source.iterdir()}
    orchestrator = replace(default_ownership_pipeline_orchestrator(), logger=prep_logger)
    classified = orchestrator.classify_dataset(
        OwnershipDataset.from_parcel_table(joined), owner1_col="OWN1", owner2_col="OWN2", max_workers=1,
    )
    assert [-99, -99] == classified.table["owncd"].iloc[1:].tolist()
    matched = orchestrator.match_dataset(classified, owner1_col="OWN1", owner2_col="OWN2", max_workers=1)
    resolved = orchestrator.resolve_ownership_overrides(matched.assign(OWNERSHIP_OVERRIDE_FLAG=[0, 0, 0]))
    assert expected == resolved.table["PRCLDMPID"].tolist()
    assert [-99, -99] == resolved.table["owncd"].iloc[1:].tolist()
    overlaid = orchestrator.resolve_ownership_overrides(matched.assign(OWNERSHIP_OVERRIDE_FLAG=[0, 2, 1]))
    assert [26, 44] == overlaid.table["owncd"].iloc[1:].tolist()


@pytest.mark.parametrize("marker", ["UNK", " unk ", "UnK", "WATER", " water ", "Water", "ROW", " row ", "Row"])
def test_prepare_state_gdb_replaces_placeholder_keys_without_changing_real_apns(
    tmp_path: Path, prep_logger, marker: str,
) -> None:
    source = tmp_path / "AZ"
    apns = ["0007", marker, marker, "UNK-12", "WATER-1", "ROW-1", "ARROW"]
    _write_county(source, "04003", apns=apns)
    _write_county(
        source, "04003", point=True, apns=apns,
        owners=["IDENTIFIED OWNER", "EXCLUDED OWNER", "EXCLUDED OWNER", *(["OTHER OWNER"] * 4)],
    )
    original = {path.name: path.read_bytes() for path in source.iterdir()}

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    parcels = pyogrio.read_dataframe(actual, layer="parcels")
    points = pyogrio.read_dataframe(actual, layer="Propertypoints")
    expected = [
        "04003:0007", "SYNTHETIC:04003:2", "SYNTHETIC:04003:3",
        "04003:UNK-12", "04003:WATER-1", "04003:ROW-1", "04003:ARROW",
    ]
    assert expected == parcels["PRCLDMPID"].tolist()
    assert parcels["PRCLDMPID"].is_unique
    assert [apn.strip() for apn in apns] == parcels["PARCELAPN"].tolist()
    assert [[index, 0, index + 1, 1] for index in range(len(apns))] == parcels.geometry.bounds.values.tolist()
    assert [expected[0], *expected[3:]] == points["PRCLDMPID"].tolist()
    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert expected == joined["PRCLDMPID"].tolist()
    assert joined["OWN1"].iloc[1:3].isna().all()
    payload = json.loads(prep_logger.settings.json_path.read_text(encoding="utf-8"))
    warnings = [
        event for events in payload["events"].values() for event in events
        if event["details"].get("reason") == "placeholder_apn"
    ]
    expected_warnings = [
        {
            "reason": "placeholder_apn", "source_name": f"{prefix}_04003.shp", "layer_name": layer,
            "county_fips": "04003", "affected_row_count": 2,
            "placeholder_apn_counts": {marker.strip().upper(): 2},
        }
        for prefix, layer in (("ParcelPoints", "Propertypoints"), ("Parcels", "parcels"))
    ]
    assert expected_warnings == [event["details"] for event in warnings]
    assert all(event["level"] == "WARN" for event in warnings)
    assert "EXCLUDED OWNER" not in json.dumps(payload)
    assert "IDENTIFIED OWNER" not in json.dumps(payload)
    assert original == {path.name: path.read_bytes() for path in source.iterdir()}


def test_prepare_state_gdb_preserves_overlapping_nonidentical_missing_id_parcels(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    _write_county(
        source, "04003", apns=[None, None], geometries=[box(0, 0, 2, 2), box(0.5, 0, 2.5, 2)],
    )

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    assert 2 == pyogrio.read_info(actual, layer="parcels")["features"]
    assert 0 == pyogrio.read_info(actual, layer="Propertypoints")["features"]
    limitation = next(
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "missing_parcel_id"
    )
    assert 0 == limitation["collapsed_row_count"]


@pytest.mark.parametrize("apn", [None, "UNK", "WATER", "ROW"])
def test_prepare_state_gdb_never_collapses_identified_polygons_or_reassigns_identified_points(
    tmp_path: Path, prep_logger, apn: str | None,
) -> None:
    source = tmp_path / "AZ"
    geometry = box(0, 0, 1, 1)
    _write_county(
        source, "04003", apns=[apn] * 4,
        ids=["EXISTING-A", "EXISTING-B", "", None], geometries=[geometry] * 4,
    )
    _write_county(
        source, "04003", point=True, apns=[apn] * 2, ids=["EXISTING-A", "EXISTING-B"],
        geometries=[Point(0.5, 0.5)] * 2, owners=["FIRST OWNER", "SECOND OWNER"],
    )

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    assert ["EXISTING-A", "EXISTING-B", "SYNTHETIC:04003:3"] == pyogrio.read_dataframe(
        actual, layer="parcels",
    )["PRCLDMPID"].tolist()
    assert ["EXISTING-A", "EXISTING-B"] == pyogrio.read_dataframe(
        actual, layer="Propertypoints",
    )["PRCLDMPID"].tolist()
    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert ["FIRST OWNER", "SECOND OWNER"] == joined["OWN1"].iloc[:2].tolist()
    assert bool(joined["OWN1"].isna().iloc[2])


def test_prepare_state_gdb_assigns_repeatable_disjoint_synthetic_ids_per_county(
    tmp_path: Path, prep_logger,
) -> None:
    source = tmp_path / "AZ"
    for fips in ("04003", "04005"):
        _write_county(source, fips, apns=[None, "REPEATED", "REPEATED"])
        _write_county(source, fips, point=True, apns=[None, "REPEATED"], owners=[f"OWNER {fips}"] * 2)
    expected = [f"SYNTHETIC:{fips}:{index}" for fips in ("04003", "04005") for index in (1, 2, 3)]
    for name in ("first", "second"):
        actual = prepare_state_gdb(source, tmp_path / name / "AZ.gdb", logger=prep_logger)

        parcels = read_parcels(actual)
        points = clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS))
        assert expected == parcels["PRCLDMPID"].tolist()
        assert ["04003:REPEATED", "04005:REPEATED"] == points["PRCLDMPID"].tolist()
        joined = apply_points_to_parcels(parcels, points)
        assert joined["OWN1"].isna().all()


def test_prepare_state_gdb_builds_normal_keys_before_assigning_synthetic_ids(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    for point in (False, True):
        _write_county(
            source, "04003", point=point, apns=["0007", "0008", None],
            ids=["PRESERVED", "   ", None],
        )

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    expected = ["PRESERVED", "04003:0008", "SYNTHETIC:04003:3"]
    assert expected == pyogrio.read_dataframe(actual, layer="parcels")["PRCLDMPID"].tolist()
    assert expected[:2] == pyogrio.read_dataframe(actual, layer="Propertypoints")["PRCLDMPID"].tolist()
    limitation = next(
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "missing_parcel_id"
    )
    assert 1 == limitation["missing_parcel_id_count"]


@pytest.mark.parametrize("collision_layer", ["parcels", "Propertypoints", "later_county"])
@pytest.mark.parametrize("apn", [None, "UNK", "WATER", "ROW", "REPEATED"])
def test_prepare_state_gdb_rejects_synthetic_id_collisions(
    tmp_path: Path, prep_logger, collision_layer: str, apn: str | None,
) -> None:
    source = tmp_path / "AZ"
    _write_county(
        source, "04003", apns=["0007", apn, apn],
        ids=["SYNTHETIC:04003:2" if collision_layer == "parcels" else "EXISTING", None, None],
    )
    if collision_layer == "Propertypoints":
        _write_county(source, "04003", point=True, ids=["SYNTHETIC:04003:2"])
    elif collision_layer == "later_county":
        _write_county(source, "04005", ids=["SYNTHETIC:04003:2"])
    output = tmp_path / "prepared" / "AZ.gdb"

    with pytest.raises(ValueError, match="colliding"):
        prepare_state_gdb(source, output, logger=prep_logger)

    assert not output.exists()
    assert "STATE_INPUT_FAILED" == prep_logger.events[-1]["issue_code"]
    assert not list(output.parent.glob(".AZ_prepare_*"))


@pytest.mark.parametrize("apn", ["0007", "WT", "common area", "UNK-12", "WATER-1", "ROW-1", "ARROW"])
@pytest.mark.parametrize(
    "point_owners", [[], ["SHARED OWNER", "SHARED OWNER"], ["FIRST OWNER", "SECOND OWNER"]],
    ids=["no_matching_points", "consistent_matching_owner", "conflicting_matching_owners"],
)
def test_prepare_state_gdb_replaces_conflicting_derived_keys_and_preserves_joinable_ids(
    tmp_path: Path, prep_logger, apn: str, point_owners: list[str],
) -> None:
    source = tmp_path / "AZ"
    _write_county(
        source, "04003", apns=["UNIQUE", apn, f" {apn} ", None],
        ids=["PRESERVED", None, None, None],
    )
    _write_county(
        source, "04003", point=True, apns=["UNIQUE", *([apn] * len(point_owners))],
        ids=["PRESERVED", *([None] * len(point_owners))], owners=["JOINABLE OWNER", *point_owners],
    )
    original = {path.name: path.read_bytes() for path in source.iterdir()}

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    expected = ["PRESERVED", "SYNTHETIC:04003:2", "SYNTHETIC:04003:3", "SYNTHETIC:04003:4"]
    parcels = pyogrio.read_dataframe(actual, layer="parcels")
    points = pyogrio.read_dataframe(actual, layer="Propertypoints")
    assert expected == parcels["PRCLDMPID"].tolist()
    assert parcels["PRCLDMPID"].is_unique
    assert ["UNIQUE", apn, apn, ""] == parcels["PARCELAPN"].fillna("").tolist()
    assert [[index, 0, index + 1, 1] for index in range(4)] == parcels.geometry.bounds.values.tolist()
    assert ["PRESERVED", *([f"04003:{apn}"] * len(point_owners))] == points["PRCLDMPID"].tolist()
    assert ["JOINABLE OWNER", *point_owners] == points["OWN1"].tolist()
    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert expected == joined["PRCLDMPID"].tolist()
    assert "JOINABLE OWNER" == joined["OWN1"].iloc[0]
    assert joined["OWN1"].iloc[1:].isna().all()
    payload = json.loads(prep_logger.settings.json_path.read_text(encoding="utf-8"))
    warnings = [
        event for events in payload["events"].values() for event in events
        if event["details"].get("reason") == "non_unique_parcel_apn"
    ]
    expected_warning = {
        "reason": "non_unique_parcel_apn", "source_name": "Parcels_04003.shp",
        "layer_name": "parcels", "county_fips": "04003",
        "conflicting_key_count": 1, "affected_row_count": 2,
        "synthetic_parcel_count": 2, "retained_row_count": 4,
        "ownership_policy": "unknown_without_point_attributes",
    }
    assert [expected_warning] == [event["details"] for event in warnings]
    assert ["WARN"] == [event["level"] for event in warnings]
    assert "OWNER" not in json.dumps(payload)
    assert original == {path.name: path.read_bytes() for path in source.iterdir()}


@pytest.mark.parametrize(
    "ids", [
        ["SUPPLIED", "SUPPLIED"], ["04003:0007", "04003:0007"],
        ["04003:0007", None], [None, "04003:0007"],
    ],
)
def test_prepare_state_gdb_rejects_conflicts_involving_supplied_ids_before_publishing(
    tmp_path: Path, prep_logger, ids: list[str | None],
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003", apns=["0007", " 0007 "], ids=ids)
    output = tmp_path / "prepared" / "AZ.gdb"

    with pytest.raises(ValueError, match="conflicting"):
        prepare_state_gdb(source, output, logger=prep_logger)

    assert not output.exists()
    assert not list(output.parent.glob(".AZ_prepare_*"))
    assert "STATE_INPUT_FAILED" == prep_logger.events[-1]["issue_code"]
    assert prep_logger.events[-1]["details"]["elapsed_seconds"] >= 0
    assert "FIRST OWNER" not in prep_logger.settings.json_path.read_text(encoding="utf-8")


def test_prepare_state_gdb_preserves_distinct_supplied_ids_with_the_same_ambiguous_apn(
    tmp_path: Path, prep_logger,
) -> None:
    source = tmp_path / "AZ"
    _write_county(
        source, "04003", apns=["REPEATED"] * 4, ids=["SUPPLIED-A", "SUPPLIED-B", None, None],
    )
    _write_county(
        source, "04003", point=True, apns=["REPEATED"] * 3,
        ids=["SUPPLIED-A", "SUPPLIED-B", None], owners=["FIRST OWNER", "SECOND OWNER", "AMBIGUOUS OWNER"],
    )

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    expected = ["SUPPLIED-A", "SUPPLIED-B", "SYNTHETIC:04003:3", "SYNTHETIC:04003:4"]
    assert expected == joined["PRCLDMPID"].tolist()
    assert ["FIRST OWNER", "SECOND OWNER"] == joined["OWN1"].iloc[:2].tolist()
    assert joined["OWN1"].iloc[2:].isna().all()


@pytest.mark.parametrize("geometry_case", ["overlap", "different_wkb_stack", "duplicate_with_distinct_geometry", "invalid"])
def test_prepare_state_gdb_preserves_geometry_when_replacing_ambiguous_keys(
    tmp_path: Path, prep_logger, geometry_case: str,
) -> None:
    source = tmp_path / "AZ"
    first = box(0, 0, 1, 1)
    geometries = {
        "overlap": [first, box(0.5, 0, 1.5, 1)],
        "different_wkb_stack": [first, Polygon([(0, 0), (0.5, 0), (1, 0), (1, 1), (0, 1)])],
        "duplicate_with_distinct_geometry": [first, first, box(2, 0, 3, 1)],
        "invalid": [first, Polygon([(2, 0), (3, 1), (3, 0), (2, 1), (2, 0)])],
    }[geometry_case]
    path = _write_county(source, "04003", apns=["REPEATED"] * len(geometries), geometries=geometries)
    original = pyogrio.read_dataframe(path)

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    parcels = pyogrio.read_dataframe(actual, layer="parcels")
    expected = [f"SYNTHETIC:04003:{index + 1}" for index in range(len(geometries))]
    assert expected == parcels["PRCLDMPID"].tolist()
    assert original.geometry.is_valid.tolist() == parcels.geometry.is_valid.tolist()
    assert np.allclose(original.geometry.bounds, parcels.geometry.bounds, rtol=0, atol=1e-9)
    for before, after in zip(original.geometry, parcels.geometry):
        assert before.boundary.hausdorff_distance(after.boundary) <= 1e-9
    assert not any(
        event["details"].get("reason") in ("missing_id_geometry_repaired", "missing_parcel_id")
        for event in prep_logger.events
    )
    warning = next(
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "non_unique_parcel_apn"
    )
    assert len(geometries) == warning["affected_row_count"] == warning["synthetic_parcel_count"]


def test_prepare_state_gdb_keeps_automated_ambiguous_parcels_unknown_through_ownership_stages(
    tmp_path: Path, prep_logger,
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003", apns=["REPEATED"] * 5)
    _write_county(source, "04003", point=True, apns=["REPEATED"], owners=["JOIN MUST NOT USE THIS OWNER"])

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    joined = apply_points_to_parcels(
        read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)),
    )
    assert joined["OWN1"].isna().all()
    orchestrator = replace(default_ownership_pipeline_orchestrator(), logger=prep_logger)
    classified = orchestrator.classify_dataset(
        OwnershipDataset.from_parcel_table(joined), owner1_col="OWN1", owner2_col="OWN2", max_workers=1,
    )
    assert [-99] * 5 == classified.table["owncd"].tolist()
    matched = orchestrator.match_dataset(classified, owner1_col="OWN1", owner2_col="OWN2", max_workers=1)
    resolved = orchestrator.resolve_ownership_overrides(matched.assign(OWNERSHIP_OVERRIDE_FLAG=[0] * 5))
    expected = [f"SYNTHETIC:04003:{index}" for index in range(1, 6)]
    assert expected == resolved.table["PRCLDMPID"].tolist()
    assert [-99] * 5 == resolved.table["owncd"].tolist()
    overlaid = orchestrator.resolve_ownership_overrides(matched.assign(OWNERSHIP_OVERRIDE_FLAG=[0, 1, 2, 3, 4]))
    assert [-99, 44, 26, 13, 23] == overlaid.table["owncd"].tolist()


@pytest.mark.parametrize("source_row", [1, 2, 3])
def test_prepare_state_gdb_checks_all_generated_ids_against_later_county_supplied_ids(
    tmp_path: Path, prep_logger, source_row: int,
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003", apns=[None, "REPEATED", "REPEATED"])
    _write_county(source, "04005", ids=[f"SYNTHETIC:04003:{source_row}"])
    output = tmp_path / "prepared" / "AZ.gdb"

    with pytest.raises(ValueError, match="colliding"):
        prepare_state_gdb(source, output, logger=prep_logger)

    assert not output.exists()
    assert not list(output.parent.glob(".AZ_prepare_*"))
    assert "synthetic_id_collision" == prep_logger.events[-1]["details"]["reason"]


@pytest.mark.parametrize("field", ["OWN1", "MSTNAME"])
def test_prepare_state_gdb_retains_conflicting_points_for_existing_first_record_selection(
    tmp_path: Path, prep_logger, field: str,
) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003", apns=["0007", "0008"])
    point_path = _write_county(source, "04003", point=True, apns=["0007", "0007", None, "0007", "0008"])
    table = pyogrio.read_dataframe(point_path)
    table[field] = ["FIRST VALUE", "SECOND VALUE", "EXCLUDED VALUE", "SECOND VALUE", "UNRELATED VALUE"]
    pyogrio.write_dataframe(table, point_path, driver="ESRI Shapefile")
    original_files = {path.name: path.read_bytes() for path in source.iterdir()}

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    points = read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)
    assert ["04003:0007", "04003:0007", "04003:0007", "04003:0008"] == points["PRCLDMPID"].tolist()
    assert ["FIRST VALUE", "SECOND VALUE", "SECOND VALUE", "UNRELATED VALUE"] == points[field].tolist()
    joined = apply_points_to_parcels(read_parcels(actual), clean_points(points, logger=prep_logger))
    assert ["04003:0007", "04003:0008"] == joined["PRCLDMPID"].tolist()
    assert ["FIRST VALUE", "UNRELATED VALUE"] == joined[field].tolist()
    warnings = [
        event for event in prep_logger.events
        if event["details"].get("reason") == "conflicting_point_attributes"
    ]
    assert 1 == len(warnings)
    assert "WARN" == warnings[0]["level"]
    expected = {
        "reason": "conflicting_point_attributes", "source_name": "ParcelPoints_04003.shp",
        "layer_name": "Propertypoints", "county_fips": "04003",
        "conflicting_key_count": 1, "conflicting_row_count": 3, "retained_row_count": 4,
        "selection_policy": "first_point_per_parcel_key",
    }
    assert expected == warnings[0]["details"]
    completed = next(event for event in prep_logger.events if event["issue_code"] == "STATE_INPUT_COMPLETED")
    assert {"parcels": 2, "Propertypoints": 4} == completed["details"]["feature_counts"]
    assert original_files == {path.name: path.read_bytes() for path in source.iterdir()}
    prep_logger.flush()
    payload = prep_logger.settings.json_path.read_text(encoding="utf-8")
    assert "SECOND VALUE" not in payload
    assert "EXCLUDED VALUE" not in payload


def test_prepare_state_gdb_keeps_identical_duplicate_geometry_and_attribute_rows(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    geometry = box(0, 0, 1, 1)
    _write_county(source, "04003", apns=["0007", "0007"], geometries=[geometry, geometry])
    _write_county(source, "04003", point=True, apns=["0007", "0007"])

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    assert 2 == pyogrio.read_info(actual, layer="parcels")["features"]
    assert 2 == pyogrio.read_info(actual, layer="Propertypoints")["features"]
    assert ["04003:0007"] * 2 == pyogrio.read_dataframe(actual, layer="parcels")["PRCLDMPID"].tolist()
    assert not any(
        event["details"].get("reason") in ("conflicting_point_attributes", "non_unique_parcel_apn")
        for event in prep_logger.events
    )


def test_prepare_state_gdb_reports_missing_county_counterparts_and_creates_empty_point_layer(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    assert 1 == pyogrio.read_info(actual, layer="parcels")["features"]
    assert 0 == pyogrio.read_info(actual, layer="Propertypoints")["features"]
    warnings = [event["details"] for event in prep_logger.events if event["issue_code"] == "STATE_INPUT_WARNING"]
    assert ["04003"] == warnings[0]["polygon_only_counties"]


def test_prepare_state_gdb_repairs_only_unidentified_polygons_and_preserves_unknown_ownership(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    pinched = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (-1, 0), (-1, -1), (0, -1), (0, 0)])
    identified_invalid = Polygon([(2, 0), (3, 1), (3, 0), (2, 1), (2, 0)])
    _write_county(
        source, "04003", apns=[None, "UNK", "0007"],
        geometries=[pinched, pinched, identified_invalid],
    )
    _write_county(source, "04003", point=True)
    before = {path.name: path.read_bytes() for path in source.iterdir()}

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    parcels = pyogrio.read_dataframe(actual, layer="parcels")
    assert ["SYNTHETIC:04003:1", "04003:0007"] == parcels["PRCLDMPID"].tolist()
    assert parcels.geometry.iloc[0].is_valid
    assert not parcels.geometry.iloc[1].is_valid
    assert before == {path.name: path.read_bytes() for path in source.iterdir()}
    joined = apply_points_to_parcels(read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)))
    assert joined.loc[joined["PRCLDMPID"].eq("SYNTHETIC:04003:1"), "OWN1"].isna().all()
    repaired = [
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "missing_id_geometry_repaired"
    ]
    assert 1 == len(repaired)
    assert 2 == repaired[0]["affected_row_count"]
    assert {"Ring Self-intersection": 2} == repaired[0]["invalid_geometry_reasons"]
    assert 0 == repaired[0]["maximum_boundary_distance_degrees"]
    assert repaired[0]["elapsed_seconds"] >= 0


@pytest.mark.parametrize("repair_output", [
    "missing", "empty", "point", "collection", "line_collection", "invalid", "displaced", "geos_error", "union_error",
])
def test_prepare_state_gdb_excludes_unsafe_repairs_but_keeps_library_errors_fatal(
    tmp_path: Path, prep_logger, monkeypatch, repair_output: str,
) -> None:
    from shapely.errors import GEOSException
    from shapely.geometry import GeometryCollection, LineString

    source = tmp_path / "AZ"
    pinched = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (-1, 0), (-1, -1), (0, -1), (0, 0)])
    _write_county(source, "04003", apns=[None, "0007"], geometries=[pinched, box(3, 0, 4, 1)])
    output = tmp_path / "prepared" / "AZ.gdb"
    before = {path.name: path.read_bytes() for path in source.iterdir()}

    def unsafe_repair(geometries):
        if repair_output == "geos_error":
            raise GEOSException("PRIVATE GEOMETRY DETAILS")
        return [{
            "missing": None, "empty": Polygon(), "point": Point(0, 0),
            "collection": GeometryCollection([box(0, 0, 1, 1), Point(2, 0)]),
            "line_collection": GeometryCollection([LineString([(0, 0), (1, 0)])]),
            "invalid": pinched,
            "displaced": box(10, 10, 11, 12),
            "union_error": GeometryCollection([box(0, 0, 1, 1), Point(2, 0)]),
        }[repair_output]]

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep.make_valid", unsafe_repair)
    if repair_output == "union_error":
        def failed_union(*args):
            raise GEOSException("PRIVATE GEOMETRY DETAILS")

        monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep.union_all", failed_union)
    if repair_output in ("geos_error", "union_error"):
        with pytest.raises(ValueError):
            prepare_state_gdb(source, output, logger=prep_logger)
        assert not output.exists()
        failures = [event for event in prep_logger.events if event["issue_code"] == "STATE_INPUT_FAILED"]
        assert 1 == len(failures)
        details = failures[0]["details"]
        assert "Parcels_04003.shp" == details["source_name"]
        assert 1 == details["affected_row_count"]
        assert "geometry_repair_failed" == details["reason"]
        assert details["error_message"]
    else:
        assert output == prepare_state_gdb(source, output, logger=prep_logger)
        assert ["04003:0007"] == pyogrio.read_dataframe(output, layer="parcels")["PRCLDMPID"].tolist()
        exclusions = [
            event for event in prep_logger.events
            if event["details"].get("reason") == "missing_id_geometry_excluded_record"
        ]
        assert 1 == len(exclusions)
        assert "WARN" == exclusions[0]["level"]
        details = exclusions[0]["details"]
        assert "Parcels_04003.shp" == details["source_name"]
        assert 1 == details["source_row_number"]
        expected = "geometry_repair_changes_footprint" if repair_output in ("collection", "displaced") else "geometry_repair_not_polygonal"
        assert expected == details["repair_rejection_reason"]
        assert not any(event["issue_code"] == "STATE_INPUT_FAILED" for event in prep_logger.events)
    assert before == {path.name: path.read_bytes() for path in source.iterdir()}
    assert "PRIVATE GEOMETRY" not in json.dumps(prep_logger.events)


def test_prepare_state_gdb_excludes_repair_that_changes_area_without_moving_boundary(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    double_wound = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    _write_county(source, "04003", apns=[None, "0007"], geometries=[double_wound, box(3, 0, 4, 1)])
    output = tmp_path / "prepared" / "AZ.gdb"

    assert output == prepare_state_gdb(source, output, logger=prep_logger)

    assert ["04003:0007"] == pyogrio.read_dataframe(output, layer="parcels")["PRCLDMPID"].tolist()
    exclusion = next(
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "missing_id_geometry_excluded_record"
    )
    assert "geometry_repair_changes_footprint" == exclusion["repair_rejection_reason"]
    assert 0 == exclusion["boundary_distance_degrees"]
    assert exclusion["area_change_square_metres"] > 1e-6


@pytest.mark.parametrize("distance,accepted", [(1e-9, True), (1.01e-9, False), (float("inf"), False), (float("nan"), False)])
def test_prepare_state_gdb_enforces_repair_boundary_tolerance(
    tmp_path: Path, prep_logger, monkeypatch, distance: float, accepted: bool,
) -> None:
    source = tmp_path / "AZ"
    pinched = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (-1, 0), (-1, -1), (0, -1), (0, 0)])
    _write_county(source, "04003", apns=[None, "0007"], geometries=[pinched, box(3, 0, 4, 1)])
    monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep.hausdorff_distance", lambda *args: [distance])
    output = tmp_path / "prepared" / "AZ.gdb"
    assert output == prepare_state_gdb(source, output, logger=prep_logger)
    expected = ["SYNTHETIC:04003:1", "04003:0007"] if accepted else ["04003:0007"]
    assert expected == pyogrio.read_dataframe(output, layer="parcels")["PRCLDMPID"].tolist()
    exclusions = [
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "missing_id_geometry_excluded_record"
    ]
    assert int(not accepted) == len(exclusions)
    if not accepted:
        assert "geometry_repair_changes_footprint" == exclusions[0]["repair_rejection_reason"]
        assert (distance if np.isfinite(distance) else None) == exclusions[0]["boundary_distance_degrees"]
    json.dumps(prep_logger.events, allow_nan=False)


@pytest.mark.parametrize("outcome", [
    "recovered", "guard_failure", "unstable", "non_polygonal_retry", "empty_retry", "io_error", "coverage_mismatch",
])
def test_prepare_state_gdb_checks_written_repairs_and_bounds_retries(
    tmp_path: Path, prep_logger, monkeypatch, outcome: str,
) -> None:
    from shapely import make_valid
    from shapely.affinity import translate

    source = tmp_path / "AZ"
    pinched = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (-1, 0), (-1, -1), (0, -1), (0, 0)])
    _write_county(source, "04003", apns=["0007", None], geometries=[box(3, 0, 4, 1), pinched])
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    read_dataframe = pyogrio.read_dataframe
    roundtrip_paths = []
    repair_calls = []

    def repair(geometries):
        repair_calls.append(len(geometries))
        if len(repair_calls) == 2:
            if outcome == "non_polygonal_retry":
                return [Point(0, 0)]
            if outcome == "empty_retry":
                return [Polygon()]
        return make_valid(geometries)

    def written_repairs(path, *args, **kwargs):
        table = read_dataframe(path, *args, **kwargs)
        if Path(path).name == "repairs.gdb":
            roundtrip_paths.append(Path(path))
            if outcome == "io_error":
                raise OSError("PRIVATE STORAGE DETAILS")
            if outcome == "coverage_mismatch":
                table.loc[0, "source_row_number"] = "999"
            elif len(roundtrip_paths) == 1 or outcome == "unstable":
                table.loc[0, "geometry"] = translate(pinched, xoff=10) if outcome == "guard_failure" else pinched
        return table

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep.make_valid", repair)
    monkeypatch.setattr(pyogrio, "read_dataframe", written_repairs)
    output = tmp_path / "prepared" / "AZ.gdb"

    if outcome in ("io_error", "coverage_mismatch"):
        with pytest.raises((OSError, ValueError)):
            prepare_state_gdb(source, output, logger=prep_logger)
        assert not output.exists()
        expected = "input_io_failed" if outcome == "io_error" else "geometry_repair_roundtrip_mismatch"
        assert expected == prep_logger.events[-1]["details"]["reason"]
        assert [1] == repair_calls
    else:
        assert output == prepare_state_gdb(source, output, logger=prep_logger)
        expected = ["04003:0007", "SYNTHETIC:04003:2"] if outcome == "recovered" else ["04003:0007"]
        assert expected == pyogrio.read_dataframe(output, layer="parcels")["PRCLDMPID"].tolist()
        assert [1, 1] == repair_calls
        expected_roundtrips = 2 if outcome in ("recovered", "unstable") else 1
        assert expected_roundtrips == len(roundtrip_paths)
        warnings = [event["details"] for event in prep_logger.events if event["issue_code"] == "STATE_INPUT_WARNING"]
        if outcome == "recovered":
            record = next(details for details in warnings if details["reason"] == "missing_id_geometry_write_repaired_record")
            summary = next(details for details in warnings if details["reason"] == "missing_id_geometry_repaired")
            assert 1 == summary["write_repaired_count"]
        else:
            record = next(details for details in warnings if details["reason"] == "missing_id_geometry_excluded_record")
            assert "geometry_repair_not_write_stable" == record["repair_rejection_reason"]
            summary = next(details for details in warnings if details["reason"] == "missing_id_geometry_excluded")
            assert 1 == summary["write_rejected_count"]
        assert 2 == record["source_row_number"]
        assert 1 == record["write_retry_count"]
        assert "Ring Self-intersection" == record["initial_written_validity_reason"]
        assert not any(event["issue_code"] == "STATE_INPUT_FAILED" for event in prep_logger.events)
    assert all(not path.parent.exists() for path in roundtrip_paths)
    assert before == {path.name: path.read_bytes() for path in source.iterdir()}
    assert "PRIVATE STORAGE" not in json.dumps(prep_logger.events, allow_nan=False)


@pytest.mark.parametrize("area", [0.0, -1.0, float("inf"), float("nan")])
def test_prepare_state_gdb_excludes_unusable_areas_without_nonfinite_log_values(
    tmp_path: Path, prep_logger, monkeypatch, area: float,
) -> None:
    source = tmp_path / "AZ"
    pinched = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (-1, 0), (-1, -1), (0, -1), (0, 0)])
    _write_county(source, "04003", apns=[None, "0007"], geometries=[pinched, box(3, 0, 4, 1)])
    area_property = gpd.GeoSeries.area

    def unusable_area(geometries):
        actual = area_property.__get__(geometries)
        if geometries.crs.to_epsg() == 5070:
            actual[:] = area
        return actual

    monkeypatch.setattr(gpd.GeoSeries, "area", property(unusable_area))

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    assert ["04003:0007"] == pyogrio.read_dataframe(actual, layer="parcels")["PRCLDMPID"].tolist()
    summary = next(
        event["details"] for event in prep_logger.events
        if event["details"].get("reason") == "missing_id_geometry_excluded"
    )
    assert 0 == summary["excluded_area_square_metres_estimate"]
    assert int(not np.isfinite(area) or area < 0) == summary["unavailable_area_estimate_count"]
    json.dumps(prep_logger.events, allow_nan=False)
    persisted = json.loads(prep_logger.settings.json_path.read_text(encoding="utf-8"))
    json.dumps(persisted, allow_nan=False)


def test_prepare_state_gdb_salvages_nested_polygon_parts_and_audits_partial_exclusions(
    tmp_path: Path, prep_logger, monkeypatch,
) -> None:
    from shapely import make_valid
    from shapely.affinity import translate
    from shapely.geometry import GeometryCollection, LineString

    source = tmp_path / "AZ"
    pinched = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (-1, 0), (-1, -1), (0, -1), (0, 0)])
    double_wound = Polygon([(0, 0), (1, 0), (1, 1), (0, 1), (0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])
    source_path = _write_county(
        source, "04003", apns=[None, None, None, "0007"],
        geometries=[double_wound, pinched, translate(pinched, xoff=5), box(8, 0, 9, 1)],
    )
    _write_county(source, "04003", point=True, owners=["PRIVATE SYNTHETIC OWNER"])
    original = pyogrio.read_dataframe(source_path)
    before = {path.name: path.read_bytes() for path in source.iterdir()}
    monkeypatch.setattr(
        "ownership_pipeline.helpers.spatial.gdb_prep.make_valid",
        lambda geometries: [
            make_valid(geometries[0]),
            GeometryCollection([
                LineString([(0, 0), (1, 0)]),
                GeometryCollection([make_valid(geometries[1]), Point(0, 0)]),
            ]),
            Point(5, 0),
        ],
    )

    actual = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    parcels = pyogrio.read_dataframe(actual, layer="parcels")
    assert ["SYNTHETIC:04003:2", "04003:0007"] == parcels["PRCLDMPID"].tolist()
    assert parcels.geometry.is_valid.all()
    assert parcels.geometry.iloc[0].equals(make_valid(original.geometry.iloc[1]))
    joined = apply_points_to_parcels(read_parcels(actual), clean_points(read_points(actual, keep_columns=DEFAULT_POINT_COLUMNS)))
    assert joined.loc[joined["PRCLDMPID"].eq("SYNTHETIC:04003:2"), "OWN1"].isna().all()
    assert ["PRIVATE SYNTHETIC OWNER"] == joined.loc[joined["PRCLDMPID"].eq("04003:0007"), "OWN1"].tolist()
    warnings = [event["details"] for event in prep_logger.events if event["issue_code"] == "STATE_INPUT_WARNING"]
    records = [details for details in warnings if details["reason"] == "missing_id_geometry_excluded_record"]
    assert [1, 3] == [details["source_row_number"] for details in records]
    summary = next(details for details in warnings if details["reason"] == "missing_id_geometry_excluded")
    assert 2 == summary["excluded_row_count"]
    assert 2 == summary["retained_row_count"]
    assert {"geometry_repair_changes_footprint": 1, "geometry_repair_not_polygonal": 1} == summary["exclusion_reason_counts"]
    expected = original.to_crs("EPSG:5070").area.iloc[[0, 2]].sum()
    assert expected == pytest.approx(summary["excluded_area_square_metres_estimate"])
    assert 0 == summary["unavailable_area_estimate_count"]
    assert "invalid_source_geometry_epsg_5070" == summary["area_estimate_basis"]
    salvaged = next(details for details in warnings if details["reason"] == "missing_id_geometry_salvaged_record")
    assert 2 == salvaged["source_row_number"]
    assert salvaged["polygon_parts_extracted"]
    repaired = next(details for details in warnings if details["reason"] == "missing_id_geometry_repaired")
    assert 1 == repaired["affected_row_count"]
    assert 1 == repaired["salvaged_collection_count"]
    assert repaired["elapsed_seconds"] >= 0
    assert summary["elapsed_seconds"] >= 0
    assert before == {path.name: path.read_bytes() for path in source.iterdir()}
    json.dumps(prep_logger.events, allow_nan=False)
    prep_logger.flush()
    assert "PRIVATE SYNTHETIC OWNER" not in prep_logger.settings.json_path.read_text(encoding="utf-8")


def test_prepare_state_gdb_does_not_log_untrusted_exception_payload(tmp_path: Path, prep_logger, monkeypatch) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")

    def unreadable_source(*args, **kwargs):
        raise ValueError("PRIVATE OWNER AND CREDENTIAL CONTENT")

    monkeypatch.setattr(gpd, "read_file", unreadable_source)
    with pytest.raises(ValueError):
        prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    failure = prep_logger.events[-1]["details"]
    assert "source_operation_failed" == failure["reason"]
    assert failure["error_message"]
    assert "PRIVATE OWNER" not in json.dumps(prep_logger.events)


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("mixed", "explicit source selection"),
        ("missing_field", "missing required columns"),
        ("invalid_missing_geometry", "no parcel features"),
        ("wrong_fips", "FIPS inconsistent"),
        ("existing_output", "already exists"),
        ("bad_name", "Unrecognized county shapefile"),
        ("count_mismatch", "Compiled feature counts differ"),
        ("missing_source", "does not exist"),
        ("short_read", "Read feature count differs"),
        ("missing_point_field", "missing required columns"),
        ("no_crs", "must declare a CRS"),
        ("wrong_geometry", "incompatible geometry"),
        ("state_mix", "more than one state FIPS"),
    ],
)
def test_prepare_state_gdb_rejects_invalid_inputs(tmp_path: Path, prep_logger, monkeypatch, problem: str, message: str) -> None:
    source = tmp_path / "AZ"
    path = _write_county(
        source, "04003", apns=[None] if problem == "invalid_missing_geometry" else ["0007"],
        geometries=[Polygon([(0, 0), (1, 1), (1, 0), (0, 1), (0, 0)])]
        if problem == "invalid_missing_geometry" else None,
    )
    output = tmp_path / "prepared" / "AZ.gdb"
    if problem == "mixed":
        (source / "extra.gdb").mkdir()
    elif problem in ("missing_field", "wrong_fips"):
        table = pyogrio.read_dataframe(path)
        table = table.drop(columns="PARCELAPN") if problem == "missing_field" else table.assign(FIPS="04005")
        pyogrio.write_dataframe(table, path, driver="ESRI Shapefile")
    elif problem == "existing_output":
        output.mkdir(parents=True)
        (output / "keep.txt").write_text("preserve", encoding="utf-8")
    elif problem == "bad_name":
        path.rename(source / "unexpected.shp")
    elif problem == "count_mismatch":
        monkeypatch.setattr(
            "ownership_pipeline.helpers.spatial.gdb_prep._validate_state_gdb",
            lambda path: {"parcels": 999, "Propertypoints": 0},
        )
    elif problem == "missing_source":
        source = tmp_path / "absent"
    elif problem == "short_read":
        read_file = gpd.read_file
        monkeypatch.setattr(gpd, "read_file", lambda *args, **kwargs: read_file(*args, **kwargs).iloc[:0])
    elif problem == "missing_point_field":
        point_path = _write_county(source, "04003", point=True)
        table = pyogrio.read_dataframe(point_path).drop(columns="OWN2")
        pyogrio.write_dataframe(table, point_path, driver="ESRI Shapefile")
    elif problem == "no_crs":
        read_file = gpd.read_file
        monkeypatch.setattr(
            gpd, "read_file",
            lambda *args, **kwargs: read_file(*args, **kwargs).set_crs(None, allow_override=True),
        )
    elif problem == "wrong_geometry":
        _write_county(source, "04003", geometries=[Point(0, 0)])
    elif problem == "state_mix":
        _write_county(source, "10001")

    with pytest.raises((ValueError, OSError), match=message):
        prepare_state_gdb(source, output, logger=prep_logger)

    if problem == "existing_output":
        assert "preserve" == (output / "keep.txt").read_text(encoding="utf-8")
    else:
        assert not output.exists()
    assert not list(output.parent.glob(".AZ_prepare_*"))
    assert "STATE_INPUT_FAILED" == prep_logger.events[-1]["issue_code"]
    if problem == "invalid_missing_geometry":
        assert "empty_parcels" == prep_logger.events[-1]["details"]["reason"]
        summary = next(
            event["details"] for event in prep_logger.events
            if event["details"].get("reason") == "missing_id_geometry_excluded"
        )
        assert 1 == summary["excluded_row_count"]
        assert 0 == summary["retained_row_count"]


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
        "ownership_pipeline.helpers.spatial.gdb_prep.pyogrio.list_layers",
        lambda path: np.array([["Parcels", "MultiPolygon"]], dtype=object),
    )
    monkeypatch.setattr(
        "ownership_pipeline.helpers.spatial.gdb_prep.pyogrio.read_info",
        lambda path, *, layer: {"features": 2, "fields": np.array(["PRCLDMPID"], dtype=object)},
    )
    monkeypatch.setattr(
        "ownership_pipeline.helpers.spatial.gdb_prep.gpd.read_file",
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
        "ownership_pipeline.helpers.spatial.gdb_prep.pyogrio.list_layers",
        lambda path: np.array([["Parcels", "MultiPolygon"], ["Propertypoints", "Point"]], dtype=object),
    )

    def fake_read_info(path, *, layer):
        return {
            "features": 4 if layer == "Propertypoints" else 2,
            "fields": np.array(["PRCLDMPID"], dtype=object),
        }

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep.pyogrio.read_info", fake_read_info)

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

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep.gpd.read_file", fake_read_file)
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

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep.gpd.read_file", fake_read_file)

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

    monkeypatch.setattr("ownership_pipeline.helpers.spatial.gdb_prep._run_probe", fake_run_probe)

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


@pytest.mark.parametrize("field", ["MUNITPRFX", "MUNITNUM", "MCITY", "MSTATE", "MZIP", "MZIP4"])
def test_prepare_state_gdb_requires_mailing_address_block_fields(tmp_path: Path, prep_logger, field: str) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")
    point_path = _write_county(source, "04003", point=True)
    pyogrio.write_dataframe(pyogrio.read_dataframe(point_path).drop(columns=field), point_path, driver="ESRI Shapefile")

    with pytest.raises(ValueError, match="missing required columns") as error:
        prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)

    expected = field
    got = str(error.value)
    assert expected in got


def test_prepare_state_gdb_carries_mailing_address_block_as_text(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "AZ"
    _write_county(source, "04003")
    point_path = _write_county(source, "04003", point=True)
    table = pyogrio.read_dataframe(point_path).assign(
        MUNITPRFX="APT", MUNITNUM="007", MCITY="TUCSON", MSTATE="AZ", MZIP="01234", MZIP4="0056",
    )
    pyogrio.write_dataframe(table, point_path, driver="ESRI Shapefile")
    output = tmp_path / "prepared" / "AZ.gdb"

    prepare_state_gdb(source, output, logger=prep_logger)

    got = clean_points(read_points(output, keep_columns=DEFAULT_POINT_COLUMNS)).iloc[0]
    expected = {
        "MUNITPRFX": "APT", "MUNITNUM": "007", "MCITY": "TUCSON", "MSTATE": "AZ", "MZIP": "01234", "MZIP4": "0056",
    }
    assert expected == {column: got[column] for column in expected}