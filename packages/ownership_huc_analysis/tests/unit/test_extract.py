import json
from pathlib import Path

import geopandas as gpd
import pyogrio
import pytest
from shapely.geometry import MultiPolygon, Point, Polygon, box

from ownership_huc_analysis import logging as huc_logging
from ownership_huc_analysis import extract as huc_extract
from ownership_huc_analysis.logging import ISSUE_REGISTRY_PATH as REGISTRY_PATH, build_huc_logger, huc_stage
from ownership_huc_analysis.extract import (
    build_huc_gdb,
    read_huc_polygon,
    select_state_parcels,
    select_state_points,
)


def _issue_codes(logger) -> list[str]:
    return [event["issue_code"] for event in logger.events if event["event_type"] == "issue"]


def _write_state_gdb(
    path: Path, parcel_boxes: dict[str, tuple], point_ids: list[str], owner_prefix: str = "OWNER", crs: str = "EPSG:4269",
    extra_geometries: dict | None = None,
) -> None:
    ids = list(parcel_boxes) + list(extra_geometries or {})
    geometries = [box(*bounds) for bounds in parcel_boxes.values()] + list((extra_geometries or {}).values())
    parcels = gpd.GeoDataFrame({"PRCLDMPID": ids, "PARCELAPN": ids, "FIPS": "00001"}, geometry=geometries, crs=crs)
    points = gpd.GeoDataFrame(
        {"PRCLDMPID": point_ids, "OWN1": [f"{owner_prefix} {i}" for i, _ in enumerate(point_ids)]},
        geometry=[Point(0.5, 0.5)] * len(point_ids), crs=crs,
    )
    pyogrio.write_dataframe(parcels, path, layer="Parcels", driver="OpenFileGDB", promote_to_multi=True, geometry_type="MultiPolygon")
    pyogrio.write_dataframe(points, path, layer="Propertypoints", driver="OpenFileGDB", append=False, geometry_type="Point")


def test_build_huc_gdb_keeps_whole_parcels_and_reports_in_huc_part(tmp_path) -> None:
    state_gdb = tmp_path / "AA.gdb"
    _write_state_gdb(
        state_gdb,
        {"inside": (1, 1, 2, 2), "crossing": (3, 1, 6, 2), "touching": (4, 1, 5, 2), "outside": (8, 1, 9, 2)},
        ["inside", "crossing", "crossing", "touching", "outside"],
        extra_geometries={
            "multi": MultiPolygon([box(1, 3, 2, 3.5), box(3, 3, 6, 3.5)]),
            "bowtie": Polygon([(0, 0), (2, 2), (2, 0), (0, 2)]),
        },
    )

    manifest = build_huc_gdb("00000001", box(0, 0, 4, 4), {"AA": state_gdb}, tmp_path / "out")

    gdb = tmp_path / "out" / "00000001.gdb"
    got_parcels = pyogrio.read_dataframe(gdb, layer="parcels").set_index("PRCLDMPID")
    got_points = pyogrio.read_dataframe(gdb, layer="Propertypoints", read_geometry=False)
    assert ["bowtie", "crossing", "inside", "multi"] == sorted(got_parcels.index)
    assert (3.0, 1.0, 6.0, 2.0) == tuple(got_parcels.loc["crossing"].geometry.bounds)
    expected_crossing_pct = 100 / 3
    assert 100.0 == got_parcels.loc["inside", "PCT_IN_HUC"]
    assert 100.0 == got_parcels.loc["bowtie", "PCT_IN_HUC"]
    assert expected_crossing_pct == pytest.approx(got_parcels.loc["crossing", "PCT_IN_HUC"], abs=0.01)
    assert 50.0 == pytest.approx(got_parcels.loc["multi", "PCT_IN_HUC"], abs=0.01)
    expected_in_huc_acres = gpd.GeoSeries([box(3, 1, 4, 2)], crs="EPSG:4269").to_crs("EPSG:5070").area.iloc[0] / 4046.8564224
    assert expected_in_huc_acres == pytest.approx(got_parcels.loc["crossing", "PARCEL_AREA_IN_HUC"])
    assert ["inside", "crossing", "crossing"] == list(got_points["PRCLDMPID"])
    assert (4, 3, 5, 2, 1) == (
        manifest["parcel_count"], manifest["point_count"], manifest["parcels_intersecting"],
        manifest["parcels_crossing"], manifest["parcels_dropped_empty"],
    )
    assert "whole_parcels_intersecting_huc" == manifest["parcel_selection"]


def test_select_state_parcels_dissolves_repeated_ids_into_one_row(tmp_path) -> None:
    parcels = gpd.GeoDataFrame(
        {"PRCLDMPID": ["a", "a"], "PARCELAPN": ["a", "a"], "FIPS": "00001"},
        geometry=[box(3, 1, 5, 2), box(1, 1, 2, 2)], crs="EPSG:4269",
    )
    pyogrio.write_dataframe(parcels, tmp_path / "AA.gdb", layer="Parcels", driver="OpenFileGDB", promote_to_multi=True, geometry_type="MultiPolygon")

    got = select_state_parcels(tmp_path / "AA.gdb", box(0, 0, 4, 4))

    assert 1 == len(got)
    assert 2 / 3 * 100 == pytest.approx(got["PCT_IN_HUC"].iloc[0], abs=0.01)  # (1 + 1) of (2 + 1) square units


def test_build_huc_gdb_rejects_parcel_ids_repeated_across_states(tmp_path) -> None:
    for state in ("AA", "BB"):
        _write_state_gdb(tmp_path / f"{state}.gdb", {"same": (1, 1, 2, 2)}, ["same"])
    logger = build_huc_logger(None, REGISTRY_PATH)

    with pytest.raises(ValueError, match="repeat across states"):
        build_huc_gdb(
            "00000001", box(0, 0, 4, 4),
            {"AA": tmp_path / "AA.gdb", "BB": tmp_path / "BB.gdb"}, tmp_path / "out", logger,
        )

    expected_codes = ["HUC_PARCEL_IDS_REPEAT_ACROSS_STATES"]
    got_codes = _issue_codes(logger)
    assert expected_codes == got_codes
    assert not (tmp_path / "out" / "00000001.gdb").exists()
    assert not (tmp_path / "out" / "00000001.staging.gdb").exists()


def test_build_huc_gdb_keeps_preexisting_staging_gdb(tmp_path) -> None:
    _write_state_gdb(tmp_path / "AA.gdb", {"a": (1, 1, 2, 2)}, ["a"])
    leftover = tmp_path / "out" / "00000001.staging.gdb"
    leftover.mkdir(parents=True)

    with pytest.raises(FileExistsError, match="Leftover staging"):
        build_huc_gdb("00000001", box(0, 0, 4, 4), {"AA": tmp_path / "AA.gdb"}, tmp_path / "out")

    assert leftover.exists()


def test_build_huc_gdb_rejects_when_no_parcels_intersect(tmp_path) -> None:
    _write_state_gdb(tmp_path / "AA.gdb", {"far": (8, 1, 9, 2)}, ["far"])
    logger = build_huc_logger(None, REGISTRY_PATH)

    with pytest.raises(ValueError, match="No parcels intersect"):
        build_huc_gdb("00000001", box(0, 0, 4, 4), {"AA": tmp_path / "AA.gdb"}, tmp_path / "out", logger)

    assert ["HUC_NO_PARCELS"] == _issue_codes(logger)
    assert not (tmp_path / "out" / "00000001.gdb").exists()


def test_select_state_parcels_rejects_wrong_crs(tmp_path) -> None:
    _write_state_gdb(tmp_path / "AA.gdb", {"a": (1, 1, 2, 2)}, ["a"], crs="EPSG:4326")
    logger = build_huc_logger(None, REGISTRY_PATH)

    with pytest.raises(ValueError, match="CRS"):
        select_state_parcels(tmp_path / "AA.gdb", box(0, 0, 4, 4), logger)

    assert ["HUC_INPUT_INVALID"] == _issue_codes(logger)


@pytest.mark.parametrize("bad_huc8", ["1234567", "123456789", "1234567a", "12345678' OR '1'='1", ""])
@pytest.mark.parametrize("entry", ["read_huc_polygon", "build_huc_gdb"])
def test_huc8_must_be_exactly_eight_digits(tmp_path, entry, bad_huc8) -> None:
    logger = build_huc_logger(None, REGISTRY_PATH)

    with pytest.raises(ValueError, match="8 digits"):
        if entry == "read_huc_polygon":
            read_huc_polygon(tmp_path / "missing.json", bad_huc8, logger)
        else:
            build_huc_gdb(bad_huc8, box(0, 0, 4, 4), {}, tmp_path / "out", logger)

    assert ["HUC_INPUT_INVALID"] == _issue_codes(logger)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("chunk_size", "point_ids", "expected_ids"),
    [
        (2, ["a", "b", "a", "c", "a"], ["a", "a", "a"]),  # selection spans three chunks, order and duplicates kept
        (3, ["a", "a", "b", "a"], ["a", "a", "a"]),  # a match sits exactly on the chunk boundary
        (2, ["b", "c"], []),  # no match
        (2, [], []),  # layer with zero points
    ],
)
def test_select_state_points_reads_across_chunks(tmp_path, monkeypatch, chunk_size, point_ids, expected_ids) -> None:
    _write_state_gdb(tmp_path / "AA.gdb", {"a": (1, 1, 2, 2)}, point_ids)
    monkeypatch.setattr(huc_extract, "POINT_CHUNK_SIZE", chunk_size)

    got = select_state_points(tmp_path / "AA.gdb", {"a"})

    assert expected_ids == list(got["PRCLDMPID"])


def test_build_huc_gdb_handles_layer_with_zero_points(tmp_path) -> None:
    _write_state_gdb(tmp_path / "AA.gdb", {"a": (1, 1, 2, 2)}, [])

    got = build_huc_gdb("00000001", box(0, 0, 4, 4), {"AA": tmp_path / "AA.gdb"}, tmp_path / "out")

    expected = (1, 0, 1)
    assert expected == (got["parcel_count"], got["point_count"], got["sources"][0]["parcels_without_points"])


def test_huc_stage_logs_type_only_for_unexpected_errors() -> None:
    logger = build_huc_logger(None, REGISTRY_PATH)

    with pytest.raises(ValueError):
        with huc_stage(logger, "huc_extract"):
            raise ValueError("SECRET OWNER NAME 123 MAIN ST")

    got_text = json.dumps(logger.events, default=str)
    assert ["HUC_STAGE_FAILED"] == _issue_codes(logger)
    assert "ValueError" in got_text
    assert "SECRET" not in got_text


def test_fail_stage_truncates_messages_of_huc_errors() -> None:
    logger = build_huc_logger(None, REGISTRY_PATH)
    exc = huc_logging.HucValueError("x" * 1000)

    huc_logging.fail_stage(logger, "huc_extract", huc_extract.HucLogDefinitions.HUC_INPUT_INVALID, exc)

    got = [event for event in logger.events if event["event_type"] == "issue"][0]["details"]["error"]
    assert huc_logging.MAX_SAFE_MESSAGE_CHARS == len(got)


def test_build_huc_gdb_rejects_existing_output(tmp_path) -> None:
    _write_state_gdb(tmp_path / "AA.gdb", {"a": (1, 1, 2, 2)}, ["a"])
    (tmp_path / "out" / "00000001.gdb").mkdir(parents=True)

    with pytest.raises(FileExistsError, match="already exists"):
        build_huc_gdb("00000001", box(0, 0, 4, 4), {"AA": tmp_path / "AA.gdb"}, tmp_path / "out")
