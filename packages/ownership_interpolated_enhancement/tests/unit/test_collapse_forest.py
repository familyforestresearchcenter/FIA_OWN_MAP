from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from ownership_interpolated_enhancement import (
    CollapseClassMapError,
    CollapseCountMismatchError,
    CollapseInputError,
    CollapseOutputExistsError,
    CollapseUnmappedValueError,
    build_collapse_lut,
    build_structured_logger,
    collapse_encoded_raster,
)
from ownership_interpolated_enhancement import collapse_forest
from ownership_pipeline.encoding_resources import final_encoded_codes


CLASS_VALUES = {
    "Family Forest": 1,
    "Corporate Forest": 2,
    "Federal Forest": 3,
    "State Forest": 4,
    "Local Forest": 5,
    "Tribal Forest": 6,
}


def write_raster(path: Path, array: np.ndarray, *, nodata: int | None = 0) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:5070",
        transform=from_origin(0, 300, 30, 30),
        nodata=nodata,
    ) as destination:
        destination.write(array, 1)
    return path


def sample_array(height: int, width: int) -> np.ndarray:
    # 1: -98 unknown landcover, 5: -98 forest, 2: -98 water, 19: -99 unknown landcover, 23: -99 forest, 20: -99 water
    values = np.array([0, 1, 5, 2, 19, 23, 20, 3], dtype=np.uint8)
    return np.resize(values, (height, width))


def first_forest_code(group: str) -> int:
    return next(
        int(row["raster_code"])
        for row in final_encoded_codes()
        if row["curated_symbology_group"] == group and row["is_forested"]
    )


@pytest.mark.parametrize(
    ("name", "raster_code", "expected"),
    [
        ("no_parcel_forest_is_unknown_no_coverage", 5, 8),
        ("no_parcel_mixed_forest_is_unknown_no_coverage", 7, 8),
        ("missing_attrs_forest_is_unknown_missing", 23, 7),
        ("missing_attrs_woody_wetland_is_unknown_missing", 30, 7),
        ("no_parcel_unknown_landcover_is_non_forest", 1, 9),
        ("missing_attrs_unknown_landcover_is_non_forest", 19, 9),
        ("no_parcel_developed_is_non_forest", 3, 9),
        ("missing_attrs_crops_is_non_forest", 29, 9),
        ("no_parcel_water_is_water", 2, 10),
        ("missing_attrs_water_is_water", 20, 10),
        ("nodata_stays_zero", 0, 0),
        ("unused_value_stays_zero", 250, 0),
    ],
)
def test_lut_unknown_and_ownership_agnostic_classes(name: str, raster_code: int, expected: int) -> None:
    got = int(build_collapse_lut().lut[raster_code])

    assert expected == got, name


@pytest.mark.parametrize("group", sorted(CLASS_VALUES))
def test_lut_owner_groups_map_every_forest_code(group: str) -> None:
    lut = build_collapse_lut().lut
    codes = [
        int(row["raster_code"])
        for row in final_encoded_codes()
        if row["curated_symbology_group"] == group
    ]
    expected = [CLASS_VALUES[group]] * len(codes)

    got = [int(lut[code]) for code in codes]

    assert codes
    assert expected == got


def test_lut_is_256_uint8_read_only_and_maps_every_payload_code() -> None:
    collapse_lut = build_collapse_lut()
    expected = {int(row["raster_code"]) for row in final_encoded_codes()}

    got = {int(code) for code in np.flatnonzero(collapse_lut.lut)}

    assert (256,) == collapse_lut.lut.shape
    assert np.uint8 == collapse_lut.lut.dtype
    assert not collapse_lut.lut.flags.writeable
    assert expected == got
    assert [1, 2, 3, 4, 5, 6, 7, 8, 9, 10] == [definition.value for definition in collapse_lut.classes]


def test_unknown_classes_cover_every_unknown_forest_row() -> None:
    collapse_lut = build_collapse_lut()
    expected = sorted(
        int(row["raster_code"])
        for row in final_encoded_codes()
        if row["curated_symbology_group"] == "Unknown Forest"
    )

    got = sorted(collapse_lut.source_values[7] + collapse_lut.source_values[8])

    assert 18 == len(expected)
    assert 9 == len(collapse_lut.source_values[7])
    assert 9 == len(collapse_lut.source_values[8])
    assert expected == got


def test_lut_rejects_unknown_forest_with_other_ownership_code() -> None:
    codes = [
        {
            "raster_code": 5,
            "ownership_code": 12,
            "landcover_group": "deciduous_forest",
            "is_forested": True,
            "curated_symbology_group": "Unknown Forest",
        }
    ]

    with pytest.raises(CollapseClassMapError):
        build_collapse_lut(codes)


def test_collapse_counts_nodata_dictionary_and_log(tmp_path: Path) -> None:
    array = sample_array(20, 20)
    input_path = write_raster(tmp_path / "encoded.tif", array)
    output_path = tmp_path / "collapsed.tif"
    log_path = tmp_path / "collapsed_log.json"
    logger = build_structured_logger(log_path)
    lut = build_collapse_lut().lut
    expected_array = lut[array]
    expected_counts = {value: int((expected_array == value).sum()) for value in range(1, 11)}

    got_counts = collapse_encoded_raster(input_path, output_path, logger)

    with rasterio.open(output_path) as output:
        got_array = output.read(1)
        got_nodata = output.nodata
        got_dtype = output.dtypes[0]
        got_is_tiled = output.profile["tiled"]
        got_compress = output.profile["compress"]
        got_crs = output.crs.to_string()
    rows = list(csv.reader((tmp_path / "collapsed_dictionary.csv").open(encoding="utf-8", newline="")))
    log = json.loads(log_path.read_text(encoding="utf-8"))
    completed = [event for event in log["events"]["DEBUG"] if event["event_type"] == "stage_complete"]
    assert expected_counts == got_counts
    assert np.array_equal(expected_array, got_array)
    assert (expected_array == 0).sum() == (array == 0).sum()
    assert 0 == got_nodata
    assert "uint8" == got_dtype
    assert got_is_tiled is True
    assert "zstd" == got_compress.lower()
    assert "EPSG:5070" == got_crs
    assert ["Class_Value", "Map_Class", "Color", "Source_Raster_Values"] == rows[0]
    assert ["8", "Unknown Forest (No Parcel Coverage)", "#F2A6D8"] == rows[8][:3]
    assert "5;6;7;12;14;15;16;17;18" == rows[8][3]
    assert 11 == len(rows)
    assert 1 == len(completed)
    assert completed[0]["details"]["elapsed_seconds"] >= 0
    assert log["events"]["ERROR"] == []
    assert not (tmp_path / "collapsed.tif.partial").exists()


def test_collapse_tiny_raster_is_not_tiled(tmp_path: Path) -> None:
    array = sample_array(4, 6)
    input_path = write_raster(tmp_path / "tiny.tif", array)
    output_path = tmp_path / "tiny_collapsed.tif"
    expected = build_collapse_lut().lut[array]

    collapse_encoded_raster(input_path, output_path, build_structured_logger(None))

    with rasterio.open(output_path) as output:
        got = output.read(1)
        got_is_tiled = output.profile["tiled"]
    assert np.array_equal(expected, got)
    assert got_is_tiled is False


def test_collapse_fails_on_unmapped_value_and_leaves_no_output(tmp_path: Path) -> None:
    array = sample_array(20, 20)
    array[3, 3] = 250
    input_path = write_raster(tmp_path / "encoded.tif", array)
    output_path = tmp_path / "collapsed.tif"
    log_path = tmp_path / "log.json"

    with pytest.raises(CollapseUnmappedValueError, match="250"):
        collapse_encoded_raster(input_path, output_path, build_structured_logger(log_path))

    log = json.loads(log_path.read_text(encoding="utf-8"))
    expected_codes = ["COLLAPSE_UNMAPPED_VALUES"]
    got_codes = [event["issue_code"] for event in log["events"]["ERROR"]]
    assert expected_codes == got_codes
    assert log["events"]["ERROR"][0]["details"]["elapsed_seconds"] >= 0
    assert "collapse_pass" == log["events"]["ERROR"][0]["details"]["failed_operation"]
    assert not output_path.exists()
    assert not (tmp_path / "collapsed.tif.partial").exists()
    assert not (tmp_path / "collapsed_dictionary.csv").exists()


def test_collapse_fails_when_output_counts_do_not_match(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    input_path = write_raster(tmp_path / "encoded.tif", sample_array(20, 20))
    output_path = tmp_path / "collapsed.tif"
    original = collapse_forest._write_collapsed

    def corrupting_write(input_file, partial_path, *args, **kwargs):
        result = original(input_file, partial_path, *args, **kwargs)
        with rasterio.open(partial_path, "r+") as partial:
            block = partial.read(1)
            block[1, 1] = 9 if block[1, 1] != 9 else 10
            partial.write(block, 1)
        return result

    monkeypatch.setattr(collapse_forest, "_write_collapsed", corrupting_write)

    with pytest.raises(CollapseCountMismatchError):
        collapse_encoded_raster(input_path, output_path, build_structured_logger(None))

    assert not output_path.exists()
    assert not (tmp_path / "collapsed.tif.partial").exists()


def test_collapse_rejects_input_with_wrong_nodata(tmp_path: Path) -> None:
    input_path = write_raster(tmp_path / "encoded.tif", sample_array(20, 20), nodata=255)

    with pytest.raises(CollapseInputError, match="nodata"):
        collapse_encoded_raster(input_path, tmp_path / "out.tif", build_structured_logger(None))


def test_collapse_refuses_existing_output_unless_overwrite(tmp_path: Path) -> None:
    input_path = write_raster(tmp_path / "encoded.tif", sample_array(20, 20))
    output_path = tmp_path / "collapsed.tif"
    output_path.write_bytes(b"existing")

    with pytest.raises(CollapseOutputExistsError):
        collapse_encoded_raster(input_path, output_path, build_structured_logger(None))
    expected_untouched = b"existing"
    got_untouched = output_path.read_bytes()
    collapse_encoded_raster(input_path, output_path, build_structured_logger(None), overwrite=True)

    assert expected_untouched == got_untouched
    with rasterio.open(output_path) as output:
        assert 1 == output.count
