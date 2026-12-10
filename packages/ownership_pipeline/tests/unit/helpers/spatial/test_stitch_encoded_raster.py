from pathlib import Path
import runpy

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from ownership_pipeline import assert_encoded_ownership_landcover_raster_contract
from ownership_pipeline.encoding_resources import final_encoded_codes
from ownership_pipeline.helpers.spatial.stitch_encoded_raster import (
    discover_state_encoded_rasters,
    stitch_encoded_state_rasters,
)


def _write_raster(path: Path, array: np.ndarray, *, x_origin: float, crs: str = "EPSG:4269") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=from_origin(x_origin, 2, 1, 1),
        nodata=0,
    ) as dataset:
        dataset.write(array, 1)


def test_discover_state_encoded_rasters_finds_unpacked_state_outputs(tmp_path: Path) -> None:
    _write_raster(tmp_path / "AZ" / "AZ_Final_Encoded.tif", np.array([[1]], dtype=np.uint8), x_origin=0)
    _write_raster(tmp_path / "CA" / "CA_Final_Encoded.tif", np.array([[1]], dtype=np.uint8), x_origin=1)
    (tmp_path / "notes").mkdir()

    raster_paths = discover_state_encoded_rasters(tmp_path)

    assert raster_paths == [
        tmp_path / "AZ" / "AZ_Final_Encoded.tif",
        tmp_path / "CA" / "CA_Final_Encoded.tif",
    ]


def test_stitch_encoded_state_rasters_fills_seam_gaps_with_majority_neighbor(tmp_path: Path) -> None:
    valid_code = int(final_encoded_codes()[0]["raster_code"])
    left_path = tmp_path / "AL" / "AL_Final_Encoded.tif"
    right_path = tmp_path / "GA" / "GA_Final_Encoded.tif"
    output_path = tmp_path / "stitched" / "US_Final_Encoded.tif"

    _write_raster(left_path, np.full((2, 2), valid_code, dtype=np.uint8), x_origin=0)
    _write_raster(right_path, np.full((2, 2), valid_code, dtype=np.uint8), x_origin=3)

    written = stitch_encoded_state_rasters([left_path, right_path], output_path=output_path)

    assert written == output_path
    assert_encoded_ownership_landcover_raster_contract(output_path)
    with rasterio.open(output_path) as source:
        data = source.read(1)

    assert data.shape == (2, 5)
    assert np.all(data[:, 2] == valid_code)


def test_stitch_encoded_state_rasters_uses_max_for_overlaps(tmp_path: Path) -> None:
    low_code = int(final_encoded_codes()[0]["raster_code"])
    high_code = low_code + 1
    left_path = tmp_path / "AL" / "AL_Final_Encoded.tif"
    right_path = tmp_path / "GA" / "GA_Final_Encoded.tif"
    output_path = tmp_path / "stitched" / "US_Final_Encoded.tif"

    _write_raster(left_path, np.full((2, 2), low_code, dtype=np.uint8), x_origin=0)
    _write_raster(right_path, np.full((2, 2), high_code, dtype=np.uint8), x_origin=0)

    stitch_encoded_state_rasters([left_path, right_path], output_path=output_path)

    with rasterio.open(output_path) as source:
        data = source.read(1)

    assert np.all(data == high_code)


@pytest.mark.parametrize("reverse_sources", [False, True])
def test_state_masks_preserve_each_states_values_in_overlapping_rectangles(tmp_path: Path, reverse_sources: bool) -> None:
    low_code = int(final_encoded_codes()[0]["raster_code"])
    high_code = int(final_encoded_codes()[1]["raster_code"])
    paths = [tmp_path / state / f"{state}_Final_Encoded.tif" for state in ("DE", "MD")]
    for path, code in zip(paths, (low_code, high_code), strict=True):
        _write_raster(path, np.full((2, 2), code, dtype=np.uint8), x_origin=0)
    boundaries = gpd.GeoDataFrame(
        {"STUSPS": ["DE", "MD"]},
        geometry=[box(0, 0, 1, 2), box(1, 0, 2, 2)],
        crs="EPSG:4269",
    )
    output_path = tmp_path / "stitched.tif"

    stitch_encoded_state_rasters(
        list(reversed(paths)) if reverse_sources else paths,
        output_path=output_path,
        state_boundaries=boundaries,
    )

    expected = np.array([[low_code, high_code], [low_code, high_code]], dtype=np.uint8)
    with rasterio.open(output_path) as source:
        actual = source.read(1)
    np.testing.assert_array_equal(expected, actual)
    for path, code in zip(paths, (low_code, high_code), strict=True):
        with rasterio.open(path) as source:
            np.testing.assert_array_equal(np.full((2, 2), code, dtype=np.uint8), source.read(1))
    assert not list(tmp_path.glob(".masked_states_*"))


@pytest.mark.parametrize("exclude_center", [False, True])
def test_gap_fill_respects_boundary_holes(tmp_path: Path, exclude_center: bool) -> None:
    valid_code = int(final_encoded_codes()[0]["raster_code"])
    path = tmp_path / "DE_Final_Encoded.tif"
    values = np.full((3, 3), valid_code, dtype=np.uint8)
    values[1, 1] = 0
    _write_raster(path, values, x_origin=0)
    boundary = box(0, -1, 3, 2)
    if exclude_center:
        boundary = boundary.difference(box(1, 0, 2, 1))
    boundaries = gpd.GeoDataFrame({"STUSPS": ["DE"]}, geometry=[boundary], crs="EPSG:4269")
    output_path = tmp_path / "stitched.tif"

    stitch_encoded_state_rasters([path], output_path=output_path, state_boundaries=boundaries)

    expected = values.copy()
    expected[1, 1] = 0 if exclude_center else valid_code
    with rasterio.open(output_path) as source:
        actual = source.read(1)
    np.testing.assert_array_equal(expected, actual)


def test_boundary_mask_reprojects_to_source_grid(tmp_path: Path) -> None:
    valid_code = int(final_encoded_codes()[0]["raster_code"])
    path = tmp_path / "DE_Final_Encoded.tif"
    _write_raster(path, np.full((2, 2), valid_code, dtype=np.uint8), x_origin=0)
    boundaries = gpd.GeoDataFrame(
        {"STUSPS": ["DE"]}, geometry=[box(0, 0, 1, 2)], crs="EPSG:4269"
    ).to_crs("EPSG:3857")
    output_path = tmp_path / "stitched.tif"

    stitch_encoded_state_rasters([path], output_path=output_path, state_boundaries=boundaries)

    expected = np.array([[valid_code, 0], [valid_code, 0]], dtype=np.uint8)
    with rasterio.open(output_path) as source:
        actual = source.read(1)
    np.testing.assert_array_equal(expected, actual)


@pytest.mark.parametrize("case", ["missing_state", "missing_crs", "empty_geometry", "missing_column"])
def test_invalid_boundaries_fail_before_merging(tmp_path: Path, case: str) -> None:
    path = tmp_path / "DE_Final_Encoded.tif"
    _write_raster(path, np.ones((2, 2), dtype=np.uint8), x_origin=0)
    boundaries = gpd.GeoDataFrame(
        {"STUSPS": ["MD" if case == "missing_state" else "DE"]},
        geometry=[box(0, 0, 2, 2) if case != "empty_geometry" else None],
        crs="EPSG:4269" if case != "missing_crs" else None,
    )
    if case == "missing_column":
        boundaries = boundaries.drop(columns="STUSPS")
    output_path = tmp_path / "stitched.tif"

    with pytest.raises(ValueError, match="boundaries"):
        stitch_encoded_state_rasters([path], output_path=output_path, state_boundaries=boundaries)

    assert not output_path.exists()
    assert not list(tmp_path.glob(".masked_states_*"))


def test_remaining_boundary_nodata_is_reported_without_inventing_coverage(tmp_path: Path, capsys) -> None:
    valid_code = int(final_encoded_codes()[0]["raster_code"])
    path = tmp_path / "DE_Final_Encoded.tif"
    expected = np.zeros((3, 3), dtype=np.uint8)
    expected[0, 0] = valid_code
    _write_raster(path, expected, x_origin=0)
    boundaries = gpd.GeoDataFrame(
        {"STUSPS": ["DE"]}, geometry=[box(0, -1, 3, 2)], crs="EPSG:4269"
    )
    output_path = tmp_path / "stitched.tif"

    stitch_encoded_state_rasters(
        [path], output_path=output_path, state_boundaries=boundaries, console_progress=True
    )

    with rasterio.open(output_path) as source:
        actual = source.read(1)
    np.testing.assert_array_equal(expected, actual)
    assert "'inside_boundary_nodata_pixel_count': 8" in capsys.readouterr().out


def test_seam_fill_uses_neighbor_halo_across_processing_windows(tmp_path: Path) -> None:
    valid_code = int(final_encoded_codes()[0]["raster_code"])
    path = tmp_path / "DE_Final_Encoded.tif"
    values = np.full((3, 2050), valid_code, dtype=np.uint8)
    values[:, 2048] = 0
    _write_raster(path, values, x_origin=0)
    output_path = tmp_path / "stitched.tif"

    stitch_encoded_state_rasters([path], output_path=output_path)

    expected = np.full(values.shape, valid_code, dtype=np.uint8)
    with rasterio.open(output_path) as source:
        actual = source.read(1)
    np.testing.assert_array_equal(expected, actual)


def test_stitch_runner_loads_county_boundaries_and_masks_sources(tmp_path: Path, monkeypatch) -> None:
    low_code = int(final_encoded_codes()[0]["raster_code"])
    high_code = int(final_encoded_codes()[1]["raster_code"])
    for state, code in (("DE", low_code), ("MD", high_code)):
        _write_raster(
            tmp_path / state / f"{state}_Final_Encoded.tif",
            np.full((2, 2), code, dtype=np.uint8),
            x_origin=0,
            crs="EPSG:5070",
        )
    counties = gpd.GeoDataFrame(
        {"STATEFP": ["10", "24"]}, geometry=[box(0, 0, 1, 2), box(1, 0, 2, 2)], crs="EPSG:5070"
    )
    states = counties.assign(STUSPS=["DE", "MD"])
    county_path = tmp_path / "counties.geojson"
    state_path = tmp_path / "states.geojson"
    counties.to_file(county_path, driver="GeoJSON", engine="pyogrio")
    states.to_file(state_path, driver="GeoJSON", engine="pyogrio")
    output_path = tmp_path / "stitched" / "US_Final_Encoded.tif"
    monkeypatch.setattr(
        "sys.argv",
        [
            "run_stitch_encoded_raster.py",
            "--input-dir", str(tmp_path),
            "--county-path", str(county_path),
            "--state-reference-path", str(state_path),
            "--output-path", str(output_path),
        ],
    )
    runner = runpy.run_path(str(Path(__file__).resolve().parents[6] / "run_stitch_encoded_raster.py"))

    assert runner["main"]() == 0

    expected = np.array([[low_code, high_code], [low_code, high_code]], dtype=np.uint8)
    with rasterio.open(output_path) as source:
        actual = source.read(1)
    np.testing.assert_array_equal(expected, actual)
    assert output_path.with_name("US_Final_Encoded_log.json").exists()
    assert output_path.with_name("US_Final_Encoded_forest_acres_by_state.csv").exists()
