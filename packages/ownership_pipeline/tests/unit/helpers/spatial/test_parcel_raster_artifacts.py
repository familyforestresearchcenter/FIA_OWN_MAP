from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Point, Polygon, box

from ownership_pipeline import (
    OwnershipDataset,
    crop_landcover_to_join_index,
    rasterize_parcel_join_index,
    remap_join_index_to_owncd_raster,
)


def _write_reference_raster(path: Path) -> None:
    array = np.zeros((4, 4), dtype=np.uint8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=4,
        width=4,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0, 4, 1, 1),
        nodata=0,
    ) as dataset:
        dataset.write(array, 1)


def test_rasterize_parcel_join_index_builds_cropped_aligned_raster(tmp_path: Path) -> None:
    raster_path = tmp_path / "landcover.tif"
    join_index_raster_path = tmp_path / "join_index.tif"
    _write_reference_raster(raster_path)
    parcel_table = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["a", "b"],
            "JOIN_INDEX": [0, 1],
            "geometry": [box(0, 3, 1, 4), box(1, 2, 2, 3)],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )

    written_path = rasterize_parcel_join_index(parcel_table, raster_path, join_index_raster_path)

    with rasterio.open(written_path) as dataset:
        written = dataset.read(1)
        assert dataset.width == 2
        assert dataset.height == 2
        assert dataset.transform == from_origin(0, 4, 1, 1)
        assert dataset.nodata == -1
        assert written.tolist() == [[0, -1], [-1, 1]]


def test_remap_join_index_to_owncd_raster_reuses_join_index_raster(tmp_path: Path) -> None:
    raster_path = tmp_path / "landcover.tif"
    join_index_raster_path = tmp_path / "join_index.tif"
    owncd_raster_path = tmp_path / "owncd.tif"
    _write_reference_raster(raster_path)
    parcel_table = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["a", "b"],
            "JOIN_INDEX": [0, 1],
            "geometry": [box(0, 3, 1, 4), box(1, 2, 2, 3)],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )
    rasterize_parcel_join_index(parcel_table, raster_path, join_index_raster_path)
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "PRCLDMPID": ["a", "b"],
                "JOIN_INDEX": [0, 1],
                "owncd": [41, 45],
            }
        ),
        id_col="PRCLDMPID",
    )

    written_path = remap_join_index_to_owncd_raster(dataset, join_index_raster_path, owncd_raster_path)

    with rasterio.open(written_path) as source:
        written = source.read(1)
        assert source.nodata == -98
        assert written.tolist() == [[41, -98], [-98, 45]]


@pytest.mark.parametrize("boundary_crs", ["EPSG:4326", "EPSG:3857"])
def test_state_grid_covers_fractional_boundary_edges_outside_parcels(tmp_path: Path, boundary_crs: str) -> None:
    raster_path = tmp_path / "landcover.tif"
    join_path = tmp_path / "join_index.tif"
    _write_reference_raster(raster_path)
    parcels = gpd.GeoDataFrame(
        {"JOIN_INDEX": [7]}, geometry=[box(1, 2, 2, 3)], crs="EPSG:4326"
    )
    boundary = gpd.GeoDataFrame(geometry=[box(0.2, 0.2, 3.2, 3.2)], crs="EPSG:4326").to_crs(boundary_crs)

    rasterize_parcel_join_index(parcels, raster_path, join_path, state_boundary=boundary)

    expected = np.full((4, 4), -1, dtype=np.int32)
    expected[1, 1] = 7
    with rasterio.open(join_path) as source:
        assert from_origin(0, 4, 1, 1) == source.transform
        np.testing.assert_array_equal(expected, source.read(1))


def test_state_grid_with_no_parcels_retains_full_extent(tmp_path: Path) -> None:
    raster_path = tmp_path / "landcover.tif"
    join_path = tmp_path / "join_index.tif"
    _write_reference_raster(raster_path)
    parcels = gpd.GeoDataFrame({"JOIN_INDEX": []}, geometry=[], crs="EPSG:4326")
    boundary = gpd.GeoDataFrame(geometry=[box(0, 0, 4, 4)], crs="EPSG:4326")

    rasterize_parcel_join_index(parcels, raster_path, join_path, state_boundary=boundary)

    expected = np.full((4, 4), -1, dtype=np.int32)
    with rasterio.open(join_path) as source:
        np.testing.assert_array_equal(expected, source.read(1))


@pytest.mark.parametrize(
    ("geometries", "crs", "message"),
    [
        ([box(0, 0, 4, 4)], None, "declare a CRS"),
        ([], "EPSG:4326", "valid polygon geometries"),
        ([None], "EPSG:4326", "valid polygon geometries"),
        ([Polygon()], "EPSG:4326", "valid polygon geometries"),
        ([Point(1, 1)], "EPSG:4326", "valid polygon geometries"),
        ([Polygon([(0, 0), (2, 2), (0, 2), (2, 0), (0, 0)])], "EPSG:4326", "valid polygon geometries"),
    ],
)
def test_state_grid_rejects_invalid_boundary(tmp_path: Path, geometries, crs, message: str) -> None:
    raster_path = tmp_path / "landcover.tif"
    _write_reference_raster(raster_path)
    parcels = gpd.GeoDataFrame({"JOIN_INDEX": [0]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326")
    boundary = gpd.GeoDataFrame(geometry=geometries, crs=crs)

    with pytest.raises(ValueError, match=message):
        rasterize_parcel_join_index(parcels, raster_path, tmp_path / "join.tif", state_boundary=boundary)
    assert not (tmp_path / "join.tif").exists()


@pytest.mark.parametrize("bounds", [(0, 0, 4, 4), (-0.2, -0.2, 4.2, 4.2)])
def test_landcover_crop_preserves_full_grid_and_reference_nodata(tmp_path: Path, bounds) -> None:
    raster_path = tmp_path / "landcover.tif"
    join_path = tmp_path / "join.tif"
    crop_path = tmp_path / "crop.tif"
    _write_reference_raster(raster_path)
    values = np.arange(1, 17, dtype=np.uint8).reshape(4, 4)
    with rasterio.open(raster_path, "r+") as reference:
        reference.write(values, 1)
    parcels = gpd.GeoDataFrame({"JOIN_INDEX": [0]}, geometry=[box(0, 3, 1, 4)], crs="EPSG:4326")
    boundary = gpd.GeoDataFrame(geometry=[box(*bounds)], crs="EPSG:4326")
    rasterize_parcel_join_index(parcels, raster_path, join_path, state_boundary=boundary)

    crop_landcover_to_join_index(raster_path, join_path, crop_path)

    expected = values if bounds[0] == 0 else np.pad(values, 1, constant_values=0)
    with rasterio.open(crop_path) as crop, rasterio.open(join_path) as join:
        assert join.transform == crop.transform
        assert join.shape == crop.shape
        assert join.crs == crop.crs
        assert 0 == crop.nodata
        np.testing.assert_array_equal(expected, crop.read(1))


@pytest.mark.parametrize(
    ("transform", "crs", "nodata", "message"),
    [
        (from_origin(-1, 5, 1, 1), "EPSG:4326", None, "declare nodata"),
        (from_origin(0.2, 4, 1, 1), "EPSG:4326", 0, "align to the landcover pixel grid"),
        (from_origin(0, 4, 2, 2), "EPSG:4326", 0, "same CRS and resolution"),
        (from_origin(0, 4, 1, 1), "EPSG:3857", 0, "same CRS and resolution"),
    ],
)
def test_landcover_crop_rejects_incompatible_grid(tmp_path: Path, transform, crs, nodata, message: str) -> None:
    raster_path = tmp_path / "landcover.tif"
    join_path = tmp_path / "join.tif"
    crop_path = tmp_path / "crop.tif"
    _write_reference_raster(raster_path)
    with rasterio.open(raster_path, "r+") as reference:
        reference.nodata = nodata
    with rasterio.open(
        join_path, "w", driver="GTiff", count=1, dtype="int32",
        height=4, width=4, crs=crs, transform=transform, nodata=-1,
    ) as join:
        join.write(np.full((4, 4), -1, dtype=np.int32), 1)

    with pytest.raises(ValueError, match=message):
        crop_landcover_to_join_index(raster_path, join_path, crop_path)
    assert not crop_path.exists()
