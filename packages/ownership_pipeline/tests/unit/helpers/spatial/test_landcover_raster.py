from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from ownership_pipeline import rasterize_like, read_raster_grid_metadata, write_aligned_raster


def _write_reference_raster(path: Path) -> None:
    array = np.array([[11, 12], [21, 22]], dtype=np.uint8)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=1,
        dtype="uint8",
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
        nodata=0,
    ) as dataset:
        dataset.write(array, 1)


def test_landcover_raster_preserves_grid_metadata_and_rasterizes_to_same_grid(tmp_path: Path) -> None:
    raster_path = tmp_path / "reference.tif"
    _write_reference_raster(raster_path)
    parcels = gpd.GeoDataFrame(
        {
            "PARCEL_RASTER_ID": [7, 9],
            "geometry": [box(0, 1, 1, 2), box(1, 0, 2, 1)],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )

    grid = read_raster_grid_metadata(raster_path).to_dict()
    result = rasterize_like(raster_path, parcels, "PARCEL_RASTER_ID", fill_value=0, dtype="uint16")

    assert grid["width"] == 2
    assert grid["height"] == 2
    assert grid["x_resolution"] == 1.0
    assert grid["y_resolution"] == 1.0
    assert result.dtype == np.uint16
    assert result.tolist() == [[7, 0], [0, 9]]


def test_landcover_raster_writes_aligned_raster(tmp_path: Path) -> None:
    raster_path = tmp_path / "reference.tif"
    output_path = tmp_path / "join_index.tif"
    _write_reference_raster(raster_path)
    array = np.array([[5, 0], [0, 8]], dtype=np.uint16)

    written_path = write_aligned_raster(raster_path, array, output_path, dtype="uint16", nodata_value=0)
    grid = read_raster_grid_metadata(raster_path).to_dict()

    with rasterio.open(written_path) as dataset:
        written = dataset.read(1)
        assert dataset.crs == grid["crs"]
        assert dataset.transform == grid["transform"]
        assert dataset.width == grid["width"]
        assert dataset.height == grid["height"]
        assert dataset.dtypes[0] == "uint16"
        assert written.tolist() == [[5, 0], [0, 8]]
