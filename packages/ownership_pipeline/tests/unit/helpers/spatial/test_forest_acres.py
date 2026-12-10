import csv
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from ownership_pipeline.encoding_resources import final_encoded_codes
from ownership_pipeline.helpers.spatial.forest_acres import SQUARE_METERS_PER_ACRE, write_state_forest_acres_csv


def _write_raster(path: Path, array: np.ndarray, *, crs: str = "EPSG:5070", pixel_size: float = 30) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="uint8",
        crs=crs,
        transform=from_origin(0, array.shape[0] * pixel_size, pixel_size, pixel_size),
        nodata=0,
    ) as dataset:
        dataset.write(array, 1)


def _code(*, is_forested: bool) -> int:
    return next(int(entry["raster_code"]) for entry in final_encoded_codes() if bool(entry["is_forested"]) is is_forested)


def test_forest_acres_count_only_forested_pixels_inside_state_boundary(tmp_path: Path) -> None:
    forest, other = _code(is_forested=True), _code(is_forested=False)
    path = tmp_path / "DE_Final_Encoded.tif"
    _write_raster(path, np.array([[forest, forest], [other, forest]], dtype=np.uint8))
    boundaries = gpd.GeoDataFrame({"STUSPS": ["DE"]}, geometry=[box(0, 0, 30, 60)], crs="EPSG:5070")

    got_path = write_state_forest_acres_csv([path], boundaries, tmp_path / "acres.csv")

    expected = [
        ["state", "forest_pixels", "forest_acres"],
        ["DE", "1", str(round(900 / SQUARE_METERS_PER_ACRE, 1))],
        ["TOTAL", "1", str(round(900 / SQUARE_METERS_PER_ACRE, 1))],
    ]
    with got_path.open(newline="") as handle:
        got = list(csv.reader(handle))
    assert expected == got


@pytest.mark.parametrize("case", ["missing_state", "geographic_crs"])
def test_forest_acres_reject_invalid_inputs(tmp_path: Path, case: str) -> None:
    path = tmp_path / "DE_Final_Encoded.tif"
    _write_raster(path, np.ones((2, 2), dtype=np.uint8), crs="EPSG:4269" if case == "geographic_crs" else "EPSG:5070")
    boundaries = gpd.GeoDataFrame(
        {"STUSPS": ["MD" if case == "missing_state" else "DE"]}, geometry=[box(0, 0, 60, 60)], crs="EPSG:5070"
    )

    with pytest.raises(ValueError, match="state boundaries|projected"):
        write_state_forest_acres_csv([path], boundaries, tmp_path / "acres.csv")

    assert not (tmp_path / "acres.csv").exists()
