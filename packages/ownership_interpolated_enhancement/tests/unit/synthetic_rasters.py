"""Synthetic collapsed-class rasters shared by the validation-stage tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin


TRANSFORM = from_origin(1000.0, 9000.0, 30.0, 30.0)


def write_class_raster(path: Path, array: np.ndarray, transform=TRANSFORM) -> Path:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype="uint8",
        crs="EPSG:5070",
        transform=transform,
        nodata=0,
        compress="zstd",
    ) as destination:
        destination.write(array.astype(np.uint8), 1)
    return path


def forest_array() -> np.ndarray:
    """200x200 mix: all six owner classes, unknown 7/8 gaps, non-forest, water, and nodata edges."""
    array = np.ones((200, 200), dtype=np.uint8)
    array[:, 70:140] = 3
    array[:, 140:] = 4
    array[:60, :60] = 2
    array[120:140, 0:40] = 5
    array[180:200, 0:40] = 6
    array[90:96, 20:180] = 7
    array[150:170, 50:80] = 8
    array[10:30, 100:130] = 9
    array[170:190, 150:190] = 10
    array[:, 0] = 0
    array[0, :] = 0
    return array


def read_array(path: Path) -> np.ndarray:
    with rasterio.open(path) as dataset:
        return dataset.read(1)
