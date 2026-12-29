from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import rasterio


@dataclass(frozen=True, slots=True)
class RasterGridMetadata:
    crs: object
    transform: object
    width: int
    height: int
    dtype: str
    nodata_value: int | float | None
    bounds: tuple[float, float, float, float]
    x_resolution: float
    y_resolution: float

    def to_dict(self) -> dict[str, object]:
        return {
            "crs": self.crs,
            "transform": self.transform,
            "width": self.width,
            "height": self.height,
            "dtype": self.dtype,
            "nodata_value": self.nodata_value,
            "bounds": self.bounds,
            "x_resolution": self.x_resolution,
            "y_resolution": self.y_resolution,
        }


def read_raster_grid_metadata(reference_raster_path: str | Path) -> RasterGridMetadata:
    with rasterio.open(reference_raster_path) as raster:
        x_resolution, y_resolution = raster.res
        return RasterGridMetadata(
            crs=raster.crs,
            transform=raster.transform,
            width=int(raster.width),
            height=int(raster.height),
            dtype=str(raster.dtypes[0]),
            nodata_value=raster.nodata,
            bounds=tuple(raster.bounds),
            x_resolution=float(x_resolution),
            y_resolution=float(y_resolution),
        )
