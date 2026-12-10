from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize


def rasterize_like(
    reference_raster_path: str | Path,
    vector_data,
    measurement: str,
    *,
    fill_value: int | float = 0,
    dtype: str | np.dtype | None = None,
    all_touched: bool = False,
) -> np.ndarray:
    if measurement not in vector_data.columns:
        raise KeyError(f"Missing measurement column: {measurement}")

    with rasterio.open(reference_raster_path) as raster:
        projected = vector_data if vector_data.crs == raster.crs else vector_data.to_crs(raster.crs)
        target_dtype = np.dtype(dtype or raster.dtypes[0])
        shapes = tuple(
            (geometry, value)
            for geometry, value in zip(projected.geometry, projected[measurement], strict=False)
            if geometry is not None and not geometry.is_empty and value is not None
        )
        if not shapes:
            return np.full((raster.height, raster.width), fill_value, dtype=target_dtype)
        return rasterize(
            shapes=shapes,
            out_shape=(raster.height, raster.width),
            transform=raster.transform,
            fill=fill_value,
            dtype=target_dtype,
            all_touched=all_touched,
        )


def write_aligned_raster(
    reference_raster_path: str | Path,
    array: np.ndarray,
    output_path: str | Path,
    *,
    dtype: str | np.dtype | None = None,
    nodata_value: int | float | None = None,
    compress: str = "zstd",
    tiled: bool = True,
) -> Path:
    with rasterio.open(reference_raster_path) as raster:
        if array.shape != (raster.height, raster.width):
            raise ValueError(
                f"Array shape {array.shape} does not match raster grid {(raster.height, raster.width)}"
            )
        target_dtype = np.dtype(dtype or array.dtype or raster.dtypes[0])
        profile = raster.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            height=raster.height,
            width=raster.width,
            crs=raster.crs,
            transform=raster.transform,
            dtype=target_dtype.name,
            nodata=raster.nodata if nodata_value is None else nodata_value,
            compress=compress,
            tiled=tiled,
        )
    if not tiled or array.shape[1] < 16 or array.shape[0] < 16:
        profile["tiled"] = False
        profile.pop("blockxsize", None)
        profile.pop("blockysize", None)
    destination_path = Path(output_path)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(destination_path, "w", **profile) as destination:
        destination.write(np.asarray(array, dtype=target_dtype), 1)
    return destination_path
