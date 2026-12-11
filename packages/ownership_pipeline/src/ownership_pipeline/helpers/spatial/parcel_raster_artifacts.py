from math import ceil, floor
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import Window, from_bounds, transform as window_transform

from ...dataset import OwnershipDataset
from ownership_shared.schemas.parcel_columns import GEOMETRY_COL, JOIN_INDEX_COL


def rasterize_parcel_join_index(
    parcel_table,
    landcover_raster_path: str | Path,
    output_path: str | Path,
    *,
    state_boundary: gpd.GeoDataFrame | None = None,
    measurement_col: str | None = None,
    fill_value: int = -1,
    dtype: str | np.dtype = "int32",
    all_touched: bool = False,
    compress: str | None = None,
    tiled: bool = True,
) -> Path:
    resolved_measurement = measurement_col or JOIN_INDEX_COL
    if resolved_measurement not in parcel_table.columns:
        raise KeyError(f"Missing measurement column: {resolved_measurement}")

    with rasterio.open(landcover_raster_path) as landcover:
        projected = parcel_table if parcel_table.crs == landcover.crs else parcel_table.to_crs(landcover.crs)
        bounds = tuple(projected.total_bounds)
        if state_boundary is not None:
            if state_boundary.crs is None:
                raise ValueError("State boundary must declare a CRS.")
            if (
                state_boundary.empty
                or state_boundary.geometry.isna().any()
                or state_boundary.geometry.is_empty.any()
                or not state_boundary.geometry.is_valid.all()
                or not state_boundary.geometry.geom_type.isin(["Polygon", "MultiPolygon"]).all()
            ):
                raise ValueError("State boundary must contain nonempty, valid polygon geometries.")
            bounds = tuple(state_boundary.to_crs(landcover.crs).total_bounds)
        window = _aligned_window_for_bounds(
            bounds,
            landcover.transform,
            landcover.width,
            landcover.height,
            clip_to_reference=state_boundary is None,
        )
        out_shape = (int(window.height), int(window.width))
        transform = window_transform(window, landcover.transform)
        target_dtype = np.dtype(dtype)

        shapes = tuple(
            (geometry, int(value))
            for geometry, value in zip(projected.geometry, projected[resolved_measurement], strict=False)
            if geometry is not None and not geometry.is_empty and value is not None
        )
        if shapes:
            array = rasterize(
                shapes,
                out_shape=out_shape,
                transform=transform,
                fill=fill_value,
                dtype=target_dtype,
                all_touched=all_touched,
            )
        else:
            array = np.full(out_shape, fill_value, dtype=target_dtype)
        profile = landcover.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            height=out_shape[0],
            width=out_shape[1],
            crs=landcover.crs,
            transform=transform,
            dtype=target_dtype.name,
            nodata=fill_value,
            tiled=tiled,
        )
        if compress is None:
            profile.pop("compress", None)
        else:
            profile["compress"] = compress
        if not tiled or out_shape[1] < 16 or out_shape[0] < 16:
            profile["tiled"] = False
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)

        raster_path = Path(output_path)
        raster_path.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(raster_path, "w", **profile) as destination:
            destination.write(array, 1)
    return raster_path


def crop_landcover_to_join_index(
    landcover_path: str | Path,
    join_index_raster_path: str | Path,
    cropped_landcover_path: str | Path,
) -> None:
    with rasterio.open(landcover_path) as source, rasterio.open(join_index_raster_path) as like:
        if source.crs != like.crs or source.res != like.res:
            raise ValueError("Join-index and landcover rasters must share the same CRS and resolution.")
        candidate = from_bounds(*like.bounds, transform=source.transform)
        offsets = (candidate.col_off, candidate.row_off)
        if not np.allclose(offsets, np.round(offsets), rtol=0, atol=1e-6):
            raise ValueError("Join-index raster must align to the landcover pixel grid.")
        window = Window(round(candidate.col_off), round(candidate.row_off), like.width, like.height)
        outside_reference = (
            window.col_off < 0
            or window.row_off < 0
            or window.col_off + window.width > source.width
            or window.row_off + window.height > source.height
        )
        if outside_reference and source.nodata is None:
            raise ValueError("Landcover raster must declare nodata when the state grid extends beyond its extent.")
        profile = source.profile.copy()
        profile.update(
            driver="GTiff",
            count=1,
            height=like.height,
            width=like.width,
            transform=like.transform,
            crs=like.crs,
            dtype=source.dtypes[0],
            nodata=source.nodata,
            compress="zstd",
            tiled=True,
        )
        if like.width < 16 or like.height < 16:
            profile["tiled"] = False
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
        with rasterio.open(cropped_landcover_path, "w", **profile) as destination:
            destination.write(
                source.read(1, window=window, boundless=outside_reference, fill_value=source.nodata),
                1,
            )


def remap_join_index_to_owncd_raster(
    dataset: OwnershipDataset,
    join_index_raster_path: str | Path,
    output_path: str | Path,
    *,
    join_col: str = "JOIN_INDEX",
    owncd_col: str = "owncd",
    fill_value: int = -98,
    dtype: str | np.dtype = "int16",
    compress: str | None = None,
    tiled: bool = True,
) -> Path:
    if join_col not in dataset.table.columns:
        raise KeyError(f"Missing join index column: {join_col}")
    if owncd_col not in dataset.table.columns:
        raise KeyError(f"Missing ownership class column: {owncd_col}")

    join_ids = dataset.table[join_col].astype(int).to_numpy(copy=False)
    owncd_values = dataset.table[owncd_col].astype(int).to_numpy(copy=False)
    lut_size = int(join_ids.max()) + 1 if len(join_ids) > 0 else 0
    lut = np.full(max(lut_size, 1), fill_value, dtype=np.dtype(dtype))
    lut[join_ids] = owncd_values

    join_raster_path = Path(join_index_raster_path)
    owncd_raster_path = Path(output_path)
    owncd_raster_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(join_raster_path) as source:
        profile = source.profile.copy()
        target_dtype = np.dtype(dtype)
        profile.update(
            driver="GTiff",
            count=1,
            dtype=target_dtype.name,
            nodata=fill_value,
            tiled=tiled,
        )
        if compress is None:
            profile.pop("compress", None)
        else:
            profile["compress"] = compress
        if not tiled or source.width < 16 or source.height < 16:
            profile["tiled"] = False
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)
        with rasterio.open(owncd_raster_path, "w", **profile) as destination:
            for _, window in source.block_windows(1):
                join_index_block = source.read(1, window=window)
                remapped_block = np.full(join_index_block.shape, fill_value, dtype=target_dtype)
                valid_mask = np.ones(join_index_block.shape, dtype=bool)
                if source.nodata is not None:
                    valid_mask &= join_index_block != source.nodata
                valid_mask &= join_index_block >= 0
                valid_mask &= join_index_block < lut.size
                if valid_mask.any():
                    remapped_block[valid_mask] = lut[join_index_block[valid_mask]]
                destination.write(remapped_block, 1, window=window)
    return owncd_raster_path


def assert_join_index_raster_contract(
    raster_path: str | Path,
    *,
    expected_nodata: int = -1,
    expected_dtype: str = "int32",
) -> None:
    with rasterio.open(raster_path) as source:
        if source.count != 1:
            raise ValueError(f"Join-index raster must have exactly one band. Found {source.count}.")
        if source.dtypes[0] != expected_dtype:
            raise ValueError(
                f"Join-index raster dtype does not match contract: expected={expected_dtype} actual={source.dtypes[0]}"
            )
        if source.nodata != expected_nodata:
            raise ValueError(
                f"Join-index raster nodata does not match contract: expected={expected_nodata} actual={source.nodata}"
            )


def _aligned_window_for_bounds(
    bounds: tuple[float, float, float, float],
    transform,
    width: int,
    height: int,
    *,
    clip_to_reference: bool = True,
) -> Window:
    if not np.isfinite(bounds).all() or bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
        raise ValueError("Raster bounds must be finite and have positive width and height.")
    candidate = from_bounds(*bounds, transform=transform)
    col_off = floor(candidate.col_off)
    row_off = floor(candidate.row_off)
    col_stop = ceil(candidate.col_off + candidate.width)
    row_stop = ceil(candidate.row_off + candidate.height)
    if clip_to_reference:
        col_off = max(0, col_off)
        row_off = max(0, row_off)
        col_stop = min(width, col_stop)
        row_stop = min(height, row_stop)
    if col_stop <= col_off or row_stop <= row_off:
        raise ValueError("Raster bounds do not overlap the landcover raster.")
    return Window(col_off=col_off, row_off=row_off, width=col_stop - col_off, height=row_stop - row_off)
