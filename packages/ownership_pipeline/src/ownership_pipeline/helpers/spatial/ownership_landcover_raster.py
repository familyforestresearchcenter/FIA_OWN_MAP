from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.windows import bounds as window_bounds
from rasterio.windows import transform as window_transform

from ...dataset import OwnershipDataset
from ownership_shared.encodings import final_encoded_codes, landcover_codes, ownership_codes
from ownership_shared.schemas.government_flag import FEDERAL_FLAG, GOV_FLAG_COL, LOCAL_FLAG, STATE_FLAG
from .parcel_raster_artifacts import remap_join_index_to_owncd_raster

PAD_OVERLAY_CODES = {FEDERAL_FLAG: 26, STATE_FLAG: 13, LOCAL_FLAG: 23}
TRIBAL_OVERLAY_CODE = 44


@lru_cache(maxsize=1)
def _final_encoding_lut() -> tuple[np.ndarray, int]:
    valid_ownership_codes = sorted(ownership_codes())
    valid_landcover_codes = sorted(landcover_codes())
    ownership_offset = -min(valid_ownership_codes)
    lut = np.zeros(
        (max(valid_ownership_codes) + ownership_offset + 1, max(valid_landcover_codes) + 1),
        dtype=np.uint8,
    )
    for entry in final_encoded_codes():
        owncd = int(entry["ownership_code"])
        raster_code = int(entry["raster_code"])
        for landcover_code in entry["landcover_codes"]:
            lut[owncd + ownership_offset, int(landcover_code)] = raster_code
    return lut, ownership_offset


def build_encoded_ownership_landcover_raster(
    dataset: OwnershipDataset,
    *,
    join_index_raster_path: str | Path,
    landcover_raster_path: str | Path,
    pad_path: str | Path,
    tribal_path: str | Path,
    owncd_raster_path: str | Path,
    encoded_raster_path: str | Path,
) -> Path:
    remap_join_index_to_owncd_raster(dataset, join_index_raster_path, owncd_raster_path)
    apply_raster_source_overlays(
        owncd_raster_path,
        pad_path=pad_path,
        tribal_path=tribal_path,
        output_path=owncd_raster_path,
    )
    return encode_ownership_landcover_raster(
        owncd_raster_path,
        landcover_raster_path=landcover_raster_path,
        output_path=encoded_raster_path,
    )


def apply_raster_source_overlays(
    owncd_raster_path: str | Path,
    *,
    pad_path: str | Path,
    tribal_path: str | Path,
    output_path: str | Path,
    gap_owncd: int = -98,
    unresolved_owncd: int = -99,
    compress: str = "zstd",
    tiled: bool = True,
) -> Path:
    source_path = Path(owncd_raster_path)
    output_path = Path(output_path)
    inplace_output = source_path.resolve() == output_path.resolve()
    working_output_path = output_path.with_suffix(f"{output_path.suffix}.tmp") if inplace_output else output_path
    working_output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(source_path) as source:
        pad_table = _read_overlay_table(pad_path, source.crs, GOV_FLAG_COL, PAD_OVERLAY_CODES)
        tribal_table = _read_overlay_table(tribal_path, source.crs, "Name", force_value=TRIBAL_OVERLAY_CODE)
        profile = source.profile.copy()
        profile.update(driver="GTiff", count=1, dtype=source.dtypes[0], nodata=gap_owncd, tiled=tiled, compress=compress)
        if not tiled or source.width < 16 or source.height < 16:
            profile["tiled"] = False
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)

        with rasterio.open(working_output_path, "w", **profile) as destination:
            for _, window in source.block_windows(1):
                owncd_block = source.read(1, window=window)
                # Legacy Last_Overlay filled every unresolved pixel (no parcel or no owner data), not only no-parcel gaps.
                gap_mask = (owncd_block == gap_owncd) | (owncd_block == unresolved_owncd)
                if not gap_mask.any():
                    destination.write(owncd_block, 1, window=window)
                    continue

                transform = window_transform(window, source.transform)
                bounds = window_bounds(window, source.transform)
                padded = _rasterize_overlay_window(pad_table, bounds, transform, owncd_block.shape)
                tribal = _rasterize_overlay_window(tribal_table, bounds, transform, owncd_block.shape)

                updated = owncd_block.copy()
                updated[gap_mask & (padded > 0)] = padded[gap_mask & (padded > 0)]
                updated[gap_mask & (tribal == TRIBAL_OVERLAY_CODE)] = TRIBAL_OVERLAY_CODE
                destination.write(updated, 1, window=window)

    if inplace_output:
        working_output_path.replace(output_path)
    return output_path


def encode_ownership_landcover_raster(
    owncd_raster_path: str | Path,
    *,
    landcover_raster_path: str | Path,
    output_path: str | Path,
    compress: str = "zstd",
    tiled: bool = True,
    background_code: int = 0,
) -> Path:
    lut, ownership_offset = _final_encoding_lut()
    valid_owncd = ownership_codes()
    valid_landcover = set(landcover_codes())
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with rasterio.open(owncd_raster_path) as owncd_raster, rasterio.open(landcover_raster_path) as landcover_raster:
        if owncd_raster.width != landcover_raster.width or owncd_raster.height != landcover_raster.height:
            raise ValueError("OWNCD raster and landcover raster must have the same shape.")
        if owncd_raster.transform != landcover_raster.transform:
            raise ValueError("OWNCD raster and landcover raster must share the same transform.")

        profile = owncd_raster.profile.copy()
        profile.update(driver="GTiff", count=1, dtype="uint8", nodata=background_code, tiled=tiled, compress=compress)
        if not tiled or owncd_raster.width < 16 or owncd_raster.height < 16:
            profile["tiled"] = False
            profile.pop("blockxsize", None)
            profile.pop("blockysize", None)

        with rasterio.open(output_path, "w", **profile) as destination:
            for _, window in owncd_raster.block_windows(1):
                owncd_block = owncd_raster.read(1, window=window)
                landcover_block = landcover_raster.read(1, window=window)
                encoded_block = np.full(owncd_block.shape, background_code, dtype=np.uint8)

                valid_landcover_mask = np.ones(landcover_block.shape, dtype=bool)
                if landcover_raster.nodata is not None:
                    valid_landcover_mask &= landcover_block != landcover_raster.nodata

                if valid_landcover_mask.any():
                    unexpected_owncd = []
                    for code in np.unique(owncd_block[valid_landcover_mask]):
                        code = int(code)
                        if code not in valid_owncd and code not in unexpected_owncd:
                            unexpected_owncd.append(code)

                    unexpected_landcover = []
                    for code in np.unique(landcover_block[valid_landcover_mask]):
                        code = int(code)
                        if code not in valid_landcover and code not in unexpected_landcover:
                            unexpected_landcover.append(code)
                    if unexpected_owncd:
                        unexpected_owncd.sort()
                        raise ValueError(f"Encountered unexpected ownership codes: {unexpected_owncd}")
                    if unexpected_landcover:
                        unexpected_landcover.sort()
                        raise ValueError(f"Encountered unexpected landcover codes: {unexpected_landcover}")

                    encoded_block[valid_landcover_mask] = lut[
                        owncd_block[valid_landcover_mask].astype(np.int16) + ownership_offset,
                        landcover_block[valid_landcover_mask].astype(np.int16),
                    ]

                destination.write(encoded_block, 1, window=window)

    return output_path


def assert_encoded_ownership_landcover_raster_contract(
    raster_path: str | Path,
    *,
    expected_nodata: int = 0,
    expected_dtype: str = "uint8",
) -> None:
    valid_codes = {0}
    for entry in final_encoded_codes():
        valid_codes.add(int(entry["raster_code"]))
    with rasterio.open(raster_path) as source:
        if source.count != 1:
            raise ValueError(f"Encoded ownership-landcover raster must have exactly one band. Found {source.count}.")
        if source.dtypes[0] != expected_dtype:
            raise ValueError(
                "Encoded ownership-landcover raster dtype does not match contract: "
                f"expected={expected_dtype} actual={source.dtypes[0]}"
            )
        if source.nodata != expected_nodata:
            raise ValueError(
                "Encoded ownership-landcover raster nodata does not match contract: "
                f"expected={expected_nodata} actual={source.nodata}"
            )
        values = np.unique(source.read(1))
        unexpected = []
        for value in values:
            value = int(value)
            if value not in valid_codes:
                unexpected.append(value)
        if unexpected:
            unexpected.sort()
            raise ValueError(f"Encoded ownership-landcover raster contains unexpected values: {unexpected}")


def _read_overlay_table(
    path: str | Path,
    target_crs,
    source_col: str,
    code_map: dict[int, int] | None = None,
    *,
    force_value: int | None = None,
) -> gpd.GeoDataFrame:
    table = gpd.read_file(str(path), engine="pyogrio", columns=[source_col, "geometry"])
    if table.crs != target_crs:
        table = table.to_crs(target_crs)
    if force_value is not None:
        table["overlay_code"] = force_value
    else:
        if code_map is None:
            raise ValueError("code_map is required when force_value is not set.")
        table = table.loc[table[source_col].isin(code_map)].copy()
        table["overlay_code"] = table[source_col].map(code_map).astype("int16")
    return table[["overlay_code", "geometry"]].copy()


def _rasterize_overlay_window(
    table: gpd.GeoDataFrame,
    bounds: tuple[float, float, float, float],
    transform,
    shape: tuple[int, int],
) -> np.ndarray:
    if table.empty:
        return np.zeros(shape, dtype=np.int16)
    candidates = table.iloc[list(table.sindex.intersection(bounds))] if table.sindex is not None else table
    if candidates.empty:
        return np.zeros(shape, dtype=np.int16)
    shapes = tuple(
        (geometry, int(code))
        for geometry, code in zip(candidates.geometry, candidates["overlay_code"], strict=False)
        if geometry is not None and not geometry.is_empty
    )
    if not shapes:
        return np.zeros(shape, dtype=np.int16)
    return rasterize(shapes, out_shape=shape, transform=transform, fill=0, dtype="int16")
