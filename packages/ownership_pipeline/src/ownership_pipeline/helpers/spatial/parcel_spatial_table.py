from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from ...logging import LogDefinitions, PACKAGE_NAME, StructuredLogger, dataframe_metrics
from .spatial_utils import TARGET_CRS, ensure_crs, unique_columns


PARCEL_ID_COL = "PRCLDMPID"
JOIN_INDEX_COL = "JOIN_INDEX"
GEOMETRY_COL = "geometry"
AREA_COL = "PARCEL_AREA"
CENTROID_COL = "Centroid"
LATITUDE_COL = "Centroid_Y"
LONGITUDE_COL = "Centroid_X"


def read_parcels(
    gdb_path: str | Path,
    *,
    layer_candidates: tuple[str, ...] = ("parcels", "Parcels"),
    parcel_id_col: str = PARCEL_ID_COL,
    keep_columns: tuple[str, ...] | list[str] | None = None,
    rows: slice | int | None = None,
    skip_ranges: list[tuple[int, int]] | None = None,
) -> gpd.GeoDataFrame:
    last_error: Exception | None = None
    resolved_gdb_path = str(gdb_path)
    resolved_columns = unique_columns(keep_columns, parcel_id_col)
    for layer_name in layer_candidates:
        try:
            if skip_ranges:
                feature_count = int(pyogrio.read_info(resolved_gdb_path, layer=layer_name)["features"])
                return _read_parcels_with_skip_ranges(
                    resolved_gdb_path,
                    layer_name=layer_name,
                    resolved_columns=resolved_columns,
                    rows=rows,
                    skip_ranges=skip_ranges,
                    feature_count=feature_count,
                )
            table = gpd.read_file(
                resolved_gdb_path,
                layer=layer_name,
                engine="pyogrio",
                columns=resolved_columns,
                rows=rows,
            )
            table.attrs["metadata"] = {
                "gdb_path": resolved_gdb_path,
                "layer_name": layer_name,
            }
            return table
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Unable to read parcel layer from {resolved_gdb_path}") from last_error


def parcel_feature_count(
    gdb_path: str | Path,
    *,
    layer_candidates: tuple[str, ...] = ("parcels", "Parcels"),
) -> int:
    last_error: Exception | None = None
    resolved_gdb_path = str(gdb_path)
    for layer_name in layer_candidates:
        try:
            return int(pyogrio.read_info(resolved_gdb_path, layer=layer_name)["features"])
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Unable to inspect parcel layer from {resolved_gdb_path}") from last_error


def read_parcel_id_order(
    gdb_path: str | Path,
    *,
    layer_candidates: tuple[str, ...] = ("parcels", "Parcels"),
    parcel_id_col: str = PARCEL_ID_COL,
    skip_ranges: list[tuple[int, int]] | None = None,
) -> pd.Index:
    last_error: Exception | None = None
    resolved_gdb_path = str(gdb_path)
    for layer_name in layer_candidates:
        try:
            if skip_ranges:
                feature_count = int(pyogrio.read_info(resolved_gdb_path, layer=layer_name)["features"])
                ids = _read_parcel_ids_with_skip_ranges(
                    resolved_gdb_path,
                    layer_name=layer_name,
                    parcel_id_col=parcel_id_col,
                    feature_count=feature_count,
                    skip_ranges=skip_ranges,
                )
                return pd.Index(ids)
            table = pyogrio.read_dataframe(
                resolved_gdb_path,
                layer=layer_name,
                columns=[parcel_id_col],
                read_geometry=False,
            )
            ids = table[parcel_id_col].dropna().astype(str).drop_duplicates(keep="first")
            return pd.Index(ids)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Unable to read parcel IDs from {resolved_gdb_path}") from last_error


def preprocess_parcels_from_gdb(
    gdb_path: str | Path,
    *,
    keep_columns: tuple[str, ...] | list[str] | None = None,
    rows: slice | int | None = None,
    skip_ranges: list[tuple[int, int]] | None = None,
    parcel_id_col: str = PARCEL_ID_COL,
    geometry_col: str = GEOMETRY_COL,
    join_index_col: str = JOIN_INDEX_COL,
    area_col: str = AREA_COL,
    centroid_col: str = CENTROID_COL,
    latitude_col: str = LATITUDE_COL,
    longitude_col: str = LONGITUDE_COL,
    join_index_start: int = 0,
    logger: StructuredLogger | None = None,
) -> gpd.GeoDataFrame:
    loaded = read_parcels(
        gdb_path,
        parcel_id_col=parcel_id_col,
        keep_columns=keep_columns,
        rows=rows,
        skip_ranges=skip_ranges,
    )
    cleaned = clean_parcels(
        loaded,
        keep_columns=keep_columns,
        parcel_id_col=parcel_id_col,
        geometry_col=geometry_col,
    )
    duplicate_rows_dropped = len(loaded) - len(cleaned)
    if logger is not None and duplicate_rows_dropped > 0:
        duplicate_ids = (
            loaded.loc[loaded[parcel_id_col].duplicated(keep=False), parcel_id_col]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .head(25)
            .tolist()
        )
        logger.emit(
            LogDefinitions.PARCEL_DUPLICATES_DROPPED,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "dropped_row_count": duplicate_rows_dropped,
                "sample_prcldmpids": duplicate_ids,
            },
        )
    final = calculate_parcel_metrics(
        assign_join_index(
            cleaned,
            join_index_col=join_index_col,
            start_index=join_index_start,
        ),
        geometry_col=geometry_col,
        area_col=area_col,
        centroid_col=centroid_col,
        latitude_col=latitude_col,
        longitude_col=longitude_col,
    )
    if logger is not None:
        metrics = dataframe_metrics(final, id_col=parcel_id_col)
        for name, value in metrics.items():
            logger.metric(
                "preprocessing",
                name,
                value,
                source_package=PACKAGE_NAME,
                details={"dataset": "parcels"},
            )
    return final


def strip_parcels(
    parcel_table: gpd.GeoDataFrame,
    *,
    keep_columns: tuple[str, ...] | list[str] | None = None,
    parcel_id_col: str = PARCEL_ID_COL,
    geometry_col: str = GEOMETRY_COL,
) -> gpd.GeoDataFrame:
    resolved_columns = (
        unique_columns(keep_columns, parcel_id_col, geometry_col)
        if keep_columns is not None
        else [parcel_id_col, geometry_col]
    )
    missing = [column for column in resolved_columns if column not in parcel_table.columns]
    if missing:
        raise KeyError(f"Missing columns: {missing}")
    return _copy_table(parcel_table.loc[:, resolved_columns].copy(), crs=parcel_table.crs)


def remove_duplicate_parcels(
    parcel_table: gpd.GeoDataFrame,
    *,
    parcel_id_col: str = PARCEL_ID_COL,
) -> gpd.GeoDataFrame:
    return _copy_table(parcel_table.drop_duplicates(subset=[parcel_id_col], keep="first").copy(), crs=parcel_table.crs)


def clean_parcels(
    parcel_table: gpd.GeoDataFrame,
    *,
    keep_columns: tuple[str, ...] | list[str] | None = None,
    parcel_id_col: str = PARCEL_ID_COL,
    geometry_col: str = GEOMETRY_COL,
) -> gpd.GeoDataFrame:
    return remove_duplicate_parcels(
        strip_parcels(
            parcel_table,
            keep_columns=keep_columns,
            parcel_id_col=parcel_id_col,
            geometry_col=geometry_col,
        ),
        parcel_id_col=parcel_id_col,
    )


def assign_join_index(
    parcel_table: gpd.GeoDataFrame,
    *,
    join_index_col: str = JOIN_INDEX_COL,
    start_index: int = 0,
    output_crs: str = TARGET_CRS,
) -> gpd.GeoDataFrame:
    table = ensure_crs(parcel_table, output_crs).copy()
    table[join_index_col] = range(start_index, start_index + len(table))
    return _copy_table(table, crs=table.crs)


def calculate_parcel_metrics(
    parcel_table: gpd.GeoDataFrame,
    *,
    geometry_col: str = GEOMETRY_COL,
    area_col: str = AREA_COL,
    centroid_col: str = CENTROID_COL,
    latitude_col: str = LATITUDE_COL,
    longitude_col: str = LONGITUDE_COL,
    output_crs: str = TARGET_CRS,
    projected_crs: str = "EPSG:5070",
) -> gpd.GeoDataFrame:
    table = ensure_crs(parcel_table, output_crs).copy()
    projected_geometry = parcel_table[geometry_col].to_crs(projected_crs)
    projected_centroids = projected_geometry.centroid
    centroids = gpd.GeoSeries(projected_centroids, crs=projected_crs).to_crs(output_crs)
    table[area_col] = projected_geometry.area / 4046.8564224
    table[centroid_col] = centroids.values
    table[longitude_col] = centroids.x
    table[latitude_col] = centroids.y
    result = _copy_table(table, crs=table.crs)
    result.attrs["metadata"] = {
        **parcel_table.attrs.get("metadata", {}),
        "area_crs": projected_crs,
        "output_crs": output_crs,
        "centroid_crs": projected_crs,
    }
    return result


def _copy_table(table: gpd.GeoDataFrame, *, crs) -> gpd.GeoDataFrame:
    result = gpd.GeoDataFrame(table, geometry=GEOMETRY_COL, crs=crs)
    result.attrs = dict(getattr(table, "attrs", {}))
    return result


def _read_parcels_with_skip_ranges(
    gdb_path: str,
    *,
    layer_name: str,
    resolved_columns: list[str],
    rows: slice | int | None,
    skip_ranges: list[tuple[int, int]],
    feature_count: int,
) -> gpd.GeoDataFrame:
    start = 0 if rows is None or isinstance(rows, int) else rows.start or 0
    stop = feature_count if rows is None else (rows if isinstance(rows, int) else rows.stop)
    chunks = [
        gpd.read_file(gdb_path, layer=layer_name, engine="pyogrio", columns=resolved_columns, rows=slice(slice_start, slice_stop))
        for slice_start, slice_stop in _slice_around_skip_ranges(start, stop, skip_ranges)
    ]
    if not chunks:
        return gpd.GeoDataFrame(columns=unique_columns(resolved_columns, GEOMETRY_COL), geometry=GEOMETRY_COL)
    crs = getattr(chunks[0], "crs", None)
    table = gpd.GeoDataFrame(pd.concat(chunks, ignore_index=True), geometry=GEOMETRY_COL, crs=crs)
    table.attrs["metadata"] = {"gdb_path": gdb_path, "layer_name": layer_name}
    return table


def _read_parcel_ids_with_skip_ranges(
    gdb_path: str,
    *,
    layer_name: str,
    parcel_id_col: str,
    feature_count: int,
    skip_ranges: list[tuple[int, int]],
) -> pd.Series:
    chunks = [
        pyogrio.read_dataframe(
            gdb_path,
            layer=layer_name,
            columns=[parcel_id_col],
            rows=slice(slice_start, slice_stop),
            read_geometry=False,
        )
        for slice_start, slice_stop in _slice_around_skip_ranges(0, feature_count, skip_ranges)
    ]
    if not chunks:
        return pd.Series(dtype=object)
    return pd.concat(chunks, ignore_index=True)[parcel_id_col].dropna().astype(str).drop_duplicates(keep="first")


def _slice_around_skip_ranges(start: int, stop: int, skip_ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    slices: list[tuple[int, int]] = []
    cursor = start
    for skip_start, skip_stop in skip_ranges:
        if skip_stop <= cursor or skip_start >= stop:
            continue
        if cursor < skip_start:
            slices.append((cursor, min(skip_start, stop)))
        cursor = max(cursor, skip_stop)
    if cursor < stop:
        slices.append((cursor, stop))
    return slices
