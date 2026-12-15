from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from .log_events import LogDefinitions, MetricNames, PACKAGE_NAME, StructuredLogger
from ownership_shared.schemas.parcel_columns import GEOMETRY_COL, PARCEL_ID_COL
from .helpers.geometry import unique_columns
from .helpers.ranges import slice_around_skip_ranges

DEFAULT_POINT_COLUMNS = (
    "OWN1", "OWN2", "MCAREOFNAM", "MHSNUMB", "MPREDIR", "MSTNAME", "MMODE",
    "MUNITPRFX", "MUNITNUM", "MCITY", "MSTATE", "MZIP", "MZIP4",
)


def read_points(
    gdb_path: str | Path,
    *,
    layer_candidates: tuple[str, ...] = ("Propertypoints", "PropertyPoints", "propertypoints"),
    parcel_id_col: str = PARCEL_ID_COL,
    keep_columns: tuple[str, ...] | list[str] | None = None,
    rows: slice | int | None = None,
    include_geometry: bool = True,
    skip_ranges: list[tuple[int, int]] | None = None,
    logger: StructuredLogger | None = None,
) -> gpd.GeoDataFrame | pd.DataFrame:
    """Read property points, stepping around pre-scanned unreadable rows (see skip_ranges.find_gdb_skip_ranges)."""
    last_error: Exception | None = None
    resolved_columns = unique_columns(keep_columns, parcel_id_col, *([GEOMETRY_COL] if include_geometry else []))
    for layer_name in layer_candidates:
        try:
            if skip_ranges:
                return _read_points_around_skip_ranges(
                    gdb_path,
                    layer_name=layer_name,
                    resolved_columns=resolved_columns,
                    include_geometry=include_geometry,
                    skip_ranges=skip_ranges,
                    rows=rows,
                    logger=logger,
                )
            return gpd.read_file(
                str(gdb_path),
                layer=layer_name,
                engine="pyogrio",
                columns=resolved_columns,
                rows=rows,
                ignore_geometry=not include_geometry,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    if logger is not None:
        logger.emit(
            LogDefinitions.PROPERTY_POINTS_LOAD_FAILED,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "source_path": str(gdb_path),
                "layer_candidates": layer_candidates,
                "last_error_type": type(last_error).__name__ if last_error is not None else None,
            },
        )
        logger.flush()
    raise RuntimeError(f"Unable to read property-point layer from {gdb_path}") from last_error


def clean_points(
    points_table: pd.DataFrame,
    *,
    keep_columns: tuple[str, ...] | list[str] | None = None,
    parcel_id_col: str = PARCEL_ID_COL,
    logger: StructuredLogger | None = None,
) -> pd.DataFrame:
    resolved_columns = (
        unique_columns(keep_columns, parcel_id_col, *DEFAULT_POINT_COLUMNS)
        if keep_columns is not None
        else [parcel_id_col, *DEFAULT_POINT_COLUMNS]
    )
    missing = [column for column in resolved_columns if column not in points_table.columns]
    if missing:
        if logger is not None:
            logger.emit(
                LogDefinitions.PROPERTY_POINTS_MISSING_COLUMNS,
                stage_name="preprocessing",
                source_package=PACKAGE_NAME,
                details={
                    "missing_columns": missing,
                    "available_columns": list(points_table.columns),
                },
            )
            logger.flush()
        raise KeyError(f"Missing columns: {missing}")
    stripped = points_table.loc[:, resolved_columns]
    deduped = stripped.drop_duplicates(subset=[parcel_id_col], keep="first")
    duplicate_rows_dropped = len(stripped) - len(deduped)
    if logger is not None and duplicate_rows_dropped > 0:
        duplicate_ids = (
            stripped.loc[stripped[parcel_id_col].duplicated(keep=False), parcel_id_col]
            .dropna()
            .astype(str)
            .drop_duplicates()
            .head(25)
            .tolist()
        )
        logger.emit(
            LogDefinitions.POINT_DUPLICATES_DROPPED,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "dropped_row_count": duplicate_rows_dropped,
                "sample_prcldmpids": duplicate_ids,
            },
        )
    deduped.attrs = dict(getattr(points_table, "attrs", {}))
    return deduped


def apply_points_to_parcels(
    parcel_table: gpd.GeoDataFrame,
    points_table: pd.DataFrame,
    *,
    parcel_id_col: str = PARCEL_ID_COL,
    geometry_col: str = GEOMETRY_COL,
    logger: StructuredLogger | None = None,
) -> gpd.GeoDataFrame:
    points_frame = points_table.drop(columns=[geometry_col], errors="ignore")
    merged = parcel_table.merge(points_frame, on=parcel_id_col, how="left")
    if logger is not None:
        joined_columns = [column for column in points_frame.columns if column != parcel_id_col]
        matched_mask = merged[joined_columns].notna().any(axis=1) if joined_columns else None
        matched_row_count = int(matched_mask.sum()) if matched_mask is not None else 0
        missing_row_count = int(len(merged) - matched_row_count)
        missing_ids = (
            merged.loc[~matched_mask, parcel_id_col].dropna().astype(str).head(25).tolist()
            if matched_mask is not None
            else merged[parcel_id_col].dropna().astype(str).head(25).tolist()
        )
        logger.metric(
            "preprocessing",
            MetricNames.MATCHED_ROW_COUNT,
            matched_row_count,
            source_package=PACKAGE_NAME,
            details={"dataset": "points"},
        )
        logger.metric(
            "preprocessing",
            MetricNames.UNRESOLVED_ROW_COUNT,
            missing_row_count,
            source_package=PACKAGE_NAME,
            details={"dataset": "points"},
        )
        if missing_row_count > 0:
            logger.emit(
                LogDefinitions.POINT_JOIN_INCOMPLETE,
                stage_name="preprocessing",
                source_package=PACKAGE_NAME,
                details={
                    "missing_row_count": missing_row_count,
                    "sample_prcldmpids": missing_ids,
                },
            )
    result = gpd.GeoDataFrame(merged, geometry=geometry_col, crs=parcel_table.crs)
    result.attrs = dict(parcel_table.attrs)
    return result


def _read_points_around_skip_ranges(
    gdb_path: str | Path,
    *,
    layer_name: str,
    resolved_columns: list[str],
    include_geometry: bool,
    skip_ranges: list[tuple[int, int]],
    rows: slice | int | None,
    logger: StructuredLogger | None,
) -> gpd.GeoDataFrame | pd.DataFrame:
    feature_count = int(pyogrio.read_info(str(gdb_path), layer=layer_name)["features"])
    start = 0 if rows is None or isinstance(rows, int) else rows.start or 0
    stop = feature_count if rows is None else (rows if isinstance(rows, int) else rows.stop)
    frames = [
        gpd.read_file(
            str(gdb_path),
            layer=layer_name,
            engine="pyogrio",
            columns=resolved_columns,
            rows=slice(slice_start, slice_stop),
            ignore_geometry=not include_geometry,
        )
        for slice_start, slice_stop in slice_around_skip_ranges(start, stop, skip_ranges)
    ]
    in_window = [(max(start, skip_start), min(stop, skip_stop)) for skip_start, skip_stop in skip_ranges if skip_stop > start and skip_start < stop]
    if frames:
        combined = pd.concat(frames, ignore_index=True)
        result = gpd.GeoDataFrame(combined, geometry=GEOMETRY_COL, crs=frames[0].crs) if include_geometry else combined
    elif include_geometry:
        result = gpd.GeoDataFrame(columns=resolved_columns, geometry=GEOMETRY_COL)
    else:
        result = pd.DataFrame(columns=resolved_columns)
    _log_skipped_points(logger, layer_name, in_window)
    return result


def _log_skipped_points(logger: StructuredLogger | None, layer_name: str, skipped_ranges: list[tuple[int, int]]) -> None:
    skipped_row_count = sum(stop - start for start, stop in skipped_ranges)
    if logger is None or skipped_row_count <= 0:
        return
    logger.metric(
        "preprocessing",
        MetricNames.FALLBACK_ROW_COUNT,
        skipped_row_count,
        source_package=PACKAGE_NAME,
        details={"dataset": "points", "layer_name": layer_name},
    )
    logger.emit(
        LogDefinitions.PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={
            "layer_name": layer_name,
            "skipped_row_count": skipped_row_count,
            "sample_skipped_ranges": [list(pair) for pair in skipped_ranges[:25]],
        },
    )
