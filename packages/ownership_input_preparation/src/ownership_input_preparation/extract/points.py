from pathlib import Path
import shutil
import subprocess
import tempfile

import geopandas as gpd
import pandas as pd
import pyogrio

from ..logging import LogDefinitions, MetricNames, PACKAGE_NAME, StructuredLogger
from ownership_shared.schemas.parcel_columns import GEOMETRY_COL, PARCEL_ID_COL
from ..helpers.geometry import unique_columns

DEFAULT_POINT_COLUMNS = (
    "OWN1", "OWN2", "MCAREOFNAM", "MHSNUMB", "MPREDIR", "MSTNAME", "MMODE",
    "MUNITPRFX", "MUNITNUM", "MCITY", "MSTATE", "MZIP", "MZIP4",
)
DEFAULT_CHUNKED_RECOVERY_FEATURE_THRESHOLD = 2_000_000
DEFAULT_RECOVERY_LOG_EVERY_N_CHUNKS = 10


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
    recovery_chunk_size: int = 100_000,
    chunked_recovery_feature_threshold: int | None = DEFAULT_CHUNKED_RECOVERY_FEATURE_THRESHOLD,
    recovery_log_every_n_chunks: int = DEFAULT_RECOVERY_LOG_EVERY_N_CHUNKS,
) -> gpd.GeoDataFrame:
    last_error: Exception | None = None
    resolved_columns = unique_columns(keep_columns, parcel_id_col, *([GEOMETRY_COL] if include_geometry else []))
    for layer_name in layer_candidates:
        source_feature_count: int | None = None
        try:
            if skip_ranges:
                source_feature_count = int(pyogrio.read_info(str(gdb_path), layer=layer_name)["features"])
                _log_points_read_started(
                    logger,
                    gdb_path=gdb_path,
                    layer_name=layer_name,
                    feature_count=source_feature_count,
                    chunk_size=recovery_chunk_size,
                    include_geometry=include_geometry,
                    mode="skip_ranges",
                )
                skipped = _read_points_with_skip_ranges(
                    gdb_path,
                    layer_name=layer_name,
                    resolved_columns=resolved_columns,
                    include_geometry=include_geometry,
                    skip_ranges=skip_ranges,
                    feature_count=source_feature_count,
                    rows=rows,
                    chunk_size=recovery_chunk_size,
                )
                _log_points_read_completed(
                    logger,
                    layer_name=layer_name,
                    row_count=len(skipped),
                    skipped_row_count=int(skipped.attrs.get("skipped_row_count", 0)),
                )
                _log_recovered_points(logger, gdb_path, layer_name, recovery_chunk_size, skipped)
                return skipped
            if rows is None and chunked_recovery_feature_threshold is not None:
                source_feature_count = int(pyogrio.read_info(str(gdb_path), layer=layer_name)["features"])
                if source_feature_count >= chunked_recovery_feature_threshold:
                    _log_points_read_started(
                        logger,
                        gdb_path=gdb_path,
                        layer_name=layer_name,
                        feature_count=source_feature_count,
                        chunk_size=recovery_chunk_size,
                        include_geometry=include_geometry,
                        mode="chunked_recovery",
                    )
                    recovered = _read_points_with_recovery(
                        gdb_path,
                        layer_name=layer_name,
                        resolved_columns=resolved_columns,
                        chunk_size=recovery_chunk_size,
                        include_geometry=include_geometry,
                        feature_count=source_feature_count,
                        logger=logger,
                        log_every_n_chunks=recovery_log_every_n_chunks,
                    )
                    if recovered is not None:
                        _log_points_read_completed(
                            logger,
                            layer_name=layer_name,
                            row_count=len(recovered),
                            skipped_row_count=int(recovered.attrs.get("skipped_row_count", 0)),
                        )
                        _log_recovered_points(logger, gdb_path, layer_name, recovery_chunk_size, recovered)
                        return recovered
            _log_points_read_started(
                logger,
                gdb_path=gdb_path,
                layer_name=layer_name,
                feature_count=source_feature_count,
                chunk_size=None,
                include_geometry=include_geometry,
                mode="direct",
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
            if rows is None:
                recovered = _read_points_with_ogr2ogr(
                    gdb_path,
                    layer_name=layer_name,
                    resolved_columns=resolved_columns,
                    include_geometry=include_geometry,
                )
                if recovered is None:
                    _log_points_read_started(
                        logger,
                        gdb_path=gdb_path,
                        layer_name=layer_name,
                        feature_count=source_feature_count,
                        chunk_size=recovery_chunk_size,
                        include_geometry=include_geometry,
                        mode="chunked_recovery_after_failure",
                    )
                    recovered = _read_points_with_recovery(
                        gdb_path,
                        layer_name=layer_name,
                        resolved_columns=resolved_columns,
                        chunk_size=recovery_chunk_size,
                        include_geometry=include_geometry,
                        feature_count=source_feature_count,
                        logger=logger,
                        log_every_n_chunks=recovery_log_every_n_chunks,
                    )
                if recovered is not None:
                    _log_points_read_completed(
                        logger,
                        layer_name=layer_name,
                        row_count=len(recovered),
                        skipped_row_count=int(recovered.attrs.get("skipped_row_count", 0)),
                    )
                    _log_recovered_points(logger, gdb_path, layer_name, recovery_chunk_size, recovered)
                    return recovered
    if logger is not None:
        logger.emit(
            LogDefinitions.PROPERTY_POINTS_LOAD_FAILED,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "gdb_path": str(gdb_path),
                "layer_candidates": layer_candidates,
                "last_error": str(last_error) if last_error is not None else None,
            },
        )
        logger.flush()
    raise RuntimeError(f"Unable to read property-point layer from {gdb_path}") from last_error


def point_feature_count(
    gdb_path: str | Path,
    *,
    layer_candidates: tuple[str, ...] = ("Propertypoints", "PropertyPoints", "propertypoints"),
) -> int:
    last_error: Exception | None = None
    for layer_name in layer_candidates:
        try:
            return int(pyogrio.read_info(str(gdb_path), layer=layer_name)["features"])
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise RuntimeError(f"Unable to inspect property-point layer from {gdb_path}") from last_error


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
    stripped = points_table.loc[:, resolved_columns].copy()
    deduped = stripped.drop_duplicates(subset=[parcel_id_col], keep="first").copy()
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


def _read_points_with_recovery(
    gdb_path: str | Path,
    *,
    layer_name: str,
    resolved_columns: list[str],
    chunk_size: int,
    include_geometry: bool,
    feature_count: int | None = None,
    logger: StructuredLogger | None = None,
    log_every_n_chunks: int = DEFAULT_RECOVERY_LOG_EVERY_N_CHUNKS,
) -> gpd.GeoDataFrame | pd.DataFrame | None:
    if feature_count is None:
        try:
            feature_count = int(pyogrio.read_info(gdb_path, layer=layer_name)["features"])
        except Exception:  # noqa: BLE001
            return None
    if feature_count <= 0:
        return None

    chunks: list[pd.DataFrame | gpd.GeoDataFrame] = []
    skipped_ranges: list[str] = []
    chunk_count = 0
    for start in range(0, feature_count, chunk_size):
        stop = min(feature_count, start + chunk_size)
        chunk_count += 1
        try:
            chunks.extend(
                _read_points_chunk(
                    gdb_path,
                    layer_name=layer_name,
                    resolved_columns=resolved_columns,
                    start=start,
                    stop=stop,
                    skipped_ranges=skipped_ranges,
                    include_geometry=include_geometry,
                    logger=logger,
                )
            )
            if logger is not None and (
                chunk_count == 1
                or chunk_count % max(1, log_every_n_chunks) == 0
                or stop >= feature_count
            ):
                logger.emit(
                    LogDefinitions.PROPERTY_POINTS_READ_PROGRESS,
                    stage_name="preprocessing",
                    source_package=PACKAGE_NAME,
                    details={
                        "layer_name": layer_name,
                        "chunk_start": start,
                        "chunk_stop": stop,
                        "chunk_size": chunk_size,
                        "completed_chunk_count": chunk_count,
                        "estimated_total_chunks": (feature_count + chunk_size - 1) // chunk_size,
                        "skipped_row_count": sum(_range_size(value) for value in skipped_ranges),
                    },
                )
                logger.flush()
        except Exception:  # noqa: BLE001
            return None

    if not chunks:
        return None
    combined = pd.concat(chunks, ignore_index=True)
    if include_geometry:
        recovered = gpd.GeoDataFrame(combined, geometry=GEOMETRY_COL, crs=chunks[0].crs)
    else:
        recovered = combined
    recovered.attrs["skipped_ranges"] = skipped_ranges
    recovered.attrs["skipped_row_count"] = sum(_range_size(value) for value in skipped_ranges)
    return recovered


def _read_points_with_skip_ranges(
    gdb_path: str | Path,
    *,
    layer_name: str,
    resolved_columns: list[str],
    include_geometry: bool,
    skip_ranges: list[tuple[int, int]],
    feature_count: int,
    rows: slice | int | None,
    chunk_size: int,
):
    start = 0 if rows is None or isinstance(rows, int) else rows.start or 0
    stop = feature_count if rows is None else (rows if isinstance(rows, int) else rows.stop)
    read_slices = _slice_around_skip_ranges(start, stop, skip_ranges)
    chunks: list[pd.DataFrame | gpd.GeoDataFrame] = []
    for slice_start, slice_stop in read_slices:
        for chunk_start in range(slice_start, slice_stop, max(1, chunk_size)):
            chunk_stop = min(slice_stop, chunk_start + max(1, chunk_size))
            chunks.append(
                gpd.read_file(
                    str(gdb_path),
                    layer=layer_name,
                    engine="pyogrio",
                    columns=resolved_columns,
                    rows=slice(chunk_start, chunk_stop),
                    ignore_geometry=not include_geometry,
                )
            )
    if not chunks:
        empty = gpd.GeoDataFrame(columns=resolved_columns, geometry=GEOMETRY_COL) if include_geometry else pd.DataFrame(columns=resolved_columns)
        empty.attrs["skipped_ranges"] = [f"{max(start, skip_start)}-{min(stop, skip_stop) - 1}" for skip_start, skip_stop in skip_ranges if skip_stop > start and skip_start < stop]
        empty.attrs["skipped_row_count"] = sum(_range_size(value) for value in empty.attrs["skipped_ranges"])
        return empty
    combined = pd.concat(chunks, ignore_index=True)
    result = gpd.GeoDataFrame(combined, geometry=GEOMETRY_COL, crs=chunks[0].crs) if include_geometry else combined
    result.attrs["skipped_ranges"] = [f"{max(start, skip_start)}-{min(stop, skip_stop) - 1}" for skip_start, skip_stop in skip_ranges if skip_stop > start and skip_start < stop]
    result.attrs["skipped_row_count"] = sum(_range_size(value) for value in result.attrs["skipped_ranges"])
    return result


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


def _read_points_with_ogr2ogr(
    gdb_path: str | Path,
    *,
    layer_name: str,
    resolved_columns: list[str],
    include_geometry: bool,
) -> gpd.GeoDataFrame | pd.DataFrame | None:
    ogr2ogr_path = shutil.which("ogr2ogr")
    if ogr2ogr_path is None:
        return None
    try:
        source_info = pyogrio.read_info(gdb_path, layer=layer_name)
        source_feature_count = int(source_info["features"])
    except Exception:  # noqa: BLE001
        return None
    select_columns = [column for column in resolved_columns if column != GEOMETRY_COL]
    with tempfile.TemporaryDirectory(prefix="property_points_ogr_") as temp_dir:
        export_path = Path(temp_dir) / "property_points.gpkg"
        command = [
            ogr2ogr_path,
            "-f",
            "GPKG",
            str(export_path),
            str(gdb_path),
            layer_name,
            "-skipfailures",
        ]
        if select_columns:
            command.extend(["-select", ",".join(select_columns)])
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode != 0 or not export_path.exists():
            return None
        recovered = gpd.read_file(
            str(export_path),
            engine="pyogrio",
            columns=resolved_columns,
            ignore_geometry=not include_geometry,
        )
        recovered_info = pyogrio.read_info(export_path)
        recovered.attrs["skipped_ranges"] = []
        recovered.attrs["skipped_row_count"] = max(0, source_feature_count - int(recovered_info["features"]))
        return recovered


def _read_points_chunk(
    gdb_path: str | Path,
    *,
    layer_name: str,
    resolved_columns: list[str],
    start: int,
    stop: int,
    skipped_ranges: list[str],
    include_geometry: bool,
    logger: StructuredLogger | None = None,
) -> list[pd.DataFrame | gpd.GeoDataFrame]:
    try:
        frame = gpd.read_file(
            str(gdb_path),
            layer=layer_name,
            engine="pyogrio",
            columns=resolved_columns,
            rows=slice(start, stop),
            ignore_geometry=not include_geometry,
        )
        return [frame]
    except Exception as exc:
        if logger is not None:
            logger.emit(
                LogDefinitions.PROPERTY_POINTS_CHUNK_FAILED,
                stage_name="preprocessing",
                source_package=PACKAGE_NAME,
                details={
                    "layer_name": layer_name,
                    "chunk_start": start,
                    "chunk_stop": stop,
                    "chunk_size": stop - start,
                    "error": str(exc),
                },
            )
            logger.flush()
        if stop - start <= 1:
            _log_skipped_point_row(
                logger,
                gdb_path=gdb_path,
                layer_name=layer_name,
                row_index=start,
                error=str(exc),
            )
            skipped_ranges.append(f"{start}")
            return []
        midpoint = start + ((stop - start) // 2)
        left = _read_points_chunk(
            gdb_path,
            layer_name=layer_name,
            resolved_columns=resolved_columns,
            start=start,
            stop=midpoint,
            skipped_ranges=skipped_ranges,
            include_geometry=include_geometry,
            logger=logger,
        )
        right = _read_points_chunk(
            gdb_path,
            layer_name=layer_name,
            resolved_columns=resolved_columns,
            start=midpoint,
            stop=stop,
            skipped_ranges=skipped_ranges,
            include_geometry=include_geometry,
            logger=logger,
        )
        return [*left, *right]


def _log_recovered_points(
    logger: StructuredLogger | None,
    gdb_path: str | Path,
    layer_name: str,
    recovery_chunk_size: int,
    recovered,
) -> None:
    skipped_ranges = recovered.attrs.pop("skipped_ranges", [])
    skipped_row_count = int(recovered.attrs.pop("skipped_row_count", 0))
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
            "gdb_path": str(gdb_path),
            "layer_name": layer_name,
            "skipped_row_count": skipped_row_count,
            "sample_skipped_ranges": skipped_ranges[:25],
            "chunk_size": recovery_chunk_size,
        },
    )
    logger.flush()


def _log_points_read_started(
    logger: StructuredLogger | None,
    *,
    gdb_path: str | Path,
    layer_name: str,
    feature_count: int | None,
    chunk_size: int | None,
    include_geometry: bool,
    mode: str,
) -> None:
    if logger is None:
        return
    logger.emit(
        LogDefinitions.PROPERTY_POINTS_READ_STARTED,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={
            "gdb_path": str(gdb_path),
            "layer_name": layer_name,
            "feature_count": feature_count,
            "chunk_size": chunk_size,
            "include_geometry": include_geometry,
            "mode": mode,
        },
    )
    logger.flush()


def _log_points_read_completed(
    logger: StructuredLogger | None,
    *,
    layer_name: str,
    row_count: int,
    skipped_row_count: int,
) -> None:
    if logger is None:
        return
    logger.emit(
        LogDefinitions.PROPERTY_POINTS_READ_COMPLETED,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={
            "layer_name": layer_name,
            "row_count": row_count,
            "skipped_row_count": skipped_row_count,
        },
    )
    logger.flush()


def _log_skipped_point_row(
    logger: StructuredLogger | None,
    *,
    gdb_path: str | Path,
    layer_name: str,
    row_index: int,
    error: str,
) -> None:
    if logger is None:
        return
    probe = _probe_skipped_point_row(gdb_path, layer_name=layer_name, row_index=row_index)
    logger.emit(
        LogDefinitions.PROPERTY_POINTS_ROW_SKIPPED,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={
            "gdb_path": str(gdb_path),
            "layer_name": layer_name,
            "row_index": row_index,
            "prcldmpid": probe.get("PRCLDMPID"),
            "error": error,
        },
    )
    logger.flush()


def _probe_skipped_point_row(
    gdb_path: str | Path,
    *,
    layer_name: str,
    row_index: int,
) -> dict[str, str | None]:
    try:
        frame = gpd.read_file(
            str(gdb_path),
            layer=layer_name,
            engine="pyogrio",
            columns=[PARCEL_ID_COL],
            rows=slice(row_index, row_index + 1),
            ignore_geometry=True,
        )
    except Exception:  # noqa: BLE001
        return {PARCEL_ID_COL: None}
    if frame.empty or PARCEL_ID_COL not in frame.columns:
        return {PARCEL_ID_COL: None}
    value = frame.iloc[0].get(PARCEL_ID_COL)
    if pd.isna(value):
        return {PARCEL_ID_COL: None}
    return {PARCEL_ID_COL: str(value)}


def _range_size(value: str) -> int:
    if "-" not in value:
        return 1
    start_text, end_text = value.split("-", 1)
    return (int(end_text) - int(start_text)) + 1
