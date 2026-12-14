from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter

import geopandas as gpd
import pandas as pd

from .counties import apply_counties_to_parcels, read_counties
from .pad import apply_pad_to_parcels, read_pad_footprint
from .parcels import parcel_feature_count, preprocess_parcels_from_gdb, read_parcel_id_order
from .points import DEFAULT_POINT_COLUMNS, apply_points_to_parcels, clean_points, point_feature_count, read_points
from .tribal import apply_tribal_to_parcels, read_tribal_footprint
from .helpers.geometry import unique_columns
from .log_events import (
    LogDefinitions,
    PACKAGE_NAME,
    StructuredLogger,
    log_step_timing,
)
from ownership_shared.logging import assert_parcel_coverage
from ownership_shared.logging import id_set as _id_set
from ownership_shared.schemas.parcel_columns import JOIN_INDEX_COL, PARCEL_ID_COL


def build_parcel_table(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    logger: StructuredLogger,
    **options,
) -> gpd.GeoDataFrame:
    """Build the parcel table; options are parcel_columns, point_columns, parcel_chunk_size, parcel_skip_ranges, point_skip_ranges."""
    errors_before = logger.event_count_by_level.get("ERROR", 0)
    try:
        return _build_parcel_table(gdb_path, county_path, tribal_path, pad_path, logger=logger, **options)
    except Exception as exc:
        # Inner steps that already emitted their own ERROR own that failure; log only unreported ones.
        if logger.event_count_by_level.get("ERROR", 0) == errors_before:
            logger.emit(
                LogDefinitions.PARCEL_TABLE_BUILD_FAILED,
                stage_name="preprocessing",
                source_package=PACKAGE_NAME,
                details={"exception_type": type(exc).__name__},
            )
        logger.flush()
        raise


def _build_parcel_table(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    parcel_columns: list[str] | tuple[str, ...] | None = None,
    point_columns: list[str] | tuple[str, ...] | None = None,
    parcel_chunk_size: int | None = None,
    parcel_skip_ranges: list[tuple[int, int]] | None = None,
    point_skip_ranges: list[tuple[int, int]] | None = None,
    logger: StructuredLogger,
) -> gpd.GeoDataFrame:
    logger.emit(
        LogDefinitions.STAGE_STARTED,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={"source": "build_ownership_dataset"},
    )
    started = perf_counter()
    if parcel_skip_ranges:
        logger.emit(
            LogDefinitions.PARCEL_ROWS_SKIPPED,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "skipped_row_count": sum(stop - start for start, stop in parcel_skip_ranges),
                "range_count": len(parcel_skip_ranges),
                "sample_skipped_ranges": [list(pair) for pair in parcel_skip_ranges[:25]],
            },
        )
    if parcel_chunk_size is not None:
        parcel_table = _build_chunked_parcel_table(
            gdb_path,
            county_path,
            tribal_path,
            pad_path,
            parcel_columns=parcel_columns,
            parcel_chunk_size=parcel_chunk_size,
            parcel_skip_ranges=parcel_skip_ranges,
            logger=logger,
        )
    else:
        parcel_table = preprocess_parcels_from_gdb(
            gdb_path,
            keep_columns=parcel_columns,
            skip_ranges=parcel_skip_ranges,
            logger=logger,
        )
        log_step_timing(
            logger,
            stage_name="preprocessing",
            step_name="parcel_preprocess",
            elapsed_seconds=perf_counter() - started,
            row_count=len(parcel_table),
        )
        baseline_ids = _id_set(parcel_table, PARCEL_ID_COL)
        for step_name, overlay_table, apply_fn in (
            ("county_overlay", read_counties(county_path), apply_counties_to_parcels),
            ("tribal_overlay", read_tribal_footprint(tribal_path), apply_tribal_to_parcels),
            ("pad_overlay", read_pad_footprint(pad_path), apply_pad_to_parcels),
        ):
            step_started = perf_counter()
            parcel_table = apply_fn(parcel_table, overlay_table, logger=logger)
            log_step_timing(
                logger,
                stage_name="preprocessing",
                step_name=step_name,
                elapsed_seconds=perf_counter() - step_started,
                row_count=len(parcel_table),
            )
            _assert_coverage(logger, "preprocessing", baseline_ids, parcel_table, PARCEL_ID_COL)

    baseline_ids = _id_set(parcel_table, PARCEL_ID_COL)
    point_columns = unique_columns(point_columns, *DEFAULT_POINT_COLUMNS) if point_columns is not None else list(DEFAULT_POINT_COLUMNS)
    if parcel_chunk_size is not None:
        point_chunk_size = max(1, int(parcel_chunk_size))
        parcel_ids = baseline_ids
        point_chunks: list[pd.DataFrame] = []
        point_chunk_count = 0
        read_elapsed = 0.0
        for start in range(0, point_feature_count(gdb_path), point_chunk_size):
            point_chunk_count += 1
            stop = start + point_chunk_size
            step_started = perf_counter()
            chunk = read_points(
                gdb_path,
                keep_columns=point_columns,
                rows=slice(start, stop),
                include_geometry=False,
                skip_ranges=point_skip_ranges,
                logger=logger,
            )
            read_elapsed += perf_counter() - step_started
            if chunk.empty:
                continue
            chunk = chunk.loc[chunk[PARCEL_ID_COL].astype(str).isin(parcel_ids)].copy()
            if not chunk.empty:
                point_chunks.append(chunk)
        raw_points_table = pd.concat(point_chunks, ignore_index=True) if point_chunks else pd.DataFrame(columns=[PARCEL_ID_COL, *point_columns])
        log_step_timing(
            logger,
            stage_name="preprocessing",
            step_name="points_read",
            elapsed_seconds=read_elapsed,
            row_count=len(raw_points_table),
            details={"chunk_size": point_chunk_size, "chunk_count": point_chunk_count},
        )
    else:
        step_started = perf_counter()
        raw_points_table = read_points(
            gdb_path,
            keep_columns=point_columns,
            include_geometry=False,
            skip_ranges=point_skip_ranges,
            logger=logger,
        )
        log_step_timing(
            logger,
            stage_name="preprocessing",
            step_name="points_read",
            elapsed_seconds=perf_counter() - step_started,
            row_count=len(raw_points_table),
        )
    step_started = perf_counter()
    points_table = clean_points(
        raw_points_table,
        keep_columns=point_columns,
        logger=logger,
    )
    log_step_timing(
        logger,
        stage_name="preprocessing",
        step_name="points_clean",
        elapsed_seconds=perf_counter() - step_started,
        row_count=len(points_table),
    )
    step_started = perf_counter()
    parcel_table = apply_points_to_parcels(
        parcel_table,
        points_table,
        logger=logger,
    )
    log_step_timing(
        logger,
        stage_name="preprocessing",
        step_name="points_overlay",
        elapsed_seconds=perf_counter() - step_started,
        row_count=len(parcel_table),
    )
    _assert_coverage(logger, "preprocessing", baseline_ids, parcel_table, PARCEL_ID_COL)

    return parcel_table


_assert_coverage = partial(assert_parcel_coverage, source_package=PACKAGE_NAME)


def _build_chunked_parcel_table(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    parcel_columns: list[str] | tuple[str, ...] | None,
    parcel_chunk_size: int,
    parcel_skip_ranges: list[tuple[int, int]] | None,
    logger: StructuredLogger,
):
    chunk_size = max(1, int(parcel_chunk_size))
    feature_count = parcel_feature_count(gdb_path)
    join_index_lookup = pd.Series(range(feature_count), index=read_parcel_id_order(gdb_path, skip_ranges=parcel_skip_ranges))
    overlay_steps = (
        ("county_overlay", read_counties(county_path), apply_counties_to_parcels),
        ("tribal_overlay", read_tribal_footprint(tribal_path), apply_tribal_to_parcels),
        ("pad_overlay", read_pad_footprint(pad_path), apply_pad_to_parcels),
    )
    elapsed = {"parcel_preprocess": 0.0, **{step_name: 0.0 for step_name, _, _ in overlay_steps}}
    chunks: list[gpd.GeoDataFrame] = []

    for start in range(0, feature_count, chunk_size):
        stop = min(feature_count, start + chunk_size)
        step_started = perf_counter()
        chunk = preprocess_parcels_from_gdb(
            gdb_path,
            keep_columns=parcel_columns,
            rows=slice(start, stop),
            skip_ranges=parcel_skip_ranges,
            logger=logger,
        )
        elapsed["parcel_preprocess"] += perf_counter() - step_started
        baseline_ids = _id_set(chunk, PARCEL_ID_COL)
        for step_name, overlay_table, apply_fn in overlay_steps:
            step_started = perf_counter()
            chunk = apply_fn(chunk, overlay_table, logger=logger)
            elapsed[step_name] += perf_counter() - step_started
            _assert_coverage(logger, "preprocessing", baseline_ids, chunk, PARCEL_ID_COL)

        chunks.append(chunk)

    parcel_table = _sort_parcels_for_join_index(_concat_parcel_chunks(chunks))
    parcel_table[JOIN_INDEX_COL] = parcel_table[PARCEL_ID_COL].astype(str).map(join_index_lookup)
    for step_name in ("parcel_preprocess", *(name for name, _, _ in overlay_steps)):
        log_step_timing(
            logger,
            stage_name="preprocessing",
            step_name=step_name,
            elapsed_seconds=elapsed[step_name],
            row_count=len(parcel_table),
            details={"chunk_size": chunk_size, "chunk_count": len(chunks)},
        )
    return parcel_table


def _concat_parcel_chunks(chunks: list[gpd.GeoDataFrame]) -> gpd.GeoDataFrame:
    if not chunks:
        raise ValueError("Expected at least one parcel chunk.")
    combined = pd.concat(chunks, ignore_index=True)
    result = gpd.GeoDataFrame(combined, geometry=chunks[0].geometry.name, crs=chunks[0].crs)
    result.attrs = dict(getattr(chunks[0], "attrs", {}))
    return result


def _sort_parcels_for_join_index(parcel_table: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    result = parcel_table.sort_values(PARCEL_ID_COL, kind="stable").reset_index(drop=True)
    restored = gpd.GeoDataFrame(result, geometry=parcel_table.geometry.name, crs=parcel_table.crs)
    restored.attrs = dict(getattr(parcel_table, "attrs", {}))
    return restored
