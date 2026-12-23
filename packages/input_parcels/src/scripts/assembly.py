from __future__ import annotations

from functools import partial
from pathlib import Path
from time import perf_counter

import geopandas as gpd

from ..helpers.counties import apply_counties_to_parcels, read_counties
from ..helpers.pad import apply_pad_to_parcels, read_pad_footprint
from ..helpers.parcels import preprocess_parcels_from_gdb
from ..helpers.points import DEFAULT_POINT_COLUMNS, apply_points_to_parcels, clean_points, read_points
from ..helpers.tribal import apply_tribal_to_parcels, read_tribal_footprint
from ..helpers.geometry import unique_columns
from ..helpers.logging import (
    LogDefinitions,
    PACKAGE_NAME,
    StructuredLogger,
    log_step_timing,
)
from ownership_shared.logging import assert_parcel_coverage
from ownership_shared.logging import id_set as _id_set
from ownership_shared.schemas.parcel_columns import PARCEL_ID_COL


def build_parcel_table(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    logger: StructuredLogger,
    **options,
) -> gpd.GeoDataFrame:
    """Build the parcel table; options are parcel_columns, point_columns, parcel_skip_ranges, point_skip_ranges."""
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

    point_columns = unique_columns(point_columns, *DEFAULT_POINT_COLUMNS) if point_columns is not None else list(DEFAULT_POINT_COLUMNS)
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
