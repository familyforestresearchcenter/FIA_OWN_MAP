from __future__ import annotations

from pathlib import Path
from time import perf_counter

import geopandas as gpd
import pandas as pd

from ...dataset import OwnershipDataset
from ...logging import (
    LogDefinitions,
    MetricNames,
    PACKAGE_NAME,
    StructuredLogger,
    coverage_metrics,
    dataframe_metrics,
    log_step_timing,
)
from .county_spatial_table import apply_counties_to_parcels, read_counties
from .pad_footprint import apply_pad_to_parcels, read_pad_footprint
from .parcel_spatial_table import PARCEL_ID_COL, parcel_feature_count, preprocess_parcels_from_gdb, read_parcel_id_order
from .points_spatial_table import DEFAULT_POINT_COLUMNS, apply_points_to_parcels, clean_points, point_feature_count, read_points
from .tribal_footprint import apply_tribal_to_parcels, read_tribal_footprint
from .spatial_utils import unique_columns


def build_preprocessing_parcel_table(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    parcel_columns: list[str] | tuple[str, ...] | None = None,
    point_columns: list[str] | tuple[str, ...] | None = None,
    parcel_rows: slice | int | None = None,
    parcel_chunk_size: int | None = None,
    parcel_skip_ranges: list[tuple[int, int]] | None = None,
    point_rows: slice | int | None = None,
    point_skip_ranges: list[tuple[int, int]] | None = None,
    county_rows: slice | int | None = None,
    tribal_rows: slice | int | None = None,
    pad_rows: slice | int | None = None,
    logger: StructuredLogger,
) -> gpd.GeoDataFrame:
    logger.emit(
        LogDefinitions.STAGE_STARTED,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={"source": "build_ownership_dataset"},
    )
    started = perf_counter()
    if parcel_chunk_size is not None and parcel_rows is None:
        parcel_table = _build_chunked_parcel_table(
            gdb_path,
            county_path,
            tribal_path,
            pad_path,
            parcel_columns=parcel_columns,
            county_rows=county_rows,
            tribal_rows=tribal_rows,
            pad_rows=pad_rows,
            parcel_chunk_size=parcel_chunk_size,
            parcel_skip_ranges=parcel_skip_ranges,
            logger=logger,
        )
    else:
        parcel_table = preprocess_parcels_from_gdb(
            gdb_path,
            keep_columns=parcel_columns,
            rows=parcel_rows,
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
            ("county_overlay", read_counties(county_path, rows=county_rows), apply_counties_to_parcels),
            ("tribal_overlay", read_tribal_footprint(tribal_path, rows=tribal_rows), apply_tribal_to_parcels),
            ("pad_overlay", read_pad_footprint(pad_path, rows=pad_rows), apply_pad_to_parcels),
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
    if parcel_chunk_size is not None and point_rows is None:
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
            rows=point_rows,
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


def build_preprocessing_dataset(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    parcel_columns: list[str] | tuple[str, ...] | None = None,
    point_columns: list[str] | tuple[str, ...] | None = None,
    parcel_rows: slice | int | None = None,
    parcel_chunk_size: int | None = None,
    parcel_skip_ranges: list[tuple[int, int]] | None = None,
    point_rows: slice | int | None = None,
    point_skip_ranges: list[tuple[int, int]] | None = None,
    county_rows: slice | int | None = None,
    tribal_rows: slice | int | None = None,
    pad_rows: slice | int | None = None,
    logger: StructuredLogger,
) -> OwnershipDataset:
    started = perf_counter()
    parcel_table = build_preprocessing_parcel_table(
        gdb_path,
        county_path,
        tribal_path,
        pad_path,
        parcel_columns=parcel_columns,
        point_columns=point_columns,
        parcel_rows=parcel_rows,
        parcel_chunk_size=parcel_chunk_size,
        parcel_skip_ranges=parcel_skip_ranges,
        point_rows=point_rows,
        point_skip_ranges=point_skip_ranges,
        county_rows=county_rows,
        tribal_rows=tribal_rows,
        pad_rows=pad_rows,
        logger=logger,
    )
    return finalize_preprocessing_dataset(parcel_table, started=started, logger=logger)


def finalize_preprocessing_dataset(
    parcel_table: gpd.GeoDataFrame,
    *,
    started: float,
    logger: StructuredLogger,
) -> OwnershipDataset:
    dataset = OwnershipDataset.from_parcel_table(parcel_table, stage="ownership_dataset")
    _log_dataset_metrics(logger, "preprocessing", dataset)
    log_step_timing(
        logger,
        stage_name="preprocessing",
        step_name="preprocessing_total",
        elapsed_seconds=perf_counter() - started,
        row_count=len(dataset.table),
    )
    logger.emit(
        LogDefinitions.STAGE_COMPLETED,
        stage_name="preprocessing",
        source_package=PACKAGE_NAME,
        details={"target_stage": dataset.stage},
    )
    logger.flush()
    return dataset


def _assert_coverage(
    logger: StructuredLogger,
    stage_name: str,
    before_ids: set[str],
    after_table,
    id_col: str,
) -> None:
    after_ids = _id_set(after_table, id_col)
    metrics = coverage_metrics(before_ids, after_ids)
    for name, value in metrics.items():
        logger.metric(
            stage_name,
            name,
            value,
            source_package=PACKAGE_NAME,
            details={"id_col": id_col},
        )
    if metrics[MetricNames.MISSING_ID_COUNT] > 0 or metrics[MetricNames.EXTRA_ID_COUNT] > 0:
        logger.emit(
            LogDefinitions.PARCEL_COVERAGE_CHANGED,
            stage_name=stage_name,
            source_package=PACKAGE_NAME,
            details={
                **metrics,
                "id_col": id_col,
                "sample_missing_ids": sorted(before_ids - after_ids)[:25],
                "sample_extra_ids": sorted(after_ids - before_ids)[:25],
            },
        )
        raise RuntimeError(
            f"{stage_name} changed coverage for {id_col}: "
            f"missing={metrics[MetricNames.MISSING_ID_COUNT]} extra={metrics[MetricNames.EXTRA_ID_COUNT]}"
        )


def _log_dataset_metrics(
    logger: StructuredLogger,
    stage_name: str,
    dataset: OwnershipDataset,
) -> None:
    for name, value in dataframe_metrics(dataset.table, id_col=dataset.id_col).items():
        logger.metric(
            stage_name,
            name,
            value,
            source_package=PACKAGE_NAME,
            details={"dataset_stage": dataset.stage},
        )


def _id_set(table, id_col: str) -> set[str]:
    return set(table[id_col].dropna().astype(str))


def _build_chunked_parcel_table(
    gdb_path: str | Path,
    county_path: str | Path,
    tribal_path: str | Path,
    pad_path: str | Path,
    *,
    parcel_columns: list[str] | tuple[str, ...] | None,
    county_rows: slice | int | None,
    tribal_rows: slice | int | None,
    pad_rows: slice | int | None,
    parcel_chunk_size: int,
    parcel_skip_ranges: list[tuple[int, int]] | None,
    logger: StructuredLogger,
):
    chunk_size = max(1, int(parcel_chunk_size))
    feature_count = parcel_feature_count(gdb_path)
    join_index_lookup = pd.Series(range(feature_count), index=read_parcel_id_order(gdb_path, skip_ranges=parcel_skip_ranges))
    overlay_steps = (
        ("county_overlay", read_counties(county_path, rows=county_rows), apply_counties_to_parcels),
        ("tribal_overlay", read_tribal_footprint(tribal_path, rows=tribal_rows), apply_tribal_to_parcels),
        ("pad_overlay", read_pad_footprint(pad_path, rows=pad_rows), apply_pad_to_parcels),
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
    parcel_table["JOIN_INDEX"] = parcel_table[PARCEL_ID_COL].astype(str).map(join_index_lookup)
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
