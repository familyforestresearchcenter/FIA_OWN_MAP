from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely import hausdorff_distance, is_valid_reason, make_valid, union_all
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry

from .errors import StateInputError
from .helpers.geometry import TARGET_CRS
from .log_events import LogDefinitions, PACKAGE_NAME, StructuredLogger, log_step_timing


GEOMETRY_BOUNDARY_TOLERANCE_DEGREES = 1e-9
GEOMETRY_AREA_TOLERANCE_SQUARE_METRES = 1e-6
GEOMETRY_AREA_RELATIVE_TOLERANCE = 1e-9


@dataclass
class _Repair:
    invalid: gpd.GeoSeries
    repaired: gpd.GeoSeries
    collections: pd.Index
    original_area: pd.Series
    rejected: pd.Series
    accepted: gpd.GeoSeries
    boundary_distance: pd.Series
    area_change: pd.Series
    write_failures: dict[int, str]
    retry_rejections: dict[int, str]


def _polygonal_parts(geometry: BaseGeometry) -> list[BaseGeometry]:
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return [geometry]
    if isinstance(geometry, GeometryCollection):
        return [part for component in geometry.geoms for part in _polygonal_parts(component)]
    return []


def _is_valid_polygonal(geometries: gpd.GeoSeries) -> pd.Series:
    return ~geometries.is_empty & geometries.is_valid & geometries.geom_type.isin(("Polygon", "MultiPolygon"))


def _make_polygonal(geometries: gpd.GeoSeries) -> tuple[gpd.GeoSeries, pd.Index]:
    repaired = gpd.GeoSeries(make_valid(geometries.array), index=geometries.index, crs=geometries.crs)
    collections = repaired.index[repaired.geom_type.eq("GeometryCollection")]
    for index in collections:
        repaired.loc[index] = union_all(_polygonal_parts(repaired.loc[index]))
    return repaired, collections


def _repair_preservation_checks(
    original: gpd.GeoSeries, repaired: gpd.GeoSeries,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    boundary_distance = pd.Series(
        hausdorff_distance(
            original.to_crs(TARGET_CRS).boundary.array,
            repaired.to_crs(TARGET_CRS).boundary.array,
        ),
        index=repaired.index,
    )
    original_area = original.to_crs("EPSG:5070").area
    repaired_area = repaired.to_crs("EPSG:5070").area
    area_change = (repaired_area - original_area).abs()
    area_tolerance = (original_area.abs() * GEOMETRY_AREA_RELATIVE_TOLERANCE).clip(lower=GEOMETRY_AREA_TOLERANCE_SQUARE_METRES)
    acceptable = (
        ~repaired.is_empty & repaired.is_valid & repaired.geom_type.isin(("Polygon", "MultiPolygon"))
        & boundary_distance.map(isfinite) & boundary_distance.le(GEOMETRY_BOUNDARY_TOLERANCE_DEGREES)
        & original_area.map(isfinite) & repaired_area.map(isfinite)
        & original_area.gt(0) & repaired_area.gt(0) & area_change.le(area_tolerance)
    )
    return acceptable, boundary_distance, area_change


def _roundtrip_repaired_geometry(repaired: gpd.GeoSeries) -> gpd.GeoSeries:
    # Older GDB targets coerce 64-bit integer fields to floating point.
    source_rows = (repaired.index + 1).astype(str)
    probe = gpd.GeoDataFrame(
        {"source_row_number": source_rows}, geometry=repaired.to_crs(TARGET_CRS), index=repaired.index,
    )
    with TemporaryDirectory(prefix="parcel_repair_roundtrip_") as temporary:
        path = Path(temporary) / "repairs.gdb"
        pyogrio.write_dataframe(
            probe, path, layer="parcels", driver="OpenFileGDB",
            geometry_type="MultiPolygon", promote_to_multi=True,
        )
        written = pyogrio.read_dataframe(path, layer="parcels")
    if "source_row_number" not in written or written["source_row_number"].tolist() != source_rows.tolist():
        raise StateInputError(
            "geometry_repair_roundtrip_mismatch",
            "Repair write validation changed source-row coverage; no repaired output was published.",
        )
    written.index = repaired.index
    return written.geometry


def _attempt_repair(invalid: gpd.GeoSeries) -> _Repair:
    repaired, collections = _make_polygonal(invalid)
    polygonal = _is_valid_polygonal(repaired)
    rejected = pd.Series("geometry_repair_not_polygonal", index=repaired.index[~polygonal], dtype="string")
    candidates = repaired.loc[polygonal]
    boundary_distance = pd.Series(dtype="float64")
    area_change = pd.Series(dtype="float64")
    if not candidates.empty:
        acceptable, boundary_distance, area_change = _repair_preservation_checks(
            invalid.loc[candidates.index], candidates,
        )
        rejected = pd.concat([
            rejected,
            pd.Series("geometry_repair_changes_footprint", index=candidates.index[~acceptable], dtype="string"),
        ])
    return _Repair(
        invalid=invalid, repaired=repaired, collections=collections,
        # Source area remains an estimate because these geometries are invalid.
        original_area=invalid.to_crs("EPSG:5070").area,
        rejected=rejected, accepted=candidates.loc[~candidates.index.isin(rejected.index)],
        boundary_distance=boundary_distance, area_change=area_change,
        write_failures={}, retry_rejections={},
    )


def _retry_write_failures(run: _Repair, written: gpd.GeoSeries) -> None:
    failed = list(run.write_failures)
    retry, _ = _make_polygonal(written.loc[failed])
    # Check retries against the original source, never the rounded intermediate.
    retry = retry.to_crs(run.invalid.crs)
    retry_ok, retry_boundary, retry_area = _repair_preservation_checks(run.invalid.loc[retry.index], retry)
    run.boundary_distance.loc[retry.index] = retry_boundary
    run.area_change.loc[retry.index] = retry_area
    run.repaired.loc[retry.index] = retry
    run.retry_rejections = {int(index): "geometry_repair_changes_footprint" for index in retry.index[~retry_ok]}
    retry_candidates = retry.loc[retry_ok]
    if not retry_candidates.empty:
        retry_written = _roundtrip_repaired_geometry(retry_candidates)
        run.retry_rejections.update({
            int(index): "geometry_repair_not_write_stable"
            for index in retry_written.index[~_is_valid_polygonal(retry_written)]
        })
    run.accepted = pd.concat([
        run.accepted.drop(index=failed), retry.loc[~retry.index.isin(run.retry_rejections)],
    ]).sort_index()
    run.rejected = pd.concat([
        run.rejected,
        pd.Series("geometry_repair_not_write_stable", index=list(run.retry_rejections), dtype="string"),
    ])


def _check_write_stability(run: _Repair, fips: str, logger: StructuredLogger, source_name: str) -> None:
    if run.accepted.empty:
        return
    written = _roundtrip_repaired_geometry(run.accepted)
    run.write_failures = {
        int(index): str(is_valid_reason(written.loc[index])).split("[", 1)[0]
        for index in written.index[~_is_valid_polygonal(written)]
    }
    if not run.write_failures:
        return
    logger.emit(
        LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
        details={
            "reason": "missing_id_geometry_write_retry", "source_name": source_name,
            "county_fips": fips, "affected_row_count": len(run.write_failures), "maximum_retry_count": 1,
        },
    )
    _retry_write_failures(run, written)


def _log_record_outcomes(
    run: _Repair, salvaged: pd.Index, write_repaired: pd.Index,
    fips: str, logger: StructuredLogger, source_name: str,
) -> None:
    for index in run.rejected.index.union(salvaged).union(write_repaired).sort_values():
        excluded = index in run.rejected.index
        measurements = {
            "original_area_square_metres_estimate": run.original_area.loc[index],
            "boundary_distance_degrees": run.boundary_distance.get(index),
            "area_change_square_metres": run.area_change.get(index),
        }
        repaired = run.repaired.loc[index]
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                "reason": (
                    "missing_id_geometry_excluded_record" if excluded else
                    "missing_id_geometry_salvaged_record" if index in salvaged else
                    "missing_id_geometry_write_repaired_record"
                ),
                "source_name": source_name, "layer_name": "parcels", "county_fips": fips,
                "source_row_number": int(index) + 1,
                "source_invalid_geometry_reason": str(is_valid_reason(run.invalid.loc[index])).split("[", 1)[0],
                "repair_rejection_reason": str(run.rejected.loc[index]) if excluded else None,
                "repaired_geometry_type": repaired.geom_type if repaired is not None else None,
                "repaired_geometry_is_valid": bool(repaired.is_valid) if repaired is not None else None,
                "repaired_geometry_is_empty": bool(repaired.is_empty) if repaired is not None else None,
                "polygon_parts_extracted": index in run.collections,
                "initial_written_validity_reason": run.write_failures.get(index),
                "write_retry_count": int(index in run.write_failures),
                "write_retry_rejection_reason": run.retry_rejections.get(index),
                **{name: float(value) if value is not None and isfinite(value) else None for name, value in measurements.items()},
            },
        )


def _log_repair_summaries(
    run: _Repair, retained_row_count: int, salvaged: pd.Index, write_repaired: pd.Index,
    details: dict, logger: StructuredLogger, started: float,
) -> None:
    if not run.accepted.empty:
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                **details, "reason": "missing_id_geometry_repaired", "repair_method": "make_valid",
                "affected_row_count": len(run.accepted), "salvaged_collection_count": len(salvaged),
                "write_repaired_count": len(write_repaired),
                "maximum_boundary_distance_degrees": float(run.boundary_distance.loc[run.accepted.index].max()),
                "maximum_area_change_square_metres": float(run.area_change.loc[run.accepted.index].max()),
                "elapsed_seconds": perf_counter() - started,
            },
        )
    if not run.rejected.empty:
        excluded_area = run.original_area.loc[run.rejected.index]
        measured = excluded_area.map(isfinite) & excluded_area.ge(0)
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                **details, "reason": "missing_id_geometry_excluded",
                "excluded_row_count": len(run.rejected), "retained_row_count": retained_row_count,
                "write_rejected_count": len(run.retry_rejections),
                "exclusion_reason_counts": {reason: int(count) for reason, count in run.rejected.value_counts().sort_index().items()},
                "excluded_area_square_metres_estimate": float(excluded_area.loc[measured].sum()),
                "unavailable_area_estimate_count": int((~measured).sum()),
                "area_estimate_basis": "invalid_source_geometry_epsg_5070",
                "elapsed_seconds": perf_counter() - started,
            },
        )


def repair_missing_parcel_geometry(
    parcels: gpd.GeoDataFrame, fips: str, logger: StructuredLogger, *, source_name: str,
) -> gpd.GeoDataFrame:
    missing = parcels.loc[parcels["PRCLDMPID"].isna()].geometry
    invalid = missing.loc[~missing.is_valid]
    if invalid.empty:
        return parcels
    started = perf_counter()
    status = "failed"
    reasons = pd.Series(is_valid_reason(invalid.array)).str.split("[", regex=False).str[0].value_counts().sort_index()
    details = {
        "county_fips": fips, "source_name": source_name, "layer_name": "parcels",
        "invalid_geometry_count": len(invalid),
        "invalid_geometry_reasons": {reason: int(count) for reason, count in reasons.items()},
    }
    try:
        run = _attempt_repair(invalid)
        _check_write_stability(run, fips, logger, source_name)
        salvaged = run.accepted.index.intersection(run.collections)
        write_repaired = run.accepted.index.intersection(list(run.write_failures))
        _log_record_outcomes(run, salvaged, write_repaired, fips, logger, source_name)
        parcels = parcels.drop(index=run.rejected.index).copy()
        if not run.accepted.empty:
            parcels.loc[run.accepted.index, parcels.geometry.name] = run.accepted
        _log_repair_summaries(run, len(parcels), salvaged, write_repaired, details, logger, started)
        status = "complete"
        return parcels
    except GEOSException:
        raise StateInputError(
            "geometry_repair_failed", "Missing-ID polygon repair failed; no repaired output was published.",
            affected_row_count=len(invalid), **details,
        ) from None
    finally:
        log_step_timing(
            logger, stage_name="state_input", step_name="repair_missing_parcel_geometry",
            elapsed_seconds=perf_counter() - started, row_count=len(invalid), details={"status": status},
        )
        logger.flush()
