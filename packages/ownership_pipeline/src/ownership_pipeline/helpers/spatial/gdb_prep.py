from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from math import isfinite
from multiprocessing import get_context
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely import hausdorff_distance, is_valid_reason, make_valid, union_all
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.errors import GEOSException

from ...logging import LogDefinitions, PACKAGE_NAME, StructuredLogger, log_step_timing
from .points_spatial_table import DEFAULT_POINT_COLUMNS
from .spatial_utils import TARGET_CRS


GEOMETRY_BOUNDARY_TOLERANCE_DEGREES = 1e-9
GEOMETRY_AREA_TOLERANCE_SQUARE_METRES = 1e-6
GEOMETRY_AREA_RELATIVE_TOLERANCE = 1e-9


class StateInputError(ValueError):
    def __init__(self, reason: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.details = {"reason": reason, "error_message": " ".join(message.split())[:500], **details}


def state_input_failure_details(error: Exception) -> dict:
    details = {
        "exception_type": type(error).__name__, "reason": "source_operation_failed",
        "error_message": "Source data could not be read or prepared; inspect the recorded county and phase.",
    }
    if isinstance(error, StateInputError):
        details.update(error.details)
    elif isinstance(error, json.JSONDecodeError):
        details.update(reason="invalid_manifest_json", error_message="Prepared input manifest is not valid JSON.")
    elif isinstance(error, OSError):
        details.update(reason="input_io_failed", error_message="Input could not be read or written; check its availability, permissions, and free space.")
    return details


def prepare_state_gdb(
    source_path: str | Path,
    output_path: str | Path,
    *,
    logger: StructuredLogger,
) -> Path:
    source = Path(source_path).resolve()
    output = Path(output_path).resolve()
    started = perf_counter()
    details = {"source_path": str(source), "prepared_path": str(output)}
    logger.emit(LogDefinitions.STATE_INPUT_STARTED, stage_name="state_input", source_package=PACKAGE_NAME, details=details)
    logger.flush()
    compiled = False
    county_context = {}
    try:
        if not source.is_dir():
            raise FileNotFoundError(f"State input directory does not exist: {source}")
        if source.suffix.lower() == ".gdb":
            counts = _validate_state_gdb(source)
            prepared = source
        else:
            county_files: dict[tuple[str, str], Path] = {}
            gdbs = []
            for path in sorted(source.iterdir()):
                if path.is_dir() and path.suffix.lower() == ".gdb":
                    gdbs.append(path)
                elif path.is_file() and path.suffix.lower() == ".shp":
                    match = re.fullmatch(r"(Parcels|ParcelPoints)_(\d{5})\.shp", path.name, re.IGNORECASE)
                    if match is None:
                        raise StateInputError("unrecognized_county_source", f"Unrecognized county shapefile: {path.name}")
                    layer = "parcels" if match[1].lower() == "parcels" else "Propertypoints"
                    key = (layer, match[2])
                    if key in county_files:
                        raise StateInputError("duplicate_county_source", f"Multiple loose county inputs for {layer}, FIPS {match[2]}.")
                    county_files[key] = path
            if gdbs:
                if county_files or len(gdbs) != 1:
                    raise StateInputError("ambiguous_source", "Mixed or multiple GDB/county sources require explicit source selection.")
                prepared = gdbs[0]
                counts = _validate_state_gdb(prepared)
            else:
                if not county_files or not any(layer == "parcels" for layer, _ in county_files):
                    raise StateInputError("missing_county_sources", "State input requires loose county parcel shapefiles or one canonical state GDB.")
                if len({fips[:2] for _, fips in county_files}) != 1:
                    raise StateInputError("mixed_state_fips", "County inputs contain more than one state FIPS prefix.")
                if output.suffix.lower() != ".gdb" or output.is_relative_to(source):
                    raise StateInputError("invalid_prepared_path", "Prepared output must be a .gdb outside the source directory.")
                if output.exists():
                    raise FileExistsError(f"Prepared output already exists; select a new output path: {output}")
                polygon_fips = {fips for layer, fips in county_files if layer == "parcels"}
                point_fips = {fips for layer, fips in county_files if layer == "Propertypoints"}
                logger.metric(
                    "state_input", "county_layer_count", len(county_files), unit="layers",
                    source_package=PACKAGE_NAME,
                    details={"point_layer_count": len(point_fips), "polygon_layer_count": len(polygon_fips)},
                )
                logger.flush()
                warning = {
                    "polygon_only_counties": sorted(polygon_fips - point_fips),
                    "point_only_counties": sorted(point_fips - polygon_fips),
                    "ignored_county_zip_count": sum(1 for path in source.glob("*.zip") if path.is_file()),
                }
                if any(warning.values()):
                    logger.emit(
                        LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                        details={"reason": "county_source_inventory", **warning},
                    )
                    logger.flush()
                output.parent.mkdir(parents=True, exist_ok=True)
                counts = {"parcels": 0, "Propertypoints": 0}
                with TemporaryDirectory(prefix=f".{output.stem}_prepare_", dir=output.parent) as staging:
                    staged = Path(staging) / output.name
                    written_layers: set[str] = set()
                    generated_ids: set[str] = set()
                    existing_reserved_ids: set[str] = set()
                    for (layer, fips), path in sorted(county_files.items()):
                        county_context = {"source_name": path.name, "layer_name": layer, "county_fips": fips}
                        county_started = perf_counter()
                        table = _read_county_input(path, layer, fips, logger)
                        new_ids = set(table.attrs.get("synthetic_parcel_ids", []))
                        existing_ids = set(
                            table.loc[table["PRCLDMPID"].str.startswith("SYNTHETIC:"), "PRCLDMPID"]
                        ) - new_ids
                        if new_ids & existing_reserved_ids or existing_ids & generated_ids:
                            raise StateInputError("synthetic_id_collision", f"County {fips} has existing IDs colliding with generated synthetic parcel IDs.")
                        generated_ids.update(new_ids)
                        existing_reserved_ids.update(existing_ids)
                        pyogrio.write_dataframe(
                            table, staged, layer=layer, driver="OpenFileGDB",
                            append=layer in written_layers, promote_to_multi=True,
                            geometry_type="MultiPolygon" if layer == "parcels" else "MultiPoint",
                        )
                        written_layers.add(layer)
                        counts[layer] += len(table)
                        log_step_timing(
                            logger, stage_name="state_input", step_name="append_county",
                            elapsed_seconds=perf_counter() - county_started, row_count=len(table),
                            details={"source_name": path.name, "layer_name": layer, "county_fips": fips},
                        )
                        logger.flush()
                    if "Propertypoints" not in written_layers:
                        empty_points = gpd.GeoDataFrame(
                            {column: pd.Series(dtype="string") for column in ("PRCLDMPID", "FIPS", "PARCELAPN", *DEFAULT_POINT_COLUMNS)},
                            geometry=[], crs=TARGET_CRS,
                        )
                        pyogrio.write_dataframe(
                            empty_points, staged, layer="Propertypoints", driver="OpenFileGDB",
                            geometry_type="MultiPoint",
                        )
                    if counts["parcels"] == 0:
                        raise StateInputError("empty_parcels", "County inputs contain no parcel features.")
                    county_context = {}
                    actual = _validate_state_gdb(staged)
                    if counts != actual:
                        raise StateInputError("compiled_count_mismatch", f"Compiled feature counts differ: expected={counts} actual={actual}")
                    staged.rename(output)
                prepared = output
                compiled = True
        elapsed = perf_counter() - started
        log_step_timing(logger, stage_name="state_input", step_name="prepare_state_gdb", elapsed_seconds=elapsed)
        logger.emit(
            LogDefinitions.STATE_INPUT_COMPLETED, stage_name="state_input", source_package=PACKAGE_NAME,
            details={**details, "prepared_path": str(prepared), "compiled": compiled,
                     "feature_counts": counts, "elapsed_seconds": elapsed},
        )
        logger.flush()
        return prepared
    except (OSError, ValueError, RuntimeError) as error:
        elapsed = perf_counter() - started
        log_step_timing(
            logger, stage_name="state_input", step_name="prepare_state_gdb", elapsed_seconds=elapsed,
            details={"status": "failed"},
        )
        logger.emit(
            LogDefinitions.STATE_INPUT_FAILED, stage_name="state_input", source_package=PACKAGE_NAME,
            details={**details, **county_context, **state_input_failure_details(error), "elapsed_seconds": elapsed},
        )
        logger.flush()
        raise


def _validate_state_gdb(path: Path) -> dict[str, int]:
    layers = [str(layer[0]) for layer in pyogrio.list_layers(path)]
    counts = {}
    for canonical in ("parcels", "Propertypoints"):
        matches = [name for name in layers if name.lower() == canonical.lower()]
        if len(matches) != 1:
            raise StateInputError("missing_canonical_layer", f"{path.name} must contain exactly one {canonical} layer.")
        info = pyogrio.read_info(path, layer=matches[0])
        required = {"PRCLDMPID"}
        if canonical == "Propertypoints":
            required.update(DEFAULT_POINT_COLUMNS)
        missing = required - set(info["fields"])
        if missing:
            raise StateInputError("missing_required_columns", f"{path.name}/{matches[0]} is missing required columns: {sorted(missing)}")
        counts[canonical] = int(info["features"])
    return counts


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepared_input_provenance(archive_path: Path) -> dict:
    info = archive_path.stat()
    return {
        "archive_name": archive_path.name, "archive_size": info.st_size,
        "archive_mtime_ns": info.st_mtime_ns,
        "preparation_sha256": _file_sha256(Path(__file__)),
        "point_columns": list(DEFAULT_POINT_COLUMNS), "crs": TARGET_CRS,
    }


def _gdb_file_hashes(gdb_path: Path) -> dict:
    return {
        path.relative_to(gdb_path).as_posix(): _file_sha256(path)
        for path in sorted(gdb_path.rglob("*")) if path.is_file()
    }


def _validate_prepared_skip_ranges(skip_ranges: dict, counts: dict[str, int]) -> None:
    if not isinstance(skip_ranges, dict):
        raise StateInputError("invalid_skip_ranges", "Prepared input skip ranges must be an object.")
    for layer, ranges in skip_ranges.items():
        if not isinstance(layer, str):
            raise StateInputError("invalid_skip_ranges", "Prepared input skip range layer names must be text.")
        canonical = next((name for name in counts if name.lower() == layer.lower()), None)
        if canonical is None or not isinstance(ranges, list):
            raise StateInputError("invalid_skip_ranges", "Prepared input skip ranges reference an invalid layer.")
        previous_stop = 0
        for pair in ranges:
            if (
                not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(value) is not int for value in pair)
                or not previous_stop <= pair[0] < pair[1] <= counts[canonical]
            ):
                raise StateInputError("invalid_skip_ranges", "Prepared input skip ranges are unordered or outside their layer.")
            previous_stop = pair[1]


def write_prepared_gdb_manifest(
    gdb_path: Path, manifest_path: Path, *, year: int, skip_ranges: dict, provenance: dict,
) -> dict:
    counts = _validate_state_gdb(gdb_path)
    _validate_prepared_skip_ranges(skip_ranges, counts)
    manifest = {
        "schema_version": 1, "status": "ready", "year": year,
        "state": gdb_path.stem.upper(), "gdb_name": gdb_path.name,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance, "feature_counts": counts,
        "skip_ranges": skip_ranges, "gdb_files": _gdb_file_hashes(gdb_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_prepared_gdb_manifest(
    gdb_path: Path, manifest_path: Path, *, year: int, provenance: dict | None = None,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") != 1 or manifest.get("status") != "ready"
        or type(manifest.get("year")) is not int or manifest.get("year") != year
        or manifest.get("state") != gdb_path.stem.upper()
        or manifest.get("gdb_name") != gdb_path.name
        or not isinstance(manifest.get("provenance"), dict)
    ):
        raise StateInputError("prepared_manifest_mismatch", "Prepared input manifest does not match the state, year, or readiness contract.")
    if provenance is not None and manifest.get("provenance") != provenance:
        raise StateInputError("prepared_source_changed", "Prepared input source or preparation policy has changed; existing inputs were not overwritten.")
    counts = _validate_state_gdb(gdb_path)
    if (
        manifest.get("feature_counts") != counts
        or any(type(value) is not int for value in manifest["feature_counts"].values())
    ):
        raise StateInputError("prepared_count_mismatch", "Prepared input feature counts have changed.")
    _validate_prepared_skip_ranges(manifest.get("skip_ranges"), counts)
    if not manifest.get("gdb_files") or manifest["gdb_files"] != _gdb_file_hashes(gdb_path):
        raise StateInputError("prepared_checksum_mismatch", "Prepared input GDB file checksums have changed.")
    return manifest


def _read_county_input(path: Path, layer: str, fips: str, logger: StructuredLogger) -> gpd.GeoDataFrame:
    info = pyogrio.read_info(path)
    required = {"FIPS", "PARCELAPN"}
    if layer == "Propertypoints":
        required.update(column for column in DEFAULT_POINT_COLUMNS if column != "MCAREOFNAM")
    missing = required - set(info["fields"])
    if missing:
        raise StateInputError("missing_required_columns", f"{path.name} is missing required columns: {sorted(missing)}")
    columns = ["FIPS", "PARCELAPN"]
    if "PRCLDMPID" in info["fields"]:
        columns.append("PRCLDMPID")
    if layer == "Propertypoints":
        columns.extend(column for column in DEFAULT_POINT_COLUMNS if column in info["fields"])
    table = gpd.read_file(path, engine="pyogrio", columns=columns)
    if len(table) != int(info["features"]):
        raise StateInputError("source_count_mismatch", f"Read feature count differs for {path.name}: expected={info['features']} actual={len(table)}")
    if table.crs is None:
        raise StateInputError("missing_crs", f"{path.name} must declare a CRS.")
    allowed = ["Polygon", "MultiPolygon"] if layer == "parcels" else ["Point", "MultiPoint"]
    missing_geometry = table.geometry.isna()
    empty_geometry = table.geometry.is_empty
    unavailable_geometry = missing_geometry | empty_geometry
    incompatible_geometry = ~unavailable_geometry & ~table.geom_type.isin(allowed)
    if incompatible_geometry.any() or (layer == "parcels" and unavailable_geometry.any()):
        raise StateInputError(
            "incompatible_geometry",
            f"{path.name} contains missing, empty, or incompatible geometry: "
            f"missing={int(missing_geometry.sum())}, empty={int(empty_geometry.sum())}, "
            f"incompatible={int(incompatible_geometry.sum())}.",
            affected_row_count=int(incompatible_geometry.sum()) + (int(unavailable_geometry.sum()) if layer == "parcels" else 0),
            missing_geometry_count=int(missing_geometry.sum()),
            empty_geometry_count=int(empty_geometry.sum()),
            incompatible_geometry_count=int(incompatible_geometry.sum()),
            incompatible_geometry_type_counts={
                geometry_type: int(count)
                for geometry_type, count in table.loc[incompatible_geometry].geom_type.value_counts().sort_index().items()
            },
        )
    table["FIPS"] = table["FIPS"].astype("string").str.strip()
    table["PARCELAPN"] = table["PARCELAPN"].astype("string").str.strip()
    missing_fips = int(table["FIPS"].isna().sum())
    different_fips = int((table["FIPS"].notna() & table["FIPS"].ne(fips)).sum())
    blank_apn = table["PARCELAPN"].isna() | table["PARCELAPN"].eq("")
    missing_apn = int(blank_apn.sum())
    if missing_fips or different_fips:
        raise StateInputError(
            "invalid_county_fips",
            f"{path.name} contains missing parcel identifiers or FIPS inconsistent with its filename: "
            f"missing_fips={missing_fips}, different_fips={different_fips}, missing_apn={missing_apn}.",
            affected_row_count=missing_fips + different_fips,
        )
    existing_ids = (
        table["PRCLDMPID"].astype("string")
        if "PRCLDMPID" in table else pd.Series(pd.NA, index=table.index, dtype="string")
    )
    missing_id = existing_ids.isna() | existing_ids.str.strip().eq("")
    placeholder_apn = table["PARCELAPN"].str.upper().isin(("UNK", "WATER", "ROW"))
    normal_ids = (table["FIPS"] + ":" + table["PARCELAPN"]).mask(blank_apn | placeholder_apn)
    table["PRCLDMPID"] = existing_ids.mask(missing_id, normal_ids)
    unidentified_placeholders = table.loc[missing_id & placeholder_apn, "PARCELAPN"]
    if not unidentified_placeholders.empty:
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                "reason": "placeholder_apn", "source_name": path.name, "layer_name": layer,
                "county_fips": fips, "affected_row_count": len(unidentified_placeholders),
                "placeholder_apn_counts": {
                    marker: int(count)
                    for marker, count in unidentified_placeholders.str.upper().value_counts().sort_index().items()
                },
            },
        )
        logger.flush()
    if layer == "parcels" and table["PRCLDMPID"].isna().any():
        table = _assign_missing_parcel_ids(table, fips, logger, source_name=path.name)
    if layer == "Propertypoints":
        unidentified = table["PRCLDMPID"].isna()
        if unidentified.any():
            table = table.loc[~unidentified].copy()
            logger.emit(
                LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                details={
                    "reason": "missing_point_apn", "source_name": path.name, "layer_name": layer,
                    "county_fips": fips, "source_row_count": int(info["features"]),
                    "excluded_row_count": int(unidentified.sum()), "retained_row_count": len(table),
                },
            )
            logger.flush()
        if unavailable_geometry.any():
            retained_unavailable = int(unavailable_geometry.loc[table.index].sum())
            logger.emit(
                LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                details={
                    "reason": "unavailable_point_geometry", "source_name": path.name,
                    "layer_name": layer, "county_fips": fips, "source_row_count": int(info["features"]),
                    "affected_row_count": int(unavailable_geometry.sum()),
                    "missing_geometry_count": int(missing_geometry.sum()),
                    "empty_geometry_count": int(empty_geometry.sum()), "incompatible_geometry_count": 0,
                    "retained_unavailable_geometry_count": retained_unavailable,
                    "excluded_unavailable_geometry_count": int(unavailable_geometry.sum()) - retained_unavailable,
                    "ownership_policy": "attribute_join_by_parcel_id",
                },
            )
            logger.flush()
        if "MCAREOFNAM" not in table.columns:
            table["MCAREOFNAM"] = ""
            logger.emit(
                LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                details={"reason": "unavailable_source_field", "source_name": path.name, "field": "MCAREOFNAM"},
            )
        for column in DEFAULT_POINT_COLUMNS:
            table[column] = table[column].astype("string").fillna("")
    if layer == "Propertypoints":
        comparison = table[["PRCLDMPID", *DEFAULT_POINT_COLUMNS]]
    else:
        comparison = table[["PRCLDMPID"]].assign(geometry_wkb=table.geometry.to_wkb())
    comparison = comparison.drop_duplicates()
    conflicting = comparison.duplicated(subset="PRCLDMPID", keep=False)
    if conflicting.any():
        conflicting_keys = comparison.loc[conflicting, "PRCLDMPID"].drop_duplicates()
        affected = table["PRCLDMPID"].isin(conflicting_keys)
        if layer == "parcels":
            if not missing_id.loc[table.index[affected]].all():
                raise StateInputError(
                    "conflicting_parcel_ids",
                    f"{path.name} contains {int(conflicting.sum())} conflicting {layer} rows sharing parcel identifiers.",
                    affected_row_count=int(conflicting.sum()),
                )
            _assign_synthetic_parcel_ids(table, fips, table.index[affected])
            logger.emit(
                LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                details={
                    "reason": "non_unique_parcel_apn", "source_name": path.name,
                    "layer_name": layer, "county_fips": fips,
                    "conflicting_key_count": len(conflicting_keys), "affected_row_count": int(affected.sum()),
                    "synthetic_parcel_count": int(affected.sum()), "retained_row_count": len(table),
                    "ownership_policy": "unknown_without_point_attributes",
                },
            )
        else:
            logger.emit(
                LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                details={
                    "reason": "conflicting_point_attributes", "source_name": path.name,
                    "layer_name": layer, "county_fips": fips,
                    "conflicting_key_count": len(conflicting_keys),
                    "conflicting_row_count": int(affected.sum()),
                    "retained_row_count": len(table), "selection_policy": "first_point_per_parcel_key",
                },
            )
        logger.flush()
    columns = ["PRCLDMPID", "FIPS", "PARCELAPN"]
    if layer == "Propertypoints":
        columns.extend(DEFAULT_POINT_COLUMNS)
    return table[columns + ["geometry"]].to_crs(TARGET_CRS)


def _polygonal_parts(geometry: BaseGeometry) -> list[BaseGeometry]:
    if isinstance(geometry, (Polygon, MultiPolygon)):
        return [geometry]
    if isinstance(geometry, GeometryCollection):
        return [part for component in geometry.geoms for part in _polygonal_parts(component)]
    return []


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


def _repair_missing_parcel_geometry(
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
        repaired = gpd.GeoSeries(make_valid(invalid.array), index=invalid.index, crs=invalid.crs)
        collections = repaired.index[repaired.geom_type.eq("GeometryCollection")]
        for index in collections:
            repaired.loc[index] = union_all(_polygonal_parts(repaired.loc[index]))
        polygonal = ~repaired.is_empty & repaired.is_valid & repaired.geom_type.isin(("Polygon", "MultiPolygon"))
        rejected = pd.Series("geometry_repair_not_polygonal", index=repaired.index[~polygonal], dtype="string")
        candidates = repaired.loc[polygonal]
        # Source area remains an estimate because these geometries are invalid.
        original_area = invalid.to_crs("EPSG:5070").area
        boundary_distance = pd.Series(dtype="float64")
        area_change = pd.Series(dtype="float64")
        write_failures: dict[int, str] = {}
        retry_rejections: dict[int, str] = {}
        if not candidates.empty:
            acceptable, boundary_distance, area_change = _repair_preservation_checks(
                invalid.loc[candidates.index], candidates,
            )
            rejected = pd.concat([
                rejected,
                pd.Series("geometry_repair_changes_footprint", index=candidates.index[~acceptable], dtype="string"),
            ])
        accepted = candidates.loc[~candidates.index.isin(rejected.index)]
        if not accepted.empty:
            written = _roundtrip_repaired_geometry(accepted)
            stable = ~written.is_empty & written.is_valid & written.geom_type.isin(("Polygon", "MultiPolygon"))
            write_failures = {
                int(index): str(is_valid_reason(written.loc[index])).split("[", 1)[0]
                for index in written.index[~stable]
            }
            if write_failures:
                logger.emit(
                    LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                    details={
                        "reason": "missing_id_geometry_write_retry", "source_name": source_name,
                        "county_fips": fips, "affected_row_count": len(write_failures), "maximum_retry_count": 1,
                    },
                )
                retry = gpd.GeoSeries(
                    make_valid(written.loc[list(write_failures)].array),
                    index=list(write_failures), crs=written.crs,
                )
                for index in retry.index[retry.geom_type.eq("GeometryCollection")]:
                    retry.loc[index] = union_all(_polygonal_parts(retry.loc[index]))
                # Check retries against the original source, never the rounded intermediate.
                retry = retry.to_crs(invalid.crs)
                retry_ok, retry_boundary, retry_area = _repair_preservation_checks(invalid.loc[retry.index], retry)
                boundary_distance.loc[retry.index] = retry_boundary
                area_change.loc[retry.index] = retry_area
                repaired.loc[retry.index] = retry
                retry_rejections = {int(index): "geometry_repair_changes_footprint" for index in retry.index[~retry_ok]}
                retry_candidates = retry.loc[retry_ok]
                if not retry_candidates.empty:
                    retry_written = _roundtrip_repaired_geometry(retry_candidates)
                    retry_stable = ~retry_written.is_empty & retry_written.is_valid & retry_written.geom_type.isin(("Polygon", "MultiPolygon"))
                    retry_rejections.update({
                        int(index): "geometry_repair_not_write_stable"
                        for index in retry_written.index[~retry_stable]
                    })
                accepted = pd.concat([accepted.drop(index=list(write_failures)), retry.loc[~retry.index.isin(retry_rejections)]])
                accepted = accepted.sort_index()
                rejected = pd.concat([
                    rejected,
                    pd.Series("geometry_repair_not_write_stable", index=list(retry_rejections), dtype="string"),
                ])
        salvaged = accepted.index.intersection(collections)
        write_repaired = accepted.index.intersection(list(write_failures))
        for index in rejected.index.union(salvaged).union(write_repaired).sort_values():
            excluded = index in rejected.index
            measurements = {
                "original_area_square_metres_estimate": original_area.loc[index],
                "boundary_distance_degrees": boundary_distance.get(index),
                "area_change_square_metres": area_change.get(index),
            }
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
                    "source_invalid_geometry_reason": str(is_valid_reason(invalid.loc[index])).split("[", 1)[0],
                    "repair_rejection_reason": str(rejected.loc[index]) if excluded else None,
                    "repaired_geometry_type": repaired.loc[index].geom_type if repaired.loc[index] is not None else None,
                    "repaired_geometry_is_valid": bool(repaired.loc[index].is_valid) if repaired.loc[index] is not None else None,
                    "repaired_geometry_is_empty": bool(repaired.loc[index].is_empty) if repaired.loc[index] is not None else None,
                    "polygon_parts_extracted": index in collections,
                    "initial_written_validity_reason": write_failures.get(index),
                    "write_retry_count": int(index in write_failures),
                    "write_retry_rejection_reason": retry_rejections.get(index),
                    **{name: float(value) if value is not None and isfinite(value) else None for name, value in measurements.items()},
                },
            )
        parcels = parcels.drop(index=rejected.index).copy()
        if not accepted.empty:
            parcels.loc[accepted.index, parcels.geometry.name] = accepted
            logger.emit(
                LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                details={
                    **details, "reason": "missing_id_geometry_repaired", "repair_method": "make_valid",
                    "affected_row_count": len(accepted), "salvaged_collection_count": len(salvaged),
                    "write_repaired_count": len(write_repaired),
                    "maximum_boundary_distance_degrees": float(boundary_distance.loc[accepted.index].max()),
                    "maximum_area_change_square_metres": float(area_change.loc[accepted.index].max()),
                    "elapsed_seconds": perf_counter() - started,
                },
            )
        if not rejected.empty:
            excluded_area = original_area.loc[rejected.index]
            measured = excluded_area.map(isfinite) & excluded_area.ge(0)
            logger.emit(
                LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
                details={
                    **details, "reason": "missing_id_geometry_excluded",
                    "excluded_row_count": len(rejected), "retained_row_count": len(parcels),
                    "write_rejected_count": len(retry_rejections),
                    "exclusion_reason_counts": {reason: int(count) for reason, count in rejected.value_counts().sort_index().items()},
                    "excluded_area_square_metres_estimate": float(excluded_area.loc[measured].sum()),
                    "unavailable_area_estimate_count": int((~measured).sum()),
                    "area_estimate_basis": "invalid_source_geometry_epsg_5070",
                    "elapsed_seconds": perf_counter() - started,
                },
            )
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


def _assign_synthetic_parcel_ids(
    parcels: gpd.GeoDataFrame, fips: str, indices: pd.Index | list[int],
) -> None:
    synthetic_ids = pd.Series(
        [f"SYNTHETIC:{fips}:{index + 1}" for index in indices], index=indices, dtype="string",
    )
    if parcels["PRCLDMPID"].isin(synthetic_ids).any():
        raise StateInputError("synthetic_id_collision", f"County {fips} has existing IDs colliding with generated synthetic parcel IDs.")
    parcels.loc[indices, "PRCLDMPID"] = synthetic_ids
    parcels.attrs["synthetic_parcel_ids"] = [
        *parcels.attrs.get("synthetic_parcel_ids", []), *synthetic_ids.tolist(),
    ]


def _assign_missing_parcel_ids(
    parcels: gpd.GeoDataFrame, fips: str, logger: StructuredLogger, *, source_name: str,
) -> gpd.GeoDataFrame:
    parcels = _repair_missing_parcel_geometry(parcels, fips, logger, source_name=source_name)
    missing = parcels.loc[parcels["PRCLDMPID"].isna()]
    retained = []
    for position, geometry in enumerate(missing.geometry):
        candidates = missing.sindex.query(geometry, predicate="intersects")
        if not any(
            other < position and geometry.equals(missing.geometry.iloc[other])
            for other in candidates
        ):
            retained.append(missing.index[position])
    parcels = parcels.loc[parcels["PRCLDMPID"].notna() | parcels.index.isin(retained)].copy()
    _assign_synthetic_parcel_ids(parcels, fips, retained)
    logger.emit(
        LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
        details={
            "reason": "missing_parcel_id", "county_fips": fips,
            "missing_parcel_id_count": len(missing), "collapsed_row_count": len(missing) - len(retained),
            "synthetic_parcel_count": len(retained), "ownership_policy": "unknown_without_point_attributes",
        },
    )
    logger.flush()
    return parcels


def find_gdb_skip_ranges(
    gdb_path: Path,
    *,
    logger: StructuredLogger,
    chunk_size: int = 25_000,
    window_size: int = 1_024,
    probe_timeout_seconds: float | None = 2.0,
) -> dict[str, list[tuple[int, int]]]:
    layer_names = [str(layer[0]) for layer in pyogrio.list_layers(str(gdb_path))]
    logger.emit(LogDefinitions.GDB_PREP_STARTED, stage_name="preprocessing", source_package=PACKAGE_NAME, details={"source_path": str(gdb_path), "layer_names": layer_names, "chunk_size": chunk_size, "window_size": window_size, "small_probe_timeout_seconds": probe_timeout_seconds})
    logger.flush()
    skip_ranges: dict[str, list[tuple[int, int]]] = {}
    skipped_row_count = 0
    for layer_name in layer_names:
        feature_count = int(pyogrio.read_info(str(gdb_path), layer=layer_name)["features"])
        bad_ranges = _scan_layer_bad_ranges(gdb_path, layer_name, feature_count, chunk_size, window_size, probe_timeout_seconds, logger)
        if not bad_ranges:
            continue
        skip_ranges[layer_name] = bad_ranges
        for start, stop in bad_ranges:
            skipped_row_count += stop - start
            details = {"source_path": str(gdb_path), "layer_name": layer_name, "row_start": start, "row_stop": stop, "row_count": stop - start, "small_probe_timeout_seconds": probe_timeout_seconds}
            logger.emit(LogDefinitions.GDB_PREP_RANGE_SKIPPED, stage_name="preprocessing", source_package=PACKAGE_NAME, details=details)
    logger.emit(LogDefinitions.GDB_PREP_COMPLETED, stage_name="preprocessing", source_package=PACKAGE_NAME, details={"source_path": str(gdb_path), "prepared_path": str(gdb_path), "used_repaired_copy": False, "skipped_row_count": skipped_row_count})
    logger.flush()
    return skip_ranges


def _scan_layer_bad_ranges(
    gdb_path: Path,
    layer_name: str,
    feature_count: int,
    chunk_size: int,
    window_size: int,
    probe_timeout_seconds: float | None,
    logger: StructuredLogger,
    *,
    scan_start: int = 0,
    scan_stop: int | None = None,
) -> list[tuple[int, int]]:
    bad_ranges: list[tuple[int, int]] = []
    scan_stop = feature_count if scan_stop is None else min(feature_count, scan_stop)
    scoped_feature_count = max(0, scan_stop - scan_start)
    total_chunks = max(1, (scoped_feature_count + max(1, chunk_size) - 1) // max(1, chunk_size))
    chunks_scanned = 0
    for chunk_start in range(scan_start, scan_stop, chunk_size):
        chunk_stop = min(scan_stop, chunk_start + chunk_size)
        chunk_readable = _can_read(gdb_path, layer_name, chunk_start, chunk_stop, None)
        if not chunk_readable:
            logger.emit(LogDefinitions.GDB_PREP_SCAN_FAILED, stage_name="preprocessing", source_package=PACKAGE_NAME, details={"source_path": str(gdb_path), "layer_name": layer_name, "chunk_start": chunk_start, "chunk_stop": chunk_stop, "small_probe_timeout_seconds": probe_timeout_seconds})
            bad_ranges.extend(_scan_failed_chunk_windows(gdb_path, layer_name, chunk_start, chunk_stop, window_size, probe_timeout_seconds, logger))
        chunks_scanned += 1
        rows_assessed = max(0, chunk_stop - scan_start)
        logger.emit(
            LogDefinitions.GDB_PREP_SCAN_PROGRESS,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "source_path": str(gdb_path),
                "layer_name": layer_name,
                "chunk_start": chunk_start,
                "chunk_stop": chunk_stop,
                "chunks_scanned": chunks_scanned,
                "total_chunks": total_chunks,
                "rows_assessed": rows_assessed,
                "feature_count": feature_count,
                "scope_row_count": scoped_feature_count,
                "file_percent_complete": round((chunk_stop / feature_count) * 100, 4) if feature_count else 100.0,
                "scope_percent_complete": round((rows_assessed / scoped_feature_count) * 100, 4) if scoped_feature_count else 100.0,
                "chunk_readable": chunk_readable,
            },
        )
        logger.flush()
    logger.flush()
    return bad_ranges


def _scan_failed_chunk_windows(
    gdb_path: Path,
    layer_name: str,
    chunk_start: int,
    chunk_stop: int,
    window_size: int,
    probe_timeout_seconds: float | None,
    logger: StructuredLogger,
) -> list[tuple[int, int]]:
    bad_ranges: list[tuple[int, int]] = []
    total_windows = max(1, ((chunk_stop - chunk_start) + max(1, window_size) - 1) // max(1, window_size))
    windows_scanned = 0
    for window_start in range(chunk_start, chunk_stop, window_size):
        window_stop = min(chunk_stop, window_start + window_size)
        window_readable, window_timed_out = _run_probe(
            gdb_path,
            layer_name,
            window_start,
            window_stop,
            timeout_seconds=probe_timeout_seconds,
        )
        windows_scanned += 1
        logger.emit(
            LogDefinitions.GDB_PREP_WINDOW_PROGRESS,
            stage_name="preprocessing",
            source_package=PACKAGE_NAME,
            details={
                "source_path": str(gdb_path),
                "layer_name": layer_name,
                "chunk_start": chunk_start,
                "chunk_stop": chunk_stop,
                "window_start": window_start,
                "window_stop": window_stop,
                "windows_scanned": windows_scanned,
                "total_windows": total_windows,
                "chunk_percent_complete": round((windows_scanned / total_windows) * 100, 4),
                "window_readable": window_readable,
                "window_timed_out": window_timed_out,
            },
        )
        logger.flush()
        if not window_readable:
            _append_range(bad_ranges, window_start, window_stop)
    return bad_ranges or [(chunk_start, chunk_stop)]


def _can_read(gdb_path: Path, layer_name: str, start: int, stop: int, timeout_seconds: float | None) -> bool:
    return _run_probe(gdb_path, layer_name, start, stop, timeout_seconds=timeout_seconds)[0]


def _append_range(ranges: list[tuple[int, int]], start: int, stop: int) -> None:
    if ranges and ranges[-1][1] >= start:
        ranges[-1] = (ranges[-1][0], max(ranges[-1][1], stop))
        return
    ranges.append((start, stop))


def _run_probe(
    gdb_path: Path,
    layer_name: str,
    start: int,
    stop: int,
    *,
    timeout_seconds: float | None,
) -> tuple[bool, bool]:
    if timeout_seconds is None:
        return _run_probe_inline(gdb_path, layer_name, start, stop)
    context = get_context("spawn")
    parent, child = context.Pipe(duplex=False)
    process = context.Process(target=_run_probe_worker, args=(str(gdb_path), layer_name, start, stop, child))
    process.start()
    child.close()
    process.join(timeout_seconds)
    if process.is_alive():
        process.terminate()
        process.join()
        parent.close()
        return False, True
    result = parent.recv() if parent.poll() else (False, False)
    parent.close()
    return result


def _run_probe_inline(
    gdb_path: Path,
    layer_name: str,
    start: int,
    stop: int,
) -> tuple[bool, bool]:
    try:
        gpd.read_file(str(gdb_path), layer=layer_name, engine="pyogrio", rows=slice(start, stop))
        return True, False
    except Exception:
        return False, False


def _run_probe_worker(
    gdb_path: str,
    layer_name: str,
    start: int,
    stop: int,
    connection,
) -> None:
    try:
        connection.send(_run_probe_inline(Path(gdb_path), layer_name, start, stop))
    except Exception:
        connection.send((False, False))
    finally:
        connection.close()
