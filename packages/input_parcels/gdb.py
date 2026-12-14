from __future__ import annotations

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import geopandas as gpd
import pandas as pd
import pyogrio

from .errors import StateInputError, state_input_failure_details
from .geometry_repair import repair_missing_parcel_geometry
from .log_events import LogDefinitions, PACKAGE_NAME, StructuredLogger, log_step_timing
from .points import DEFAULT_POINT_COLUMNS
from .helpers.geometry import TARGET_CRS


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
            counts = validate_state_gdb(source)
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
                counts = validate_state_gdb(prepared)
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
                    actual = validate_state_gdb(staged)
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


def validate_state_gdb(path: Path) -> dict[str, int]:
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
    parcels = repair_missing_parcel_geometry(parcels, fips, logger, source_name=source_name)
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
