from __future__ import annotations

from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import perf_counter

import geopandas as gpd
import pandas as pd
import pyogrio

from .county_input import read_county_input
from .errors import StateInputError, state_input_failure_details
from .log_events import LogDefinitions, PACKAGE_NAME, StructuredLogger, log_step_timing
from .points import DEFAULT_POINT_COLUMNS
from .helpers.geometry import TARGET_CRS


def _scan_source(source: Path) -> tuple[dict[tuple[str, str], Path], list[Path]]:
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
    return county_files, gdbs


def _check_county_plan(county_files: dict[tuple[str, str], Path], source: Path, output: Path) -> None:
    if not county_files or not any(layer == "parcels" for layer, _ in county_files):
        raise StateInputError("missing_county_sources", "State input requires loose county parcel shapefiles or one canonical state GDB.")
    if len({fips[:2] for _, fips in county_files}) != 1:
        raise StateInputError("mixed_state_fips", "County inputs contain more than one state FIPS prefix.")
    if output.suffix.lower() != ".gdb" or output.is_relative_to(source):
        raise StateInputError("invalid_prepared_path", "Prepared output must be a .gdb outside the source directory.")
    if output.exists():
        raise FileExistsError(f"Prepared output already exists; select a new output path: {output}")


def _log_county_inventory(
    county_files: dict[tuple[str, str], Path], source: Path, logger: StructuredLogger,
) -> None:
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


def _compile_county_gdb(
    county_files: dict[tuple[str, str], Path], output: Path, logger: StructuredLogger, county_context: dict,
) -> dict[str, int]:
    """Append every county layer to a staged GDB, then publish it atomically at output.

    county_context is updated in place so the caller can report the failing county.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"parcels": 0, "Propertypoints": 0}
    with TemporaryDirectory(prefix=f".{output.stem}_prepare_", dir=output.parent) as staging:
        staged = Path(staging) / output.name
        written_layers: set[str] = set()
        generated_ids: set[str] = set()
        existing_reserved_ids: set[str] = set()
        for (layer, fips), path in sorted(county_files.items()):
            county_context.update({"source_name": path.name, "layer_name": layer, "county_fips": fips})
            county_started = perf_counter()
            table = read_county_input(path, layer, fips, logger)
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
        county_context.clear()
        actual = validate_state_gdb(staged)
        if counts != actual:
            raise StateInputError("compiled_count_mismatch", f"Compiled feature counts differ: expected={counts} actual={actual}")
        staged.rename(output)
    return counts


def _resolve_state_gdb(
    source: Path, output: Path, logger: StructuredLogger, county_context: dict,
) -> tuple[Path, dict[str, int], bool]:
    """Return (prepared GDB, feature counts, whether it was compiled from county files)."""
    if source.suffix.lower() == ".gdb":
        return source, validate_state_gdb(source), False
    county_files, gdbs = _scan_source(source)
    if gdbs:
        if county_files or len(gdbs) != 1:
            raise StateInputError("ambiguous_source", "Mixed or multiple GDB/county sources require explicit source selection.")
        return gdbs[0], validate_state_gdb(gdbs[0]), False
    _check_county_plan(county_files, source, output)
    _log_county_inventory(county_files, source, logger)
    return output, _compile_county_gdb(county_files, output, logger, county_context), True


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
    county_context = {}
    try:
        if not source.is_dir():
            raise FileNotFoundError(f"State input directory does not exist: {source}")
        prepared, counts, compiled = _resolve_state_gdb(source, output, logger, county_context)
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
