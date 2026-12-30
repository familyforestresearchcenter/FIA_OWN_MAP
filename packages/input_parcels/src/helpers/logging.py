from __future__ import annotations

from functools import partial

from shared.src.helpers.logging import (
    DEBUG,
    ERROR,
    PARCEL_COVERAGE_CHANGED,
    STAGE_COMPLETED,
    STAGE_STARTED,
    STEP_TIMING_CAPTURED,
    WARN,
    LogDefinition,
    LoggingSettings,
    MetricNames,
    StructuredLogger,
    coverage_metrics,
    dataframe_metrics,
    default_structured_logger as default_shared_structured_logger,
    log_step_timing as log_shared_step_timing,
)


PACKAGE_NAME = "input_parcels"

log_step_timing = partial(log_shared_step_timing, source_package=PACKAGE_NAME)


def _definition(code: str, level: str, event_type: str, note: str) -> LogDefinition:
    return LogDefinition(code, level, event_type, note)


class LogDefinitions:
    STAGE_STARTED = STAGE_STARTED
    STAGE_COMPLETED = STAGE_COMPLETED
    STEP_TIMING_CAPTURED = STEP_TIMING_CAPTURED
    PARCEL_COVERAGE_CHANGED = PARCEL_COVERAGE_CHANGED
    STATE_INPUT_STARTED = _definition("STATE_INPUT_STARTED", DEBUG, "trace", "State input preparation started.")
    STATE_INPUT_COMPLETED = _definition("STATE_INPUT_COMPLETED", DEBUG, "trace", "State input preparation completed.")
    STATE_INPUT_WARNING = _definition(
        "STATE_INPUT_WARNING", WARN, "issue",
        "State input preparation found an explicit source limitation."
        " County ZIPs are not imported alongside loose shapefiles, and only MCAREOFNAM may be absent from legacy point sources.",
    )
    STATE_INPUT_FAILED = _definition(
        "STATE_INPUT_FAILED", ERROR, "issue",
        "State input preparation failed. No compiled GDB is published when preparation fails.",
    )
    PARCEL_DUPLICATES_DROPPED = _definition(
        "PARCEL_DUPLICATES_DROPPED", WARN, "issue", "Duplicate parcel rows were removed during preprocessing.",
    )
    COUNTY_FALLBACK_APPLIED = _definition(
        "COUNTY_FALLBACK_APPLIED", WARN, "issue",
        "County assignment required intersects fallback. The primary within join did not resolve every parcel.",
    )
    COUNTY_UNRESOLVED_ROWS = _definition(
        "COUNTY_UNRESOLVED_ROWS", WARN, "issue",
        "Some parcels remained without county assignment after fallback. The pipeline currently tolerates these rows.",
    )
    PAD_OVERLAP_REDUCED = _definition(
        "PAD_OVERLAP_REDUCED", WARN, "issue",
        "Multiple PAD overlaps were reduced to a single ranked parcel result. The reduction preserves parcel coverage.",
    )
    POINT_DUPLICATES_DROPPED = _definition(
        "PROPERTY_POINTS_DUPLICATE_PRCLDMPID", WARN, "issue", "Property-point layer contains duplicate PRCLDMPID records.",
    )
    POINT_JOIN_INCOMPLETE = _definition(
        "PROPERTY_POINTS_JOIN_INCOMPLETE", WARN, "issue",
        "Some parcels did not receive property-point attributes. The left join preserves parcels but leaves their point attributes unresolved.",
    )
    PROPERTY_POINTS_LOAD_FAILED = _definition(
        "PROPERTY_POINTS_LOAD_FAILED", ERROR, "issue",
        "Property-point layer failed to load. Details include the attempted GDB path and layer candidates.",
    )
    PROPERTY_POINTS_MISSING_COLUMNS = _definition(
        "PROPERTY_POINTS_MISSING_COLUMNS", ERROR, "issue",
        "Property-point layer is missing one or more required columns. Details include the missing and available columns.",
    )
    PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS = _definition(
        "PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS", WARN, "issue",
        "Property-point chunk recovery skipped unreadable rows. Logged when chunked recovery succeeds but some rows still cannot be read.",
    )
    PARCEL_TABLE_BUILD_FAILED = _definition(
        "PARCEL_TABLE_BUILD_FAILED", ERROR, "issue",
        "Parcel table build failed. Logged once at the build boundary when no inner step already logged an ERROR.",
    )
    PARCEL_ROWS_SKIPPED = _definition(
        "PARCEL_ROWS_SKIPPED", WARN, "issue", "Unreadable parcel rows were skipped using pre-scanned skip ranges.",
    )
    GDB_PREP_STARTED = _definition("GDB_PREP_STARTED", DEBUG, "trace", "State geodatabase prep scan started.")
    GDB_PREP_SCAN_FAILED = _definition(
        "GDB_PREP_SCAN_FAILED", DEBUG, "trace", "State geodatabase prep scan found an unreadable range.",
    )
    GDB_PREP_SCAN_PROGRESS = _definition(
        "GDB_PREP_SCAN_PROGRESS", DEBUG, "trace", "State geodatabase prep scan progress captured.",
    )
    GDB_PREP_WINDOW_PROGRESS = _definition(
        "GDB_PREP_WINDOW_PROGRESS", DEBUG, "trace", "State geodatabase prep failed-chunk window progress captured.",
    )
    GDB_PREP_RANGE_SKIPPED = _definition(
        "GDB_PREP_RANGE_SKIPPED",
        DEBUG,
        "trace",
        "State geodatabase prep skipped an unreadable range while salvaging a layer.",
    )
    GDB_PREP_COMPLETED = _definition("GDB_PREP_COMPLETED", DEBUG, "trace", "State geodatabase prep completed.")


def default_structured_logger(
    *,
    base_dir=None,
    debug: bool | None = None,
    debug_enabled: bool = False,
    console_output: bool = True,
) -> StructuredLogger:
    return default_shared_structured_logger(
        log_name=PACKAGE_NAME,
        base_dir=base_dir,
        debug=debug,
        debug_enabled=debug_enabled,
        console_output=console_output,
    )
