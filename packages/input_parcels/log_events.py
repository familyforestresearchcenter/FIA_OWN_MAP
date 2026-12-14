from __future__ import annotations

from functools import partial

from ownership_shared.logging import (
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
        "STATE_INPUT_WARNING", WARN, "issue", "State input preparation found an explicit source limitation.",
    )
    STATE_INPUT_FAILED = _definition("STATE_INPUT_FAILED", ERROR, "issue", "State input preparation failed.")
    PARCEL_DUPLICATES_DROPPED = _definition(
        "PARCEL_DUPLICATES_DROPPED", WARN, "issue", "Duplicate parcel rows were removed during preprocessing.",
    )
    COUNTY_FALLBACK_APPLIED = _definition(
        "COUNTY_FALLBACK_APPLIED", WARN, "issue", "County assignment required intersects fallback.",
    )
    COUNTY_UNRESOLVED_ROWS = _definition(
        "COUNTY_UNRESOLVED_ROWS", WARN, "issue", "Some parcels remained without county assignment after fallback.",
    )
    PAD_OVERLAP_REDUCED = _definition(
        "PAD_OVERLAP_REDUCED", WARN, "issue", "Multiple PAD overlaps were reduced to a single ranked parcel result.",
    )
    POINT_DUPLICATES_DROPPED = _definition(
        "PROPERTY_POINTS_DUPLICATE_PRCLDMPID", WARN, "issue", "Duplicate property-point rows were removed by parcel id.",
    )
    POINT_JOIN_INCOMPLETE = _definition(
        "PROPERTY_POINTS_JOIN_INCOMPLETE", WARN, "issue", "Some parcels did not receive property-point attributes.",
    )
    PROPERTY_POINTS_LOAD_FAILED = _definition(
        "PROPERTY_POINTS_LOAD_FAILED", ERROR, "issue", "Property-point layer failed to load.",
    )
    PROPERTY_POINTS_MISSING_COLUMNS = _definition(
        "PROPERTY_POINTS_MISSING_COLUMNS", ERROR, "issue", "Property-point layer is missing one or more required columns.",
    )
    PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS = _definition(
        "PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS", WARN, "issue", "Property-point chunk recovery skipped unreadable rows.",
    )
    PARCEL_TABLE_BUILD_FAILED = _definition(
        "PARCEL_TABLE_BUILD_FAILED", ERROR, "issue", "Parcel table build failed.",
    )
    PARCEL_ROWS_SKIPPED = _definition(
        "PARCEL_ROWS_SKIPPED", WARN, "issue", "Unreadable parcel rows were skipped using pre-scanned skip ranges.",
    )
    PROPERTY_POINTS_READ_STARTED = _definition(
        "PROPERTY_POINTS_READ_STARTED", DEBUG, "trace", "Property-point read started.",
    )
    PROPERTY_POINTS_READ_PROGRESS = _definition(
        "PROPERTY_POINTS_READ_PROGRESS", DEBUG, "trace", "Property-point read progress captured.",
    )
    PROPERTY_POINTS_CHUNK_FAILED = _definition(
        "PROPERTY_POINTS_CHUNK_FAILED", DEBUG, "trace", "Property-point chunk read failed and will be narrowed.",
    )
    PROPERTY_POINTS_READ_COMPLETED = _definition(
        "PROPERTY_POINTS_READ_COMPLETED", DEBUG, "trace", "Property-point read completed.",
    )
    PROPERTY_POINTS_ROW_SKIPPED = _definition(
        "PROPERTY_POINTS_ROW_SKIPPED", DEBUG, "trace", "Property-point row was skipped after unreadable-row recovery.",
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
    issue_registry_path=None,
    fail_on_unknown_issue_code: bool = False,
) -> StructuredLogger:
    return default_shared_structured_logger(
        log_name=PACKAGE_NAME,
        base_dir=base_dir,
        debug=debug,
        debug_enabled=debug_enabled,
        console_output=console_output,
        issue_registry_path=issue_registry_path,
        fail_on_unknown_issue_code=fail_on_unknown_issue_code,
    )
