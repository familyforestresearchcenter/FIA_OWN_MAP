from ownership_shared.logging import (
    DEBUG,
    ERROR,
    WARN,
    LogDefinition,
    LoggingSettings,
    MetricNames,
    StructuredLogger,
    coverage_metrics,
    dataframe_metrics,
    default_structured_logger as default_shared_structured_logger,
    processing_rate,
    timing_details,
)


PACKAGE_NAME = "ownership_pipeline"


class LogDefinitions:
    STATE_INPUT_STARTED = LogDefinition(
        "STATE_INPUT_STARTED", DEBUG, "trace", "State input preparation started.",
    )
    STATE_INPUT_COMPLETED = LogDefinition(
        "STATE_INPUT_COMPLETED", DEBUG, "trace", "State input preparation completed.",
    )
    STATE_INPUT_WARNING = LogDefinition(
        "STATE_INPUT_WARNING", WARN, "issue", "State input preparation found an explicit source limitation.",
    )
    STATE_INPUT_FAILED = LogDefinition(
        "STATE_INPUT_FAILED", ERROR, "issue", "State input preparation failed.",
    )
    STAGE_STARTED = LogDefinition("STAGE_STARTED", DEBUG, "stage_start", "Stage execution started.")
    STAGE_COMPLETED = LogDefinition("STAGE_COMPLETED", DEBUG, "stage_complete", "Stage execution completed.")
    STEP_TIMING_CAPTURED = LogDefinition(
        "STEP_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "Step processing time captured.",
    )
    PARCEL_DUPLICATES_DROPPED = LogDefinition(
        "PARCEL_DUPLICATES_DROPPED",
        WARN,
        "issue",
        "Duplicate parcel rows were removed during preprocessing.",
    )
    PARCEL_COVERAGE_CHANGED = LogDefinition(
        "PARCEL_COVERAGE_CHANGED",
        ERROR,
        "issue",
        "Parcel coverage changed during a parcel-preserving step.",
    )
    COUNTY_FALLBACK_APPLIED = LogDefinition(
        "COUNTY_FALLBACK_APPLIED",
        WARN,
        "issue",
        "County assignment required intersects fallback.",
    )
    COUNTY_UNRESOLVED_ROWS = LogDefinition(
        "COUNTY_UNRESOLVED_ROWS",
        WARN,
        "issue",
        "Some parcels remained without county assignment after fallback.",
    )
    PAD_OVERLAP_REDUCED = LogDefinition(
        "PAD_OVERLAP_REDUCED",
        WARN,
        "issue",
        "Multiple PAD overlaps were reduced to a single ranked parcel result.",
    )
    POINT_DUPLICATES_DROPPED = LogDefinition(
        "PROPERTY_POINTS_DUPLICATE_PRCLDMPID",
        WARN,
        "issue",
        "Duplicate property-point rows were removed by parcel id.",
    )
    POINT_JOIN_INCOMPLETE = LogDefinition(
        "PROPERTY_POINTS_JOIN_INCOMPLETE",
        WARN,
        "issue",
        "Some parcels did not receive property-point attributes.",
    )
    PROPERTY_POINTS_LOAD_FAILED = LogDefinition(
        "PROPERTY_POINTS_LOAD_FAILED",
        ERROR,
        "issue",
        "Property-point layer failed to load.",
    )
    PROPERTY_POINTS_MISSING_COLUMNS = LogDefinition(
        "PROPERTY_POINTS_MISSING_COLUMNS",
        ERROR,
        "issue",
        "Property-point layer is missing one or more required columns.",
    )
    PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS = LogDefinition(
        "PROPERTY_POINTS_RECOVERY_SKIPPED_ROWS",
        WARN,
        "issue",
        "Property-point chunk recovery skipped unreadable rows.",
    )
    PROPERTY_POINTS_READ_STARTED = LogDefinition(
        "PROPERTY_POINTS_READ_STARTED",
        DEBUG,
        "trace",
        "Property-point read started.",
    )
    PROPERTY_POINTS_READ_PROGRESS = LogDefinition(
        "PROPERTY_POINTS_READ_PROGRESS",
        DEBUG,
        "trace",
        "Property-point read progress captured.",
    )
    PROPERTY_POINTS_CHUNK_FAILED = LogDefinition(
        "PROPERTY_POINTS_CHUNK_FAILED",
        DEBUG,
        "trace",
        "Property-point chunk read failed and will be narrowed.",
    )
    PROPERTY_POINTS_READ_COMPLETED = LogDefinition(
        "PROPERTY_POINTS_READ_COMPLETED",
        DEBUG,
        "trace",
        "Property-point read completed.",
    )
    PROPERTY_POINTS_ROW_SKIPPED = LogDefinition(
        "PROPERTY_POINTS_ROW_SKIPPED",
        DEBUG,
        "trace",
        "Property-point row was skipped after unreadable-row recovery.",
    )
    GDB_PREP_STARTED = LogDefinition(
        "GDB_PREP_STARTED",
        DEBUG,
        "trace",
        "State geodatabase prep scan started.",
    )
    GDB_PREP_SCAN_FAILED = LogDefinition(
        "GDB_PREP_SCAN_FAILED",
        DEBUG,
        "trace",
        "State geodatabase prep scan found an unreadable range.",
    )
    GDB_PREP_SCAN_PROGRESS = LogDefinition(
        "GDB_PREP_SCAN_PROGRESS",
        DEBUG,
        "trace",
        "State geodatabase prep scan progress captured.",
    )
    GDB_PREP_WINDOW_PROGRESS = LogDefinition(
        "GDB_PREP_WINDOW_PROGRESS",
        DEBUG,
        "trace",
        "State geodatabase prep failed-chunk window progress captured.",
    )
    GDB_PREP_RANGE_SKIPPED = LogDefinition(
        "GDB_PREP_RANGE_SKIPPED",
        DEBUG,
        "trace",
        "State geodatabase prep skipped an unreadable range while salvaging a layer.",
    )
    GDB_PREP_ROW_SKIPPED = LogDefinition(
        "GDB_PREP_ROW_SKIPPED",
        DEBUG,
        "trace",
        "State geodatabase prep skipped an unreadable row while salvaging a layer.",
    )
    GDB_PREP_LAYER_COMPLETED = LogDefinition(
        "GDB_PREP_LAYER_COMPLETED",
        DEBUG,
        "trace",
        "State geodatabase prep finished writing a layer.",
    )
    GDB_PREP_COMPLETED = LogDefinition(
        "GDB_PREP_COMPLETED",
        DEBUG,
        "trace",
        "State geodatabase prep completed.",
    )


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


def log_step_timing(
    logger: StructuredLogger,
    *,
    stage_name: str,
    step_name: str,
    elapsed_seconds: float,
    row_count: int | None = None,
    details: dict[str, object] | None = None,
) -> None:
    timing_payload = timing_details(
        elapsed_seconds=elapsed_seconds,
        row_count=row_count,
        extra_details={"step_name": step_name, **(details or {})},
    )
    logger.metric(
        stage_name,
        MetricNames.ELAPSED_SECONDS,
        elapsed_seconds,
        unit="seconds",
        source_package=PACKAGE_NAME,
        details={"step_name": step_name, **(details or {})},
    )
    rows_per_second = timing_payload.get(MetricNames.ROWS_PER_SECOND)
    if rows_per_second is not None:
        logger.metric(
            stage_name,
            MetricNames.ROWS_PER_SECOND,
            rows_per_second,
            unit="rows_per_second",
            source_package=PACKAGE_NAME,
            details={"step_name": step_name, **(details or {})},
        )
    logger.emit(
        LogDefinitions.STEP_TIMING_CAPTURED,
        stage_name=stage_name,
        source_package=PACKAGE_NAME,
        details=timing_payload,
    )
