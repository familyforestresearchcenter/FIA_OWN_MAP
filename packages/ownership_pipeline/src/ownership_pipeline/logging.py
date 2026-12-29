from functools import partial

from shared.src.helpers.logging import (
    PARCEL_COVERAGE_CHANGED,
    STAGE_COMPLETED,
    STAGE_STARTED,
    STEP_TIMING_CAPTURED,
    LoggingSettings,
    MetricNames,
    StructuredLogger,
    coverage_metrics,
    dataframe_metrics,
    default_structured_logger as default_shared_structured_logger,
    log_step_timing as log_shared_step_timing,
    processing_rate,
)


PACKAGE_NAME = "ownership_pipeline"


class LogDefinitions:
    STAGE_STARTED = STAGE_STARTED
    STAGE_COMPLETED = STAGE_COMPLETED
    STEP_TIMING_CAPTURED = STEP_TIMING_CAPTURED
    PARCEL_COVERAGE_CHANGED = PARCEL_COVERAGE_CHANGED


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


log_step_timing = partial(log_shared_step_timing, source_package=PACKAGE_NAME)
