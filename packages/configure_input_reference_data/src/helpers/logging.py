from __future__ import annotations

from contextlib import contextmanager
from time import perf_counter
from typing import Iterator, NamedTuple

from shared.src.helpers.logging import (
    DEBUG,
    ERROR,
    LogDefinition,
    StructuredLogger,
    default_structured_logger as default_shared_structured_logger,
    timing_details,
)


PACKAGE_NAME = "configure_input_reference_data"


class LogDefinitions:
    BUNDLE_RESOLUTION_STARTED = LogDefinition(
        "BUNDLE_RESOLUTION_STARTED",
        DEBUG,
        "stage_start",
        "Reference bundle resolution started.",
    )
    BUNDLE_RESOLUTION_COMPLETED = LogDefinition(
        "BUNDLE_RESOLUTION_COMPLETED",
        DEBUG,
        "stage_complete",
        "Reference bundle resolution completed.",
    )
    BUNDLE_RESOLUTION_FAILED = LogDefinition(
        "BUNDLE_RESOLUTION_FAILED",
        ERROR,
        "issue",
        "Reference bundle resolution failed.",
    )
    BUNDLE_TIMING_CAPTURED = LogDefinition(
        "BUNDLE_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "Reference bundle timing captured.",
    )
    NLCD_RESOLUTION_STARTED = LogDefinition(
        "NLCD_RESOLUTION_STARTED",
        DEBUG,
        "stage_start",
        "NLCD resolution started.",
    )
    NLCD_RESOLUTION_COMPLETED = LogDefinition(
        "NLCD_RESOLUTION_COMPLETED",
        DEBUG,
        "stage_complete",
        "NLCD resolution completed.",
    )
    NLCD_RESOLUTION_FAILED = LogDefinition(
        "NLCD_RESOLUTION_FAILED",
        ERROR,
        "issue",
        "NLCD resolution failed.",
    )
    NLCD_TIMING_CAPTURED = LogDefinition(
        "NLCD_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "NLCD resolution timing captured.",
    )
    TCC_RESOLUTION_STARTED = LogDefinition(
        "TCC_RESOLUTION_STARTED",
        DEBUG,
        "stage_start",
        "TCC resolution started.",
    )
    TCC_RESOLUTION_COMPLETED = LogDefinition(
        "TCC_RESOLUTION_COMPLETED",
        DEBUG,
        "stage_complete",
        "TCC resolution completed.",
    )
    TCC_RESOLUTION_FAILED = LogDefinition(
        "TCC_RESOLUTION_FAILED",
        ERROR,
        "issue",
        "TCC resolution failed.",
    )
    TCC_TIMING_CAPTURED = LogDefinition(
        "TCC_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "TCC resolution timing captured.",
    )
    PAD_RESOLUTION_STARTED = LogDefinition(
        "PAD_RESOLUTION_STARTED",
        DEBUG,
        "stage_start",
        "PAD resolution started.",
    )
    PAD_RESOLUTION_COMPLETED = LogDefinition(
        "PAD_RESOLUTION_COMPLETED",
        DEBUG,
        "stage_complete",
        "PAD resolution completed.",
    )
    PAD_RESOLUTION_FAILED = LogDefinition(
        "PAD_RESOLUTION_FAILED",
        ERROR,
        "issue",
        "PAD resolution failed.",
    )
    PAD_TIMING_CAPTURED = LogDefinition(
        "PAD_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "PAD resolution timing captured.",
    )
    DOWNLOAD_STARTED = LogDefinition(
        "DOWNLOAD_STARTED",
        DEBUG,
        "stage_start",
        "Reference bundle download started.",
    )
    DOWNLOAD_COMPLETED = LogDefinition(
        "DOWNLOAD_COMPLETED",
        DEBUG,
        "stage_complete",
        "Reference bundle download completed.",
    )
    DOWNLOAD_FAILED = LogDefinition(
        "DOWNLOAD_FAILED",
        ERROR,
        "issue",
        "Reference bundle download failed.",
    )
    DOWNLOAD_TIMING_CAPTURED = LogDefinition(
        "DOWNLOAD_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "Reference bundle download timing captured.",
    )


class StageEvents(NamedTuple):
    started: LogDefinition
    completed: LogDefinition
    failed: LogDefinition
    timing: LogDefinition


NLCD_EVENTS = StageEvents(
    LogDefinitions.NLCD_RESOLUTION_STARTED,
    LogDefinitions.NLCD_RESOLUTION_COMPLETED,
    LogDefinitions.NLCD_RESOLUTION_FAILED,
    LogDefinitions.NLCD_TIMING_CAPTURED,
)

TCC_EVENTS = StageEvents(
    LogDefinitions.TCC_RESOLUTION_STARTED,
    LogDefinitions.TCC_RESOLUTION_COMPLETED,
    LogDefinitions.TCC_RESOLUTION_FAILED,
    LogDefinitions.TCC_TIMING_CAPTURED,
)

PAD_EVENTS = StageEvents(
    LogDefinitions.PAD_RESOLUTION_STARTED,
    LogDefinitions.PAD_RESOLUTION_COMPLETED,
    LogDefinitions.PAD_RESOLUTION_FAILED,
    LogDefinitions.PAD_TIMING_CAPTURED,
)


class StageResult:
    """Completion details a stage fills in while it runs."""

    def __init__(self) -> None:
        self.row_count: int | None = None
        self.details: dict = {}


@contextmanager
def logged_stage(logger, stage_name: str, events: StageEvents, details: dict) -> Iterator[StageResult]:
    """Emit started, then completed and timing on success or failed on any exception (which is re-raised)."""
    started_at = perf_counter()
    result = StageResult()
    if logger is not None:
        logger.emit(events.started, stage_name=stage_name, source_package=PACKAGE_NAME, details=details)
    try:
        yield result
    except Exception as error:
        if logger is not None:
            logger.emit(
                events.failed,
                stage_name=stage_name,
                source_package=PACKAGE_NAME,
                details={**details, "error_type": type(error).__name__, "error": str(error)},
            )
            logger.flush()
        raise
    if logger is not None:
        logger.emit(
            events.completed,
            stage_name=stage_name,
            source_package=PACKAGE_NAME,
            details={**details, **result.details},
        )
        logger.emit(
            events.timing,
            stage_name=stage_name,
            source_package=PACKAGE_NAME,
            details=timing_details(
                elapsed_seconds=perf_counter() - started_at,
                row_count=result.row_count,
                extra_details=details,
            ),
        )
        logger.flush()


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
