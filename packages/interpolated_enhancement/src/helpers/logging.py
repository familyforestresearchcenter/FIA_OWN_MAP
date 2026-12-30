from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import time
from typing import Iterator

from shared.src.helpers.logging import (
    DEBUG,
    ERROR,
    WARN,
    LogDefinition,
    LoggingSettings,
    MetricNames,
    StructuredLogger,
)


PACKAGE_NAME = "interpolated_enhancement"
PERSIST_EVERY_N_RECORDS = 500


class EnhancementMetricNames(MetricNames):
    PIXEL_COUNT = "pixel_count"
    NODATA_PIXEL_COUNT = "nodata_pixel_count"
    WINDOW_COUNT = "window_count"
    TILE_COUNT = "tile_count"
    PATCH_COUNT = "patch_count"
    HELD_OUT_PIXEL_COUNT = "held_out_pixel_count"
    HOLDOUT_FRACTION = "holdout_fraction"
    GAP_COMPONENT_COUNT = "gap_component_count"


class LogDefinitions:
    STAGE_STARTED = LogDefinition("STAGE_STARTED", DEBUG, "stage_start", "Stage execution started.")
    STAGE_COMPLETED = LogDefinition("STAGE_COMPLETED", DEBUG, "stage_complete", "Stage execution completed.")
    OPERATION_COMPLETED = LogDefinition(
        "OPERATION_COMPLETED", DEBUG, "timing", "Operation completed and its runtime was captured."
    )
    COLLAPSE_PROGRESS = LogDefinition(
        "COLLAPSE_PROGRESS", DEBUG, "trace", "Collapse pass progress captured."
    )
    COLLAPSE_CLASS_MAP_INVALID = LogDefinition(
        "COLLAPSE_CLASS_MAP_INVALID",
        ERROR,
        "issue",
        "Final encoded code payload cannot be mapped to collapsed forest classes. Raised while building the lookup table.",
    )
    COLLAPSE_INPUT_INVALID = LogDefinition(
        "COLLAPSE_INPUT_INVALID", ERROR, "issue",
        "Collapse input raster does not satisfy the encoded raster contract. Includes a missing input and an input equal to the output.",
    )
    COLLAPSE_OUTPUT_EXISTS = LogDefinition(
        "COLLAPSE_OUTPUT_EXISTS", ERROR, "issue",
        "Collapse output already exists. Existing outputs are never replaced implicitly.",
    )
    COLLAPSE_UNMAPPED_VALUES = LogDefinition(
        "COLLAPSE_UNMAPPED_VALUES", ERROR, "issue",
        "Input raster contains nonzero values with no collapsed class. Details list the offending values and pixel counts.",
    )
    COLLAPSE_COUNT_MISMATCH = LogDefinition(
        "COLLAPSE_COUNT_MISMATCH",
        ERROR,
        "issue",
        "Collapsed output counts differ from input counts aggregated by class. The partial output is removed.",
    )
    COLLAPSE_NODATA_MISMATCH = LogDefinition(
        "COLLAPSE_NODATA_MISMATCH", ERROR, "issue",
        "Collapsed output nodata differs from input nodata. The partial output is removed.",
    )
    COLLAPSE_STAGE_FAILED = LogDefinition(
        "COLLAPSE_STAGE_FAILED", ERROR, "issue",
        "Collapse stage failed with an unexpected error. Used when no more specific issue code applies.",
    )
    COLLAPSE_PARTIAL_OUTPUT_REMOVED = LogDefinition(
        "COLLAPSE_PARTIAL_OUTPUT_REMOVED",
        WARN,
        "issue",
        "Incomplete collapse output was removed after a failure. The final output path is only written after verification passes.",
    )
    GAP_SIZES_PROGRESS = LogDefinition(
        "GAP_SIZES_PROGRESS", DEBUG, "trace", "Unknown gap size measurement progress captured."
    )
    VALIDATION_PROGRESS = LogDefinition(
        "VALIDATION_PROGRESS", DEBUG, "trace", "Validation raster tile progress captured."
    )
    GAP_SIZES_STAGE_FAILED = LogDefinition(
        "GAP_SIZES_STAGE_FAILED", ERROR, "issue",
        "Unknown gap size measurement failed with an unexpected error. Used when no more specific issue code applies.",
    )
    VALIDATION_STAGE_FAILED = LogDefinition(
        "VALIDATION_STAGE_FAILED", ERROR, "issue",
        "Validation raster stage failed with an unexpected error. Used when no more specific issue code applies.",
    )
    IDW_STAGE_FAILED = LogDefinition(
        "IDW_STAGE_FAILED", ERROR, "issue",
        "IDW fill stage failed with an unexpected error. Used when no more specific issue code applies.",
    )
    VALIDATION_INPUT_INVALID = LogDefinition(
        "VALIDATION_INPUT_INVALID",
        ERROR,
        "issue",
        "Collapsed raster, window, or size distribution does not satisfy the validation stage contract."
        " Includes a missing input and an input equal to an output.",
    )
    VALIDATION_PARAMETERS_INVALID = LogDefinition(
        "VALIDATION_PARAMETERS_INVALID", ERROR, "issue",
        "Validation stage parameters are out of range. Raised before any output is written.",
    )
    VALIDATION_OUTPUT_EXISTS = LogDefinition(
        "VALIDATION_OUTPUT_EXISTS", ERROR, "issue",
        "Validation stage output already exists. Existing outputs are never replaced implicitly.",
    )
    VALIDATION_INTEGRITY_FAILED = LogDefinition(
        "VALIDATION_INTEGRITY_FAILED",
        ERROR,
        "issue",
        "Validation raster, truth raster, or manifest failed the post-write integrity check. Partial outputs are removed.",
    )
    VALIDATION_UNDERFILLED = LogDefinition(
        "VALIDATION_UNDERFILLED",
        WARN,
        "issue",
        "Achieved held-out fraction is below the tolerated share of the target fraction."
        " Outputs passed integrity checks and scores use the achieved fraction.",
    )
    VALIDATION_PARTIAL_OUTPUT_REMOVED = LogDefinition(
        "VALIDATION_PARTIAL_OUTPUT_REMOVED",
        WARN,
        "issue",
        "Incomplete validation output was removed after a failure. Final output paths are only written after verification passes.",
    )


def build_logging_settings(json_path: Path | None, *, console_output: bool = False) -> LoggingSettings:
    return LoggingSettings(
        json_path=json_path,
        debug_enabled=True,
        console_output=console_output,
        persist_every_n_records=PERSIST_EVERY_N_RECORDS,
    )


def build_structured_logger(json_path: Path | None, *, state_or_region: str = "US") -> StructuredLogger:
    return StructuredLogger(state_or_region=state_or_region, settings=build_logging_settings(json_path))


@contextmanager
def operation_timer(
    logger: StructuredLogger,
    stage_name: str,
    operation_name: str,
    *,
    details: dict[str, object] | None = None,
) -> Iterator[None]:
    """Time one operation with the monotonic clock.

    Success emits a completion event and elapsed metric. Failure records only the elapsed metric and tags the
    exception so the enclosing stage logs the failure exactly once.
    """
    started = time.monotonic()
    try:
        yield
    except Exception as exc:
        elapsed_seconds = time.monotonic() - started
        if not hasattr(exc, "failed_operation"):
            try:
                exc.failed_operation = operation_name  # type: ignore[attr-defined]
            except AttributeError:
                pass
        logger.metric(
            stage_name,
            EnhancementMetricNames.ELAPSED_SECONDS,
            elapsed_seconds,
            unit="seconds",
            source_package=PACKAGE_NAME,
            details={"operation": operation_name, "outcome": "failed"},
        )
        raise
    elapsed_seconds = time.monotonic() - started
    logger.metric(
        stage_name,
        EnhancementMetricNames.ELAPSED_SECONDS,
        elapsed_seconds,
        unit="seconds",
        source_package=PACKAGE_NAME,
        details={"operation": operation_name, "outcome": "completed"},
    )
    logger.emit(
        LogDefinitions.OPERATION_COMPLETED,
        stage_name=stage_name,
        source_package=PACKAGE_NAME,
        details={"operation": operation_name, "elapsed_seconds": elapsed_seconds, **(details or {})},
    )


@contextmanager
def stage_timer(
    logger: StructuredLogger,
    stage_name: str,
    *,
    details: dict[str, object] | None = None,
    default_failure: LogDefinition | None = None,
) -> Iterator[None]:
    """Emit stage start, then a terminal completion or failure event carrying elapsed_seconds, and flush."""
    started = time.monotonic()
    logger.emit(
        LogDefinitions.STAGE_STARTED,
        stage_name=stage_name,
        source_package=PACKAGE_NAME,
        details=details,
    )
    try:
        yield
    except Exception as exc:
        elapsed_seconds = time.monotonic() - started
        definition = getattr(exc, "definition", None) or default_failure or LogDefinitions.COLLAPSE_STAGE_FAILED
        failure_details: dict[str, object] = {
            **getattr(exc, "details", {}),
            "elapsed_seconds": elapsed_seconds,
            "error_type": type(exc).__name__,
            "error": str(exc),
        }
        failed_operation = getattr(exc, "failed_operation", None)
        if failed_operation is not None:
            failure_details["failed_operation"] = failed_operation
        logger.emit(definition, stage_name=stage_name, source_package=PACKAGE_NAME, details=failure_details)
        logger.metric(
            stage_name,
            EnhancementMetricNames.ELAPSED_SECONDS,
            elapsed_seconds,
            unit="seconds",
            source_package=PACKAGE_NAME,
            details={"outcome": "failed"},
        )
        logger.flush()
        raise
    elapsed_seconds = time.monotonic() - started
    logger.metric(
        stage_name,
        EnhancementMetricNames.ELAPSED_SECONDS,
        elapsed_seconds,
        unit="seconds",
        source_package=PACKAGE_NAME,
        details={"outcome": "completed"},
    )
    logger.emit(
        LogDefinitions.STAGE_COMPLETED,
        stage_name=stage_name,
        source_package=PACKAGE_NAME,
        details={"elapsed_seconds": elapsed_seconds, **(details or {})},
    )
    logger.flush()
