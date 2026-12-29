from __future__ import annotations

from contextlib import contextmanager
import time
from pathlib import Path
from typing import Iterator

from shared.src.helpers.logging import (
    DEBUG,
    ERROR,
    LogDefinition,
    LoggingSettings,
    MetricNames,
    StructuredLogger,
    timing_details,
)

PACKAGE_NAME = "ownership_huc_analysis"
ISSUE_REGISTRY_PATH = Path(__file__).resolve().parents[2] / "config" / "issues.csv"
MAX_SAFE_MESSAGE_CHARS = 200


class LogDefinitions:
    STAGE_STARTED = LogDefinition("STAGE_STARTED", DEBUG, "stage_start", "Stage execution started.")
    STAGE_COMPLETED = LogDefinition("STAGE_COMPLETED", DEBUG, "stage_complete", "Stage execution completed.")
    STEP_TIMING_CAPTURED = LogDefinition("STEP_TIMING_CAPTURED", DEBUG, "timing", "Step processing time captured.")


class HucLogDefinitions:
    """Issue and event codes for HUC analysis; issue codes are registered in this package's config\\issues.csv."""

    HUC_STATE_COMPLETED = LogDefinition(
        "HUC_STATE_COMPLETED", DEBUG, "trace", "One state source was selected into the HUC geodatabase.",
    )
    HUC_OUTPUT_EXISTS = LogDefinition("HUC_OUTPUT_EXISTS", ERROR, "issue", "HUC output path already exists.")
    HUC_PARCEL_IDS_REPEAT_ACROSS_STATES = LogDefinition(
        "HUC_PARCEL_IDS_REPEAT_ACROSS_STATES", ERROR, "issue", "Parcel IDs repeat across state sources within one HUC.",
    )
    HUC_NO_PARCELS = LogDefinition("HUC_NO_PARCELS", ERROR, "issue", "No parcels intersect the HUC.")
    HUC_INPUT_INVALID = LogDefinition(
        "HUC_INPUT_INVALID", ERROR, "issue", "HUC extraction input does not satisfy its contract.",
    )
    HUC_STAGE_FAILED = LogDefinition(
        "HUC_STAGE_FAILED", ERROR, "issue", "HUC stage failed with an unexpected error.",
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


class HucError(Exception):
    """Marker for errors this module's callers build themselves; their messages hold counts and codes, never owner data."""


class HucValueError(HucError, ValueError):
    pass


class HucFileExistsError(HucError, FileExistsError):
    pass


def build_huc_logger(json_path: Path | None, registry_path: Path | None = None) -> StructuredLogger:
    """`registry_path` selects the issue registry; pass ISSUE_REGISTRY_PATH for the package's own."""
    return StructuredLogger(
        state_or_region="HUC",
        settings=LoggingSettings(
            json_path=json_path,
            debug_enabled=True,
            console_output=False,
            issue_registry_path=registry_path,
            fail_on_unknown_issue_code=registry_path is not None,
        ),
    )


def fail_stage(
    logger: StructuredLogger,
    stage_name: str,
    definition: LogDefinition,
    exc: Exception,
    details: dict[str, object] | None = None,
) -> Exception:
    """Log one issue event and mark the exception so the stage does not log it twice.

    Only the exception type is logged for errors outside the HucError classes (pandas errors can embed data);
    HucError messages are logged truncated.
    """
    error_details: dict[str, object] = {"error_type": type(exc).__name__}
    if isinstance(exc, HucError):
        error_details["error"] = str(exc)[:MAX_SAFE_MESSAGE_CHARS]
    logger.emit(
        definition,
        stage_name=stage_name,
        source_package=PACKAGE_NAME,
        details={**error_details, **(details or {})},
    )
    exc.issue_logged = True  # type: ignore[attr-defined]
    return exc


@contextmanager
def huc_stage(
    logger: StructuredLogger, stage_name: str, *, details: dict[str, object] | None = None
) -> Iterator[None]:
    """Emit STAGE_STARTED, then STAGE_COMPLETED with elapsed seconds, or one failure event."""
    started = time.monotonic()
    logger.emit(LogDefinitions.STAGE_STARTED, stage_name=stage_name, source_package=PACKAGE_NAME, details=details)
    try:
        yield
    except Exception as exc:
        if not getattr(exc, "issue_logged", False):
            fail_stage(logger, stage_name, HucLogDefinitions.HUC_STAGE_FAILED, exc, details)
        log_step_timing(
            logger, stage_name=stage_name, step_name=f"{stage_name}_total",
            elapsed_seconds=time.monotonic() - started, details={"outcome": "failed"},
        )
        logger.flush()
        raise
    elapsed_seconds = time.monotonic() - started
    log_step_timing(
        logger, stage_name=stage_name, step_name=f"{stage_name}_total",
        elapsed_seconds=elapsed_seconds, details={"outcome": "completed"},
    )
    logger.emit(
        LogDefinitions.STAGE_COMPLETED,
        stage_name=stage_name,
        source_package=PACKAGE_NAME,
        details={"elapsed_seconds": elapsed_seconds, **(details or {})},
    )
    logger.flush()
