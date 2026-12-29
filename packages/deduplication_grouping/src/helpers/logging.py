from __future__ import annotations

from shared.src.helpers.logging import (
    DEBUG,
    LogDefinition,
    MetricNames,
    StructuredLogger,
    default_structured_logger as default_shared_structured_logger,
    timing_details,
)


PACKAGE_NAME = "deduplication_grouping"
STAGE_NAME = "deduplication_grouping"


class LogDefinitions:
    DEDUPLICATION_GROUPING_STARTED = LogDefinition(
        "DEDUPLICATION_GROUPING_STARTED",
        DEBUG,
        "stage_start",
        "Deduplication and grouping run started.",
    )
    DEDUPLICATION_GROUPING_COMPLETED = LogDefinition(
        "DEDUPLICATION_GROUPING_COMPLETED",
        DEBUG,
        "stage_complete",
        "Deduplication and grouping run completed.",
    )
    DEDUPLICATION_GROUPING_PROGRESS_CAPTURED = LogDefinition(
        "DEDUPLICATION_GROUPING_PROGRESS_CAPTURED",
        DEBUG,
        "timing",
        "Deduplication and grouping progress checkpoint captured.",
    )
    DEDUPLICATION_GROUPING_TIMING_CAPTURED = LogDefinition(
        "DEDUPLICATION_GROUPING_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "Deduplication and grouping processing time captured.",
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


def log_run_start(logger: StructuredLogger, *, row_count: int) -> None:
    logger.emit(
        LogDefinitions.DEDUPLICATION_GROUPING_STARTED,
        stage_name=STAGE_NAME,
        source_package=PACKAGE_NAME,
        details={MetricNames.ROW_COUNT: row_count},
    )


def log_run_progress(
    logger: StructuredLogger,
    *,
    completed_items: int,
    total_items: int,
    worker_count: int,
    elapsed_seconds: float,
) -> None:
    logger.emit(
        LogDefinitions.DEDUPLICATION_GROUPING_PROGRESS_CAPTURED,
        stage_name=STAGE_NAME,
        source_package=PACKAGE_NAME,
        details={
            "completed_items": completed_items,
            "total_items": total_items,
            "worker_count": worker_count,
            "elapsed_seconds": elapsed_seconds,
            "progress_fraction": (completed_items / total_items) if total_items else 1.0,
        },
    )
    logger.flush()


def log_columns_run_result(
    logger: StructuredLogger,
    *,
    row_count: int,
    ownership_id_count: int,
    worker_count: int,
    used_parallelism: bool,
    block_count: int,
    family_batch_count: int,
    elapsed_seconds: float,
) -> None:
    for metric_name, value in (
        (MetricNames.ROW_COUNT, row_count),
        (MetricNames.WORKER_COUNT, worker_count),
        (MetricNames.USED_PARALLELISM, used_parallelism),
        (MetricNames.BLOCK_COUNT, block_count),
        (MetricNames.FAMILY_BATCH_COUNT, family_batch_count),
        (MetricNames.OWNERSHIP_ID_COUNT, ownership_id_count),
    ):
        logger.metric(STAGE_NAME, metric_name, value, source_package=PACKAGE_NAME)
    logger.emit(
        LogDefinitions.DEDUPLICATION_GROUPING_COMPLETED,
        stage_name=STAGE_NAME,
        source_package=PACKAGE_NAME,
        details={
            MetricNames.ROW_COUNT: row_count,
            MetricNames.OWNERSHIP_ID_COUNT: ownership_id_count,
        },
    )
    logger.emit(
        LogDefinitions.DEDUPLICATION_GROUPING_TIMING_CAPTURED,
        stage_name=STAGE_NAME,
        source_package=PACKAGE_NAME,
        details=timing_details(
            elapsed_seconds=elapsed_seconds,
            row_count=row_count,
            extra_details={
                MetricNames.WORKER_COUNT: worker_count,
                MetricNames.USED_PARALLELISM: used_parallelism,
            },
        ),
    )
    logger.flush()
