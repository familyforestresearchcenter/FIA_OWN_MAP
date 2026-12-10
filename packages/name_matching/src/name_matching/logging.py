from __future__ import annotations

from ownership_shared.logging import (
    DEBUG,
    WARN,
    LogDefinition,
    MetricNames,
    StructuredLogger,
    default_structured_logger as default_shared_structured_logger,
    timing_details,
)


PACKAGE_NAME = "name_matching"
DIAGNOSTIC_SAMPLE_LIMIT = 25


class LogDefinitions:
    NAME_MATCHING_STARTED = LogDefinition(
        "NAME_MATCHING_STARTED",
        DEBUG,
        "stage_start",
        "Name matching run started.",
    )
    NAME_MATCHING_COMPLETED = LogDefinition(
        "NAME_MATCHING_COMPLETED",
        DEBUG,
        "stage_complete",
        "Name matching run completed.",
    )
    NAME_MATCHING_PROGRESS_CAPTURED = LogDefinition(
        "NAME_MATCHING_PROGRESS_CAPTURED",
        DEBUG,
        "timing",
        "Name matching progress checkpoint captured.",
    )
    UNLABELED_ROWS_PRESENT = LogDefinition(
        "UNLABELED_ROWS_PRESENT",
        WARN,
        "issue",
        "Name matching received rows without class labels and used the unlabeled plan.",
    )
    NAME_MATCHING_TIMING_CAPTURED = LogDefinition(
        "NAME_MATCHING_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "Name matching processing time captured.",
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
        LogDefinitions.NAME_MATCHING_STARTED,
        stage_name="name_matching",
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
        LogDefinitions.NAME_MATCHING_PROGRESS_CAPTURED,
        stage_name="name_matching",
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


def log_run_result(logger: StructuredLogger, result, *, elapsed_seconds: float) -> None:
    ownership_ids: set[str] = set()
    for assignment in result.assignments:
        ownership_ids.add(assignment.ownership_id)
    _log_run_summary(
        logger,
        row_count=len(result.assignments),
        ownership_id_count=len(ownership_ids),
        worker_count=result.worker_count,
        used_parallelism=result.used_parallelism,
        block_count=len(result.plan.blocks),
        family_batch_count=len(result.plan.family_address_batches),
        unlabeled_rows=result.plan.unlabeled_rows,
        elapsed_seconds=elapsed_seconds,
    )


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
    _log_run_summary(
        logger,
        row_count=row_count,
        ownership_id_count=ownership_id_count,
        worker_count=worker_count,
        used_parallelism=used_parallelism,
        block_count=block_count,
        family_batch_count=family_batch_count,
        unlabeled_rows=(),
        elapsed_seconds=elapsed_seconds,
    )


def _log_run_summary(
    logger: StructuredLogger,
    *,
    row_count: int,
    ownership_id_count: int,
    worker_count: int,
    used_parallelism: bool,
    block_count: int,
    family_batch_count: int,
    unlabeled_rows,
    elapsed_seconds: float,
) -> None:
    logger.metric("name_matching", MetricNames.ROW_COUNT, row_count, source_package=PACKAGE_NAME)
    logger.metric("name_matching", MetricNames.WORKER_COUNT, worker_count, source_package=PACKAGE_NAME)
    logger.metric("name_matching", MetricNames.USED_PARALLELISM, used_parallelism, source_package=PACKAGE_NAME)
    logger.metric("name_matching", MetricNames.BLOCK_COUNT, block_count, source_package=PACKAGE_NAME)
    logger.metric(
        "name_matching",
        MetricNames.FAMILY_BATCH_COUNT,
        family_batch_count,
        source_package=PACKAGE_NAME,
    )
    logger.metric(
        "name_matching",
        MetricNames.UNLABELED_ROW_COUNT,
        len(unlabeled_rows),
        source_package=PACKAGE_NAME,
    )
    logger.metric(
        "name_matching",
        MetricNames.OWNERSHIP_ID_COUNT,
        ownership_id_count,
        source_package=PACKAGE_NAME,
    )
    if unlabeled_rows:
        logger.emit(
            LogDefinitions.UNLABELED_ROWS_PRESENT,
            stage_name="name_matching",
            source_package=PACKAGE_NAME,
            details={
                MetricNames.UNLABELED_ROW_COUNT: len(unlabeled_rows),
                "sample_source_ids": [
                    row.source_id
                    for row in unlabeled_rows[:DIAGNOSTIC_SAMPLE_LIMIT]
                ],
            },
        )
    logger.emit(
        LogDefinitions.NAME_MATCHING_COMPLETED,
        stage_name="name_matching",
        source_package=PACKAGE_NAME,
        details={
            MetricNames.ROW_COUNT: row_count,
            MetricNames.OWNERSHIP_ID_COUNT: ownership_id_count,
        },
    )
    logger.emit(
        LogDefinitions.NAME_MATCHING_TIMING_CAPTURED,
        stage_name="name_matching",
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
