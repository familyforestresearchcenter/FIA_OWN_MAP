from __future__ import annotations

from shared.src.helpers.logging import (
    DEBUG,
    ERROR,
    LogDefinition,
    MetricNames,
    StructuredLogger,
    default_structured_logger as default_shared_structured_logger,
    timing_details,
)

from .keywords.keyword_search_audit import KeywordSearchAudit


PACKAGE_NAME = "ownership_classifier"
DEBUG_RECORD_LIMIT = 25


class LogDefinitions:
    CLASSIFICATION_STARTED = LogDefinition(
        "CLASSIFICATION_STARTED",
        DEBUG,
        "stage_start",
        "Classification batch started.",
    )
    CLASSIFICATION_COMPLETED = LogDefinition(
        "CLASSIFICATION_COMPLETED",
        DEBUG,
        "stage_complete",
        "Classification batch completed.",
    )
    CLASSIFICATION_FAILED = LogDefinition(
        "CLASSIFICATION_FAILED",
        ERROR,
        "issue",
        "Classification batch failed.",
    )
    CLASSIFICATION_TRACE_CAPTURED = LogDefinition(
        "CLASSIFICATION_TRACE_CAPTURED",
        DEBUG,
        "trace",
        "Classification trace captured for a record.",
    )
    CLASSIFICATION_TIMING_CAPTURED = LogDefinition(
        "CLASSIFICATION_TIMING_CAPTURED",
        DEBUG,
        "timing",
        "Classification processing time captured.",
    )
    CLASSIFICATION_PROGRESS_CAPTURED = LogDefinition(
        "CLASSIFICATION_PROGRESS_CAPTURED",
        DEBUG,
        "timing",
        "Classification progress checkpoint captured.",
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


def log_batch_start(
    logger: StructuredLogger,
    *,
    row_count: int,
    chunk_size: int,
    max_workers: int | None,
) -> None:
    logger.emit(
        LogDefinitions.CLASSIFICATION_STARTED,
        stage_name="classification",
        source_package=PACKAGE_NAME,
        details={
            MetricNames.ROW_COUNT: row_count,
            MetricNames.CHUNK_SIZE: chunk_size,
            "requested_max_workers": max_workers,
        },
    )


def keyword_audit_details(audit: KeywordSearchAudit) -> dict[str, object]:
    """Keyword vocabulary and counts only; the audit's cleaned_owner text is PII and is left out."""
    return {
        "matched_keyword_names": list(audit.matched_keyword_names),
        "matched_groups": list(audit.matched_groups),
        "matched_terms": list(audit.matched_terms),
        "match_count": audit.match_count,
        "has_acronym_match": audit.has_acronym_match,
        "multiple_keyword_matches": audit.multiple_keyword_matches,
        "multiple_hard_matches": audit.multiple_hard_matches,
    }


def log_batch_result(
    logger: StructuredLogger,
    batch_result,
    *,
    elapsed_seconds: float,
    keyword_audits: tuple[KeywordSearchAudit | None, ...] = (),
) -> None:
    """keyword_audits aligns with the first DEBUG_RECORD_LIMIT results; None where the hard gate skipped features."""
    logger.metric(
        "classification",
        MetricNames.ROW_COUNT,
        len(batch_result.results),
        source_package=PACKAGE_NAME,
    )
    logger.metric(
        "classification",
        MetricNames.CLASS_DISTRIBUTION,
        batch_result.class_counts,
        source_package=PACKAGE_NAME,
    )
    logger.metric(
        "classification",
        MetricNames.WORKER_COUNT,
        batch_result.worker_count,
        source_package=PACKAGE_NAME,
    )
    logger.metric(
        "classification",
        MetricNames.CHUNK_SIZE,
        batch_result.chunk_size,
        source_package=PACKAGE_NAME,
    )
    logger.metric(
        "classification",
        MetricNames.USED_PARALLELISM,
        batch_result.used_parallelism,
        source_package=PACKAGE_NAME,
    )
    if logger.settings.debug_enabled:
        for index, result in enumerate(batch_result.results[:DEBUG_RECORD_LIMIT]):
            audit = keyword_audits[index] if index < len(keyword_audits) else None
            logger.emit(
                LogDefinitions.CLASSIFICATION_TRACE_CAPTURED,
                stage_name="classification",
                scope="record",
                record_id=result.row.source_id,
                source_package=PACKAGE_NAME,
                details={
                    "source_id": result.row.source_id,
                    "final_class": result.reconciliation.final_class,
                    "decision_source": result.reconciliation.source,
                    "decision_reason": result.reconciliation.reason,
                    "trace": list(result.trace),
                    "keyword_audit": keyword_audit_details(audit) if audit is not None else None,
                },
            )
    logger.emit(
        LogDefinitions.CLASSIFICATION_COMPLETED,
        stage_name="classification",
        source_package=PACKAGE_NAME,
        details={
            MetricNames.ROW_COUNT: len(batch_result.results),
            MetricNames.WORKER_COUNT: batch_result.worker_count,
        },
    )
    logger.emit(
        LogDefinitions.CLASSIFICATION_TIMING_CAPTURED,
        stage_name="classification",
        source_package=PACKAGE_NAME,
        details=timing_details(
            elapsed_seconds=elapsed_seconds,
            row_count=len(batch_result.results),
            extra_details={
                MetricNames.WORKER_COUNT: batch_result.worker_count,
                MetricNames.CHUNK_SIZE: batch_result.chunk_size,
                MetricNames.USED_PARALLELISM: batch_result.used_parallelism,
            },
        ),
    )
    logger.flush()


def log_batch_failed(logger: StructuredLogger, exc: Exception, *, elapsed_seconds: float) -> None:
    logger.emit(
        LogDefinitions.CLASSIFICATION_FAILED,
        stage_name="classification",
        source_package=PACKAGE_NAME,
        details={
            "exception_type": type(exc).__name__,
            "elapsed_seconds": elapsed_seconds,
        },
    )
    logger.flush()


def log_batch_progress(
    logger: StructuredLogger,
    *,
    completed_chunks: int,
    total_chunks: int,
    completed_rows: int,
    total_rows: int,
    worker_count: int,
    chunk_size: int,
    elapsed_seconds: float,
) -> None:
    logger.emit(
        LogDefinitions.CLASSIFICATION_PROGRESS_CAPTURED,
        stage_name="classification",
        source_package=PACKAGE_NAME,
        details={
            "completed_chunks": completed_chunks,
            "total_chunks": total_chunks,
            "completed_rows": completed_rows,
            "total_rows": total_rows,
            "worker_count": worker_count,
            "chunk_size": chunk_size,
            "elapsed_seconds": elapsed_seconds,
            "progress_fraction": (completed_chunks / total_chunks) if total_chunks else 1.0,
        },
    )
    logger.flush()
