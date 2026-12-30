import pandas as pd
import pytest

from shared.src.helpers.logging import assert_parcel_coverage
from shared import (
    WARN,
    LogDefinition,
    LoggingSettings,
    MetricNames,
    StructuredLogger,
    default_structured_logger,
)


def test_default_structured_logger_uses_package_log_path() -> None:
    logger = default_structured_logger(log_name="shared-test", base_dir=".")

    assert isinstance(logger, StructuredLogger)
    assert logger.settings.json_path is not None
    assert logger.settings.json_path.name.startswith("shared-test_")


def test_structured_logger_records_metrics() -> None:
    logger = StructuredLogger()

    logger.metric("shared", MetricNames.ROW_COUNT, 3)

    assert logger.metric_count_by_stage["shared"] == 1
    assert logger.metrics["shared"][0]["name"] == MetricNames.ROW_COUNT
    assert logger.metrics["shared"][0]["value"] == 3


def test_assert_parcel_coverage_passes_when_ids_match_and_records_metrics() -> None:
    logger = StructuredLogger()

    assert_parcel_coverage(logger, "stage", {"a", "b"}, pd.DataFrame({"id": ["a", "b"]}), "id", source_package="pkg")

    assert logger.metric_count_by_stage["stage"] == 2


def test_assert_parcel_coverage_raises_when_ids_change() -> None:
    logger = StructuredLogger()

    with pytest.raises(RuntimeError, match="missing=1 extra=1"):
        assert_parcel_coverage(logger, "stage", {"a", "b"}, pd.DataFrame({"id": ["a", "c"]}), "id", source_package="pkg")


def test_issue_event_carries_definition_fields_without_registry_keys() -> None:
    logger = StructuredLogger(settings=LoggingSettings(console_output=False))
    logger.emit(
        LogDefinition("TARGETED_ISSUE", WARN, "issue", "Targeted diagnostic."),
        stage_name="test",
        details={"input_path": "example.gdb"},
    )

    event = logger.issues["stage"][0]
    assert event["issue_code"] == "TARGETED_ISSUE"
    assert event["issue_text"] == "Targeted diagnostic."
    assert event["message"] == "Targeted diagnostic."
    assert event["level"] == WARN
    assert event["details"]["input_path"] == "example.gdb"
    assert {"issue_resolution", "issue_is_fixed", "issue_notes"}.isdisjoint(event)
