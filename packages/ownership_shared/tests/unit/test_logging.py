import csv

import pandas as pd
import pytest

from ownership_shared.logging import assert_parcel_coverage
from ownership_shared import (
    WARN,
    IssueRegistry,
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


def test_issue_registry_enriches_targeted_issue_events(tmp_path) -> None:
    registry_path = tmp_path / "fixed_issues.csv"
    with registry_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("issue_code", "issue_text", "severity", "resolution", "is_fixed", "notes"),
        )
        writer.writeheader()
        writer.writerow(
            {
                "issue_code": "TARGETED_ISSUE",
                "issue_text": "Targeted diagnostic.",
                "severity": "WARNING",
                "resolution": "Inspect the named input.",
                "is_fixed": "true",
                "notes": "Test registry entry.",
            }
        )

    logger = StructuredLogger(
        settings=LoggingSettings(
            issue_registry_path=registry_path,
            fail_on_unknown_issue_code=True,
            console_output=False,
        )
    )
    logger.emit(
        LogDefinition("TARGETED_ISSUE", WARN, "issue", "Fallback text."),
        stage_name="test",
        details={"input_path": "example.gdb"},
    )

    event = logger.issues["stage"][0]
    assert event["issue_text"] == "Targeted diagnostic."
    assert event["issue_resolution"] == "Inspect the named input."
    assert event["issue_is_fixed"] is True
    assert event["details"]["input_path"] == "example.gdb"


def test_strict_issue_registry_rejects_unknown_issue_codes(tmp_path) -> None:
    registry_path = tmp_path / "fixed_issues.csv"
    registry_path.write_text("issue_code\nKNOWN_ISSUE\n", encoding="utf-8")
    logger = StructuredLogger(
        settings=LoggingSettings(
            issue_registry_path=registry_path,
            fail_on_unknown_issue_code=True,
            console_output=False,
        )
    )

    with pytest.raises(KeyError, match="Unknown issue code"):
        logger.emit(
            LogDefinition("UNKNOWN_ISSUE", WARN, "issue", "Unknown."),
            stage_name="test",
        )


def test_issue_registry_rejects_blank_codes(tmp_path) -> None:
    registry_path = tmp_path / "fixed_issues.csv"
    registry_path.write_text("issue_code,issue_text\n,Missing code\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing issue_code"):
        IssueRegistry.from_csv(registry_path)
