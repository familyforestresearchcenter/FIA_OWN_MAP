import json
import os

import pandas as pd

from ownership_pipeline import LogDefinitions, LoggingSettings, StructuredLogger
from ownership_pipeline.logging import (
    MetricNames,
    coverage_metrics,
    dataframe_metrics,
    default_structured_logger,
    log_step_timing,
    processing_rate,
)


def test_structured_logger_writes_json_payload(tmp_path) -> None:
    log_path = tmp_path / "logs" / "pipeline.json"
    logger = StructuredLogger(settings=LoggingSettings(json_path=log_path, debug_enabled=True, console_output=False))

    logger.emit(LogDefinitions.STAGE_STARTED, stage_name="preprocessing")
    logger.metric("preprocessing", MetricNames.ROW_COUNT, 10)

    payload = json.loads(log_path.read_text(encoding="utf-8"))
    expected_path = (
        str(log_path)
        if os.path.splitdrive(str(log_path))[0].lower() != os.path.splitdrive(os.getcwd())[0].lower()
        else os.path.relpath(log_path, os.getcwd())
    )
    assert payload["run"]["json_path"] == expected_path
    assert payload["summary"]["event_count_by_level"]["DEBUG"] == 1
    assert payload["metrics"]["preprocessing"][0]["name"] == MetricNames.ROW_COUNT


def test_logging_helpers_compute_metrics() -> None:
    frame = pd.DataFrame({"source_id": ["1", "1", None], "owner1": ["A", "B", "C"]})

    metrics = dataframe_metrics(frame, id_col="source_id")

    assert metrics[MetricNames.ROW_COUNT] == 3
    assert metrics[MetricNames.UNIQUE_ID_COUNT] == 1
    assert metrics[MetricNames.NULL_ID_COUNT] == 1
    assert coverage_metrics({"1", "2"}, {"1"}) == {
        MetricNames.MISSING_ID_COUNT: 1,
        MetricNames.EXTRA_ID_COUNT: 0,
    }
    assert processing_rate(10, 2.0) == 5.0


def test_structured_logger_ingests_child_logger_events(tmp_path) -> None:
    parent_path = tmp_path / "logs" / "parent.json"
    child_path = tmp_path / "logs" / "child.json"
    parent = StructuredLogger(settings=LoggingSettings(json_path=parent_path, debug_enabled=True, console_output=False))
    child = StructuredLogger(settings=LoggingSettings(json_path=child_path, debug_enabled=True, console_output=False))

    child.emit(LogDefinitions.STAGE_STARTED, stage_name="classification")
    child.metric("classification", MetricNames.ROW_COUNT, 3)
    parent.ingest(child)

    payload = json.loads(parent_path.read_text(encoding="utf-8"))
    assert payload["summary"]["event_count_by_level"]["DEBUG"] == 1
    assert payload["metrics"]["classification"][0]["value"] == 3
    assert payload["events"]["DEBUG"][0]["run_id"] == payload["run"]["run_id"]


def test_step_timing_logs_only_when_debug_enabled(tmp_path) -> None:
    quiet_logger = default_structured_logger(base_dir=tmp_path / "quiet", debug=False, console_output=False)
    loud_logger = default_structured_logger(base_dir=tmp_path / "loud", debug=True, console_output=False)

    log_step_timing(
        quiet_logger,
        stage_name="classification",
        step_name="classification_total",
        elapsed_seconds=1.25,
        row_count=10,
    )
    quiet_logger.flush()

    log_step_timing(
        loud_logger,
        stage_name="classification",
        step_name="classification_total",
        elapsed_seconds=1.25,
        row_count=10,
    )
    loud_logger.flush()

    quiet_payload = json.loads(quiet_logger.settings.json_path.read_text(encoding="utf-8"))
    loud_payload = json.loads(loud_logger.settings.json_path.read_text(encoding="utf-8"))

    assert quiet_payload["run"]["debug_enabled"] is False
    assert quiet_payload["summary"]["event_count_by_level"]["DEBUG"] == 0
    assert quiet_payload["metrics"]["classification"][0]["name"] == MetricNames.ELAPSED_SECONDS
    assert quiet_payload["metrics"]["classification"][1]["name"] == MetricNames.ROWS_PER_SECOND
    assert loud_payload["run"]["debug_enabled"] is True
    assert loud_payload["metrics"]["classification"][0]["name"] == MetricNames.ELAPSED_SECONDS
    assert loud_payload["metrics"]["classification"][1]["name"] == MetricNames.ROWS_PER_SECOND
    assert any(event["issue_code"] == "STEP_TIMING_CAPTURED" for event in loud_payload["events"]["DEBUG"])
