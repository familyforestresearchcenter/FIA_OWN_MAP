from __future__ import annotations

import json
from pathlib import Path

import pytest

from interpolated_enhancement.src.helpers.logging import (
    ISSUE_REGISTRY_PATH,
    LogDefinition,
    LogDefinitions,
    build_structured_logger,
    operation_timer,
    stage_timer,
)


def test_every_issue_definition_is_in_registry_with_matching_severity() -> None:
    logger = build_structured_logger(None)
    issue_definitions = [
        value
        for name, value in vars(LogDefinitions).items()
        if isinstance(value, LogDefinition) and value.event_type == "issue"
    ]

    got = {d.code: logger.issue_registry.lookup(d.code).severity for d in issue_definitions}

    expected = {d.code: d.level for d in issue_definitions}
    assert ISSUE_REGISTRY_PATH.is_file()
    assert expected == got


def test_unknown_issue_code_fails_strictly() -> None:
    logger = build_structured_logger(None)
    unknown = LogDefinition("NOT_REGISTERED", "ERROR", "issue", "x")

    with pytest.raises(KeyError):
        logger.emit(unknown, stage_name="s")


def test_stage_and_operation_timers_record_elapsed_and_failure(tmp_path: Path) -> None:
    log_path = tmp_path / "log.json"
    logger = build_structured_logger(log_path)

    with stage_timer(logger, "ok_stage"):
        with operation_timer(logger, "ok_stage", "op"):
            pass
    with pytest.raises(RuntimeError):
        with stage_timer(logger, "bad_stage"):
            with operation_timer(logger, "bad_stage", "boom"):
                raise RuntimeError("boom")

    log = json.loads(log_path.read_text(encoding="utf-8"))
    expected_error = ["COLLAPSE_STAGE_FAILED"]
    got_error = [event["issue_code"] for event in log["events"]["ERROR"]]
    assert expected_error == got_error
    assert "boom" == log["events"]["ERROR"][0]["details"]["failed_operation"]
    assert log["events"]["ERROR"][0]["details"]["elapsed_seconds"] >= 0
    assert all(record["value"] >= 0 for record in log["metrics"]["ok_stage"])
    assert {"elapsed_seconds"} == {record["name"] for record in log["metrics"]["bad_stage"]}
