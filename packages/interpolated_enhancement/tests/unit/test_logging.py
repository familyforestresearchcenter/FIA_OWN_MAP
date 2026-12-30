from __future__ import annotations

import json
from pathlib import Path

import pytest

from interpolated_enhancement.src.helpers.logging import (
    ERROR,
    WARN,
    LogDefinition,
    LogDefinitions,
    build_structured_logger,
    operation_timer,
    stage_timer,
)


def test_every_issue_definition_has_warn_or_error_level_and_a_note() -> None:
    issue_definitions = [
        value
        for value in vars(LogDefinitions).values()
        if isinstance(value, LogDefinition) and value.event_type == "issue"
    ]

    got = {d.code: d.level for d in issue_definitions if d.level not in {WARN, ERROR} or not d.note}

    assert {} == got
    assert issue_definitions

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
