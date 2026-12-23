from __future__ import annotations

import pytest

from configure_input_reference_data.src.helpers.logging import NLCD_EVENTS, default_structured_logger, logged_stage


def test_logged_stage_emits_started_completed_and_timing(tmp_path) -> None:
    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    with logged_stage(logger, "nlcd", NLCD_EVENTS, {"year": 2024}) as stage:
        stage.row_count = 2
        stage.details = {"asset_count": 2}

    expected = ["NLCD_RESOLUTION_STARTED", "NLCD_RESOLUTION_COMPLETED", "NLCD_TIMING_CAPTURED"]
    assert expected == [event["issue_code"] for event in logger.events]
    assert {"year": 2024, "asset_count": 2}.items() <= logger.events[1]["details"].items()


def test_logged_stage_reraises_and_logs_failure(tmp_path) -> None:
    logger = default_structured_logger(base_dir=tmp_path, debug=True, console_output=False)

    with pytest.raises(RuntimeError, match="boom"):
        with logged_stage(logger, "nlcd", NLCD_EVENTS, {"year": 2024}):
            raise RuntimeError("boom")

    assert ["NLCD_RESOLUTION_FAILED"] == [event["issue_code"] for event in logger.issues["stage"]]


def test_logged_stage_runs_without_a_logger() -> None:
    with logged_stage(None, "nlcd", NLCD_EVENTS, {"year": 2024}) as stage:
        stage.row_count = 1

    assert 1 == stage.row_count
