from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys

import pytest


def _load_monitor():
    path = Path(__file__).resolve().parents[4] / "monitor_pipeline_log.py"
    spec = importlib.util.spec_from_file_location("monitor_pipeline_log", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_relay_report_shows_state_and_batch_checkpoint_progress() -> None:
    module = _load_monitor()
    console = "\n".join([
        "2026-10-26 10:00:00,000 [INFO] States found: AL, AZ, DE",
        "2026-10-26 10:00:00,001 [INFO] [AL] extract",
        "[completed] classification | elapsed_seconds=3.00",
        "2026-10-26 10:00:30,000 [INFO] [AL] completed",
        "2026-10-26 10:00:30,001 [INFO] [AL] completed",
        "2026-10-26 10:01:00,000 [INFO] [AZ] extract",
        "2026-10-26 10:01:01,000 [INFO] [AZ] run production",
        "[completed] state_boundary | elapsed_seconds=1.00",
        "[completed] state_input | elapsed_seconds=2.00",
        "[completed] state_input | elapsed_seconds=2.00",
        "[started] classification",
    ])

    actual = module.build_relay_report(console, Path("relay.log"), now=datetime(2026, 10, 26, 10, 2))

    assert "Status: RUNNING" in actual
    assert "1/3 states complete" in actual
    assert "Current state: AZ" in actual
    assert "2/15 production checkpoints complete" in actual
    assert "Phase: production: classification (started)" in actual
    assert "State elapsed: 60 seconds" in actual
    assert "a long operation may still be working" in actual
    assert "not elapsed-time percentages" in actual


@pytest.mark.parametrize("phase", ["extract", "prepare", "upload", "download", "cleanup"])
def test_relay_transfer_phases_do_not_count_as_completed_states(phase: str) -> None:
    module = _load_monitor()
    console = f"[INFO] States found: DE\n[INFO] [DE] {phase}\n[completed] state_packaging\n"

    actual = module.build_relay_report(console, Path("relay.log"))

    assert "0/1 states complete" in actual
    assert "1/15 production checkpoints complete" in actual


def test_relay_state_completion_requires_relay_marker_not_production_completion() -> None:
    module = _load_monitor()
    console = "[INFO] States found: DE\n[INFO] [DE] run production\n[completed] local_run\n"

    actual = module.build_relay_report(console, Path("relay.log"))

    assert "0/1 states complete" in actual
    assert "Status: RUNNING" in actual


@pytest.mark.parametrize("failure", [
    "Traceback (most recent call last):",
    "KeyboardInterrupt",
    "[ERROR] [state_input] STATE_INPUT_FAILED: State input preparation failed",
])
def test_relay_report_keeps_failed_state_incomplete(failure: str) -> None:
    module = _load_monitor()
    console = f"[INFO] States found: DE\n2026-10-26 10:00:00,000 [INFO] [DE] prepare\n{failure}\n"

    actual = module.build_relay_report(console, Path("relay.log"))

    assert "Status: FAILED / INTERRUPTED" in actual
    assert "0/1 states complete" in actual
    assert "State elapsed:" not in actual
    assert "Processing stopped during local input preparation" in actual
    assert "no AWS upload or production run started for DE." in actual
    assert "may still be working" not in actual


@pytest.mark.parametrize("exception_type", ["ValueError", "StateInputError"])
def test_relay_report_shows_identifier_failure_without_private_exception_text(exception_type: str) -> None:
    module = _load_monitor()
    console = "\n".join([
        "[INFO] States found: AL",
        "[INFO] [AL] prepare",
        "Traceback (most recent call last):",
        "ValueError: PRIVATE ATTRIBUTE NOT FOR DISPLAY",
        f"{exception_type}: Parcels_01001.shp contains missing parcel identifiers or FIPS inconsistent with its filename: "
        "missing_fips=0, different_fips=0, missing_apn=7.",
    ])

    actual = module.build_relay_report(console, Path("relay.log"))

    assert "Input validation failed: Parcels_01001.shp; missing APNs=7, missing FIPS=0, mismatched FIPS=0." in actual
    assert "PRIVATE ATTRIBUTE" not in actual
    assert "may still be working" not in actual


def test_relay_report_stops_without_claiming_preparation_failure_in_later_phases() -> None:
    module = _load_monitor()
    console = "[INFO] States found: DE\n[INFO] [DE] run production\nTraceback (most recent call last):\n"

    actual = module.build_relay_report(console, Path("relay.log"))

    assert "Processing stopped; this run is no longer progressing." in actual
    assert "no AWS upload" not in actual
    assert "Input validation failed:" not in actual
    assert "may still be working" not in actual


def test_relay_report_marks_finished_batch_complete() -> None:
    module = _load_monitor()
    console = "[INFO] States found: DE\n[INFO] [DE] completed\n[INFO] Batch completed | states=1\n"

    actual = module.build_relay_report(console, Path("relay.log"))

    assert "Status: COMPLETE" in actual
    assert "1/1 states complete" in actual
    assert "may still be working" not in actual
    assert "Processing stopped" not in actual


def test_empty_relay_report_waits_without_claiming_completion() -> None:
    module = _load_monitor()

    actual = module.build_relay_report("", Path("relay.log"))

    assert "Status: RUNNING" in actual
    assert "0/0 states complete" in actual
    assert "Current state" not in actual


@pytest.mark.parametrize("relay", [False, True])
def test_monitor_cli_supports_existing_json_and_relay_logs(tmp_path: Path, monkeypatch, capsys, relay: bool) -> None:
    module = _load_monitor()
    path = tmp_path / "progress.log"
    path.write_text("[INFO] States found: DE\n" if relay else json.dumps({"run": {"run_id": "synthetic-run"}}), encoding="utf-8")
    argv = ["monitor_pipeline_log.py", str(path)]
    if relay:
        argv.append("--relay")
    monkeypatch.setattr(sys, "argv", argv)

    actual = module.main()

    assert 0 == actual
    output = capsys.readouterr().out
    assert ("0/1 states complete" if relay else "run_id: synthetic-run") in output


@pytest.mark.parametrize("status", ["running", "failed", "complete", "interrupted"])
def test_local_monitor_reports_readiness_without_production_checkpoints(tmp_path: Path, monkeypatch, capsys, status: str) -> None:
    payload = {
        "status": status, "phase": "extract" if status == "running" else "finished",
        "updated_at_utc": "2026-10-26T16:00:00Z",
        "states": {
            "AL": {"status": "failed", "exception_type": "ValueError", "failure_context": {"source_name": "Parcels_01015.shp"}},
            "DE": {"status": "running" if status == "running" else "ready"},
            "AZ": {"status": "pending"},
        },
        "current_state": "DE" if status == "running" else None,
    }
    if status == "complete":
        payload["states"] = {"DE": {"status": "ready"}}
    path = tmp_path / "progress.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["monitor_pipeline_log.py", str(path), "--local-preparation"])

    assert 0 == _load_monitor().main()

    actual = capsys.readouterr().out
    assert f"Status: {status.upper()}" in actual
    assert "production checkpoints" not in actual
    assert "No AWS work is started" in actual
    if status == "running":
        assert "Ready: 0 | Failed: 1 | Total: 3" in actual
        assert "Current state: DE" in actual
        assert "FAILED / INTERRUPTED" not in actual
    elif status != "complete":
        assert "Ready: 1 | Failed: 1 | Total: 3" in actual
        assert "Parcels_01015.shp" in actual


def test_local_monitor_uses_current_log_and_reports_scan_and_probe_progress(preparation_log) -> None:
    module = _load_monitor()
    relay, path, payload = preparation_log
    payload["events"]["DEBUG"] = [
        {
            "issue_code": "GDB_PREP_SCAN_PROGRESS", "timestamp_utc": "2026-10-26T16:00:20Z",
            "details": {"layer_name": "parcels", "rows_assessed": 25, "scope_row_count": 100, "chunks_scanned": 1, "total_chunks": 4},
        },
        {
            "issue_code": "GDB_PREP_WINDOW_PROGRESS", "timestamp_utc": "2026-10-26T16:00:21Z",
            "details": {"layer_name": "parcels", "windows_scanned": 2, "total_windows": 8},
        },
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")
    (path.parent / "AL_input_99999999.json").write_text("{}", encoding="utf-8")
    progress = {
        "status": "running", "phase": "scan", "updated_at_utc": "2026-10-26T16:00:00Z", "current_state": "AL",
        "states": {"AL": {"status": "running", "input_log": str(path.relative_to(relay.parent))}},
    }

    actual = module.build_local_preparation_report(progress, relay)

    assert "25/100 rows assessed" in actual
    assert "Scan chunks: 1/4" in actual
    assert "2/8 windows assessed" in actual
    assert "1/4 imported" in actual
    assert "PRIVATE VALUE" not in actual


def test_local_monitor_explains_first_failure_and_unattempted_states(tmp_path: Path) -> None:
    progress = {
        "status": "failed", "phase": "stopped_on_failure", "current_state": "AL",
        "states": {
            "AL": {
                "status": "failed", "exception_type": "StateInputError",
                "failure_context": {
                    "source_name": "Parcels_01015.shp", "reason": "geometry_repair_changes_footprint",
                    "error_message": "Missing-ID geometry repair changes boundary or area beyond tolerance; manual review is required.",
                    "affected_row_count": 14,
                },
            },
            "AR": {"status": "pending"},
        },
    }

    actual = _load_monitor().build_local_preparation_report(progress, tmp_path / "progress.json")

    assert "Reason: geometry_repair_changes_footprint" in actual
    assert "beyond tolerance" in actual
    assert "Affected rows: 14" in actual
    assert "remaining states were not attempted" in actual
    assert "Ready: 0 | Failed: 1 | Total: 2" in actual


def test_preparation_monitor_displays_safe_failure_details(preparation_log) -> None:
    relay, path, payload = preparation_log
    payload["events"]["ERROR"] = [{
        "issue_code": "STATE_INPUT_FAILED", "timestamp_utc": "2026-10-26T16:00:20Z",
        "details": {
            "reason": "geometry_repair_failed", "error_message": "Missing-ID polygon repair failed.",
            "affected_row_count": 14, "untrusted_payload": "PRIVATE ATTRIBUTE",
        },
    }]
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = _load_monitor().build_preparation_report(relay, "AL")

    assert "Failure reason: geometry_repair_failed" in actual
    assert "Missing-ID polygon repair failed." in actual
    assert "Affected rows: 14" in actual
    assert "PRIVATE ATTRIBUTE" not in actual


def test_preparation_monitor_distinguishes_geometry_failures(preparation_log) -> None:
    relay, path, payload = preparation_log
    payload["events"]["ERROR"] = [{
        "issue_code": "STATE_INPUT_FAILED", "timestamp_utc": "2026-10-26T16:00:20Z",
        "details": {
            "reason": "incompatible_geometry", "affected_row_count": 6,
            "missing_geometry_count": 1, "empty_geometry_count": 2, "incompatible_geometry_count": 3,
        },
    }]
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = _load_monitor().build_preparation_report(relay, "AL")

    assert "Geometry: missing=1 | empty=2 | incompatible=3" in actual


def test_local_monitor_distinguishes_geometry_failures(tmp_path: Path) -> None:
    progress = {
        "status": "failed", "phase": "stopped_on_failure", "current_state": "CO",
        "states": {
            "CO": {
                "status": "failed", "exception_type": "StateInputError",
                "failure_context": {
                    "reason": "incompatible_geometry", "source_name": "ParcelPoints_08014.shp",
                    "affected_row_count": 1, "missing_geometry_count": 0,
                    "empty_geometry_count": 0, "incompatible_geometry_count": 1,
                },
            },
            "CT": {"status": "pending"},
        },
    }

    actual = _load_monitor().build_local_preparation_report(progress, tmp_path / "progress.json")

    assert "Geometry: missing=0 | empty=0 | incompatible=1" in actual
    assert "remaining states were not attempted" in actual


def test_preparation_monitor_reports_unlocated_point_attribute_disposition(preparation_log) -> None:
    relay, path, payload = preparation_log
    payload["events"]["WARN"] = [
        {
            "issue_code": "STATE_INPUT_WARNING", "timestamp_utc": "2026-10-26T16:00:20Z",
            "details": {
                "reason": "unavailable_point_geometry", "missing_geometry_count": 137, "empty_geometry_count": 0,
                "retained_unavailable_geometry_count": 0, "excluded_unavailable_geometry_count": 137,
                "untrusted_payload": "PRIVATE OWNER",
            },
        },
        {
            "issue_code": "STATE_INPUT_WARNING", "timestamp_utc": "2026-10-26T16:00:25Z",
            "details": {
                "reason": "unavailable_point_geometry", "missing_geometry_count": 2, "empty_geometry_count": 1,
                "retained_unavailable_geometry_count": 3, "excluded_unavailable_geometry_count": 0,
            },
        },
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = _load_monitor().build_preparation_report(relay, "AL")

    assert "Point geometry unavailable: missing=139 | empty=1" in actual
    assert "Unlocated point attributes: 3 retained by ID | 137 excluded for missing IDs" in actual
    assert "PRIVATE OWNER" not in actual


def test_preparation_monitor_summarizes_exclusions_without_counting_record_warnings(preparation_log) -> None:
    relay, path, payload = preparation_log
    warnings = [
        {
            "reason": "missing_id_geometry_excluded_record", "source_row_number": 12,
            "excluded_row_count": 100, "untrusted_payload": "PRIVATE OWNER",
        },
        {
            "reason": "missing_id_geometry_excluded", "excluded_row_count": 2,
            "excluded_area_square_metres_estimate": 4046.8564224,
            "unavailable_area_estimate_count": 0,
        },
        {
            "reason": "missing_id_geometry_excluded", "excluded_row_count": 1,
            "excluded_area_square_metres_estimate": 8093.7128448,
            "unavailable_area_estimate_count": 1, "write_rejected_count": 1,
        },
        {"reason": "missing_id_geometry_repaired", "salvaged_collection_count": 1, "write_repaired_count": 2},
        {"reason": "missing_id_geometry_repaired"},
        {"reason": "missing_id_geometry_salvaged_record", "salvaged_collection_count": 100},
    ]
    payload["events"]["WARN"] = [
        {"issue_code": "STATE_INPUT_WARNING", "timestamp_utc": "2026-10-26T16:00:20Z", "details": details}
        for details in warnings
    ]
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = _load_monitor().build_preparation_report(relay, "AL")

    assert "Unrepairable missing-ID polygons excluded: 3" in actual
    assert "Excluded source area estimate: 3.00 acres (invalid geometry; not unique coverage)" in actual
    assert "Excluded parcels without an area estimate: 1" in actual
    assert "Mixed repairs salvaged within preservation guards: 1" in actual
    assert "GDB-write repair outcomes: 2 retained after retry | 1 excluded" in actual
    assert "PRIVATE OWNER" not in actual


@pytest.fixture
def preparation_log(tmp_path: Path):
    directory = tmp_path / "AL"
    directory.mkdir()
    path = directory / "AL_input_20261026T160000000000Z.json"
    payload = {
        "run": {"created_at_utc": "2026-10-26T16:00:00+00:00"},
        "events": {"DEBUG": [], "ERROR": []},
        "metrics": {"state_input": [
            {
                "name": "county_layer_count", "value": 4, "timestamp_utc": "2026-10-26T16:00:00Z",
                "details": {"point_layer_count": 2, "polygon_layer_count": 2},
            },
            {
                "name": "elapsed_seconds", "value": 10, "timestamp_utc": "2026-10-26T16:00:10Z",
                "details": {
                    "step_name": "append_county", "source_name": "ParcelPoints_01001.shp",
                    "layer_name": "Propertypoints",
                },
            },
        ]},
        "owner_value": "PRIVATE VALUE NOT FOR DISPLAY",
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return tmp_path / "relay.log", path, payload


def test_preparation_report_shows_actual_layers_and_last_completion_age(preparation_log) -> None:
    module = _load_monitor()
    relay, _, _ = preparation_log

    actual = module.build_preparation_report(relay, "AL", now=datetime(2026, 10, 26, 16, 0, 40, tzinfo=timezone.utc))

    assert "1/4 imported" in actual
    assert "Points: 1/2 | Polygons: 0/2" in actual
    assert "Last completed file: ParcelPoints_01001.shp" in actual
    assert "Last county completion: 30 seconds ago" in actual
    assert "Last recorded preparation activity: 30 seconds ago" in actual
    assert "PRIVATE VALUE" not in actual


@pytest.mark.parametrize("completed_count", [0, 4])
def test_preparation_report_handles_empty_and_complete_imports(preparation_log, completed_count: int) -> None:
    module = _load_monitor()
    relay, path, payload = preparation_log
    payload["metrics"]["state_input"] = payload["metrics"]["state_input"][:1]
    if completed_count:
        for layer, prefix in (("Propertypoints", "ParcelPoints"), ("parcels", "Parcels")):
            for county in ("01001", "01003"):
                payload["metrics"]["state_input"].append({
                    "name": "elapsed_seconds", "value": 1, "timestamp_utc": "2026-10-26T16:00:10Z",
                    "details": {"step_name": "append_county", "source_name": f"{prefix}_{county}.shp", "layer_name": layer},
                })
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = module.build_preparation_report(relay, "AL")

    assert f"{completed_count}/4 imported" in actual
    assert ("Last completed file:" in actual) == bool(completed_count)


def test_preparation_report_keeps_failed_imports_visible_after_source_cleanup(preparation_log) -> None:
    module = _load_monitor()
    relay, path, payload = preparation_log
    payload["events"]["ERROR"].append({
        "issue_code": "STATE_INPUT_FAILED", "timestamp_utc": "2026-10-26T16:00:30Z",
    })
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = module.build_preparation_report(relay, "AL", now=datetime(2026, 10, 26, 16, 0, 40, tzinfo=timezone.utc))

    assert "1/4 imported" in actual
    assert "Last county completion: 30 seconds ago" in actual
    assert "Last recorded preparation activity: 10 seconds ago" in actual
    assert "Preparation FAILED" in actual


@pytest.mark.parametrize("staged", [False, True])
def test_preparation_report_handles_logs_without_persisted_inventory(preparation_log, tmp_path: Path, staged: bool) -> None:
    module = _load_monitor()
    relay, path, payload = preparation_log
    payload["metrics"]["state_input"] = payload["metrics"]["state_input"][1:]
    source = tmp_path / "source" / "AL"
    payload["events"]["DEBUG"].append({
        "issue_code": "STATE_INPUT_STARTED", "details": {"source_path": str(source)},
    })
    if staged:
        source.mkdir(parents=True)
        for name in ("ParcelPoints_01001.shp", "Parcels_01001.SHP"):
            (source / name).touch()
        (source / "Parcels_01003.shp").mkdir()
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = module.build_preparation_report(relay, "AL")

    assert ("1/2 imported" if staged else "1/? imported") in actual
    assert ("Points: 1/1 | Polygons: 0/1" if staged else "totals unavailable") in actual


def test_preparation_report_does_not_inherit_previous_run_counts(preparation_log) -> None:
    module = _load_monitor()
    relay, _, _ = preparation_log

    actual = module.build_preparation_report(
        relay, "AL", state_started_at=datetime(2026, 10, 26, 17, 0, tzinfo=timezone.utc),
    )

    assert "waiting for this run" in actual
    assert "1/4" not in actual


def test_preparation_report_deduplicates_completions(preparation_log) -> None:
    module = _load_monitor()
    relay, path, payload = preparation_log
    payload["metrics"]["state_input"].append(payload["metrics"]["state_input"][-1])
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = module.build_preparation_report(relay, "AL")

    assert "1/4 imported" in actual


def test_preparation_report_exposes_inconsistent_counts(preparation_log) -> None:
    module = _load_monitor()
    relay, path, payload = preparation_log
    payload["metrics"]["state_input"][0]["value"] = 1
    path.write_text(json.dumps(payload), encoding="utf-8")

    actual = module.build_preparation_report(relay, "AL")

    assert "unavailable" in actual
    assert "inconsistent" in actual


def test_preparation_report_retries_partial_json_then_succeeds(preparation_log, monkeypatch) -> None:
    module = _load_monitor()
    relay, _, payload = preparation_log
    observed = []

    def read_snapshot(path):
        observed.append(path)
        if len(observed) < 3:
            raise json.JSONDecodeError("snapshot being written", "", 0)
        return payload

    monkeypatch.setattr(module, "load_payload", read_snapshot)
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)

    actual = module.build_preparation_report(relay, "AL")

    assert 3 == len(observed)
    assert "1/4 imported" in actual


def test_preparation_report_survives_persistently_incomplete_json(preparation_log, monkeypatch) -> None:
    module = _load_monitor()
    relay, path, _ = preparation_log
    path.write_text('{"metrics":', encoding="utf-8")
    monkeypatch.setattr(module.time, "sleep", lambda seconds: None)

    actual = module.build_preparation_report(relay, "AL")

    assert "unavailable: incomplete log snapshot" in actual
    assert "next refresh" in actual


def test_relay_view_includes_county_progress(preparation_log) -> None:
    module = _load_monitor()
    relay, _, _ = preparation_log
    console = "[INFO] States found: AL\n[INFO] [AL] prepare\n"

    actual = module.build_relay_report(console, relay)

    assert "0/1 states complete" in actual
    assert "0/15 production checkpoints complete" in actual
    assert "1/4 imported" in actual
