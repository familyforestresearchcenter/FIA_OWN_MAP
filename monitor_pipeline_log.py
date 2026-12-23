from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time


DEFAULT_STAGE_ORDER = (
    "preprocessing",
    "classification",
    "deduplication_grouping",
    "ownership_overrides",
    "landcover_distribution",
    "final_output",
)

PRODUCTION_CHECKPOINTS = (
    "state_boundary", "state_input", "gdb_prep", "preprocessing_table",
    "preprocessing_finalize", "classification", "deduplication_grouping",
    "ownership_overrides", "join_index_raster", "landcover_crop",
    "landcover_distribution", "final_output_table", "final_output_write",
    "encoded_raster", "state_packaging",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize pipeline structured log progress.")
    parser.add_argument("log_path", help="Path to a structured pipeline log JSON file.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--relay", action="store_true", help="Show batch and state progress from a relay console log.")
    mode.add_argument("--local-preparation", action="store_true", help="Show local-only batch progress from its progress JSON.")
    parser.add_argument(
        "--watch",
        type=float,
        default=None,
        help="Refresh interval in seconds. Omit for a one-time summary.",
    )
    return parser.parse_args()


def load_payload(log_path: Path) -> dict:
    return json.loads(log_path.read_text(encoding="utf-8"))


def flatten_events(payload: dict) -> list[dict]:
    events_by_level = payload.get("events", {})
    events: list[dict] = []
    for records in events_by_level.values():
        for record in records:
            if isinstance(record, dict):
                events.append(record)
    return events


def stage_names(payload: dict) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()

    for stage_name in DEFAULT_STAGE_ORDER:
        seen.add(stage_name)
        names.append(stage_name)

    for stage_name in payload.get("metrics", {}):
        if stage_name not in seen:
            seen.add(stage_name)
            names.append(stage_name)

    for event in flatten_events(payload):
        stage_name = event.get("stage_name")
        if isinstance(stage_name, str) and stage_name and stage_name not in seen:
            seen.add(stage_name)
            names.append(stage_name)

    return names


def latest_metric_value(stage_metrics: list[dict], metric_name: str, step_name: str | None = None):
    latest_value = None
    for record in stage_metrics:
        if record.get("name") != metric_name:
            continue
        details = record.get("details", {})
        if step_name is not None and details.get("step_name") != step_name:
            continue
        latest_value = record.get("value")
    return latest_value


def stage_summary(payload: dict, stage_name: str) -> dict[str, object]:
    stage_events = []
    for event in flatten_events(payload):
        if event.get("stage_name") == stage_name:
            stage_events.append(event)

    started = False
    completed = False
    timing_event_count = 0
    last_timestamp = None
    latest_progress = None
    for event in stage_events:
        issue_code = event.get("issue_code")
        if issue_code == "STAGE_STARTED":
            started = True
        elif issue_code == "STAGE_COMPLETED":
            completed = True
        elif issue_code == "STEP_TIMING_CAPTURED":
            timing_event_count += 1
        elif issue_code == "CLASSIFICATION_PROGRESS_CAPTURED":
            latest_progress = event.get("details")
        timestamp = event.get("timestamp_utc")
        if isinstance(timestamp, str):
            last_timestamp = timestamp

    stage_metrics = payload.get("metrics", {}).get(stage_name, [])
    row_count = latest_metric_value(stage_metrics, "row_count")
    elapsed_seconds = latest_metric_value(stage_metrics, "elapsed_seconds")
    rows_per_second = latest_metric_value(stage_metrics, "rows_per_second")
    has_metrics = bool(stage_metrics)

    return {
        "stage_name": stage_name,
        "started": started,
        "completed": completed,
        "has_metrics": has_metrics,
        "timing_event_count": timing_event_count,
        "row_count": row_count,
        "elapsed_seconds": elapsed_seconds,
        "rows_per_second": rows_per_second,
        "last_timestamp": last_timestamp,
        "latest_progress": latest_progress,
    }


def format_status(summary: dict[str, object]) -> str:
    if summary["completed"]:
        return "completed"
    if summary["started"] or summary["has_metrics"] or summary["timing_event_count"]:
        return "running"
    return "pending"


def format_number(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}"
    if isinstance(value, int):
        return f"{value:,}"
    return str(value)


def build_report(payload: dict, log_path: Path) -> str:
    run = payload.get("run", {})
    summary = payload.get("summary", {})

    lines = [
        f"log_path: {log_path}",
        f"run_id: {run.get('run_id', '-')}",
        f"state_or_region: {run.get('state_or_region', '-')}",
        f"debug_enabled: {run.get('debug_enabled', '-')}",
        f"event_count_by_level: {summary.get('event_count_by_level', {})}",
        "",
        "stage | status | rows | elapsed_seconds | rows_per_second | timing_events | progress",
        "--- | --- | ---: | ---: | ---: | ---: | ---",
    ]

    for name in stage_names(payload):
        stage = stage_summary(payload, name)
        progress = stage.get("latest_progress")
        progress_text = "-"
        if isinstance(progress, dict):
            completed_chunks = progress.get("completed_chunks")
            total_chunks = progress.get("total_chunks")
            completed_rows = progress.get("completed_rows")
            total_rows = progress.get("total_rows")
            if completed_chunks is not None and total_chunks is not None:
                progress_text = f"{completed_chunks}/{total_chunks} chunks"
                if completed_rows is not None and total_rows is not None:
                    progress_text += f", {completed_rows}/{total_rows} rows"
        lines.append(
            " | ".join(
                [
                    stage["stage_name"],
                    format_status(stage),
                    format_number(stage["row_count"]),
                    format_number(stage["elapsed_seconds"]),
                    format_number(stage["rows_per_second"]),
                    format_number(stage["timing_event_count"]),
                    progress_text,
                ]
            )
        )

    return "\n".join(lines)


def _progress_bar(completed: int, total: int) -> str:
    filled = 24 * completed // total if total else 0
    return f"[{'=' * filled}{'-' * (24 - filled)}] {completed}/{total}"


def build_preparation_report(
    relay_log: Path, state: str, *, state_started_at: datetime | None = None, now: datetime | None = None,
    input_log_path: Path | None = None,
) -> str:
    candidates = [input_log_path] if input_log_path is not None else sorted((relay_log.parent / state).glob(f"{state}_input_*.json"))
    if not candidates:
        return "County preparation: waiting for its structured input log."
    input_log = candidates[-1]
    for attempt in range(3):
        try:
            payload = load_payload(input_log)
            break
        except json.JSONDecodeError:
            if attempt == 2:
                return "County progress unavailable: incomplete log snapshot; retrying on the next refresh."
            time.sleep(0.05)
        except OSError as error:
            return f"County progress unavailable: cannot read input log ({type(error).__name__})."
    if not isinstance(payload, dict):
        return "County progress unavailable: input log is not a JSON object."
    created_at = payload.get("run", {}).get("created_at_utc")
    if state_started_at is not None:
        if created_at is None:
            return "County progress unavailable: input log has no run timestamp."
        if datetime.fromisoformat(created_at.replace("Z", "+00:00")) < state_started_at.astimezone(timezone.utc):
            return "County preparation: waiting for this run's structured input log."

    metrics = payload.get("metrics", {}).get("state_input", [])
    completed = {}
    inventory = None
    for record in metrics:
        details = record.get("details", {})
        if record.get("name") == "county_layer_count":
            inventory = {
                "total": record["value"],
                "points": details["point_layer_count"],
                "polygons": details["polygon_layer_count"],
            }
        elif record.get("name") == "elapsed_seconds" and details.get("step_name") == "append_county":
            completed[details["source_name"]] = record

    events = flatten_events(payload)
    passthrough = any(
        event.get("issue_code") == "STATE_INPUT_COMPLETED" and event.get("details", {}).get("compiled") is False
        for event in events
    )
    if inventory is None and not passthrough:
        starts = [event for event in events if event.get("issue_code") == "STATE_INPUT_STARTED"]
        source = Path(starts[-1]["details"]["source_path"]) if starts else None
        if source is not None and source.is_dir() and source.suffix.lower() != ".gdb":
            names = [
                match[1].lower()
                for path in source.iterdir()
                if path.is_file()
                and (match := re.fullmatch(r"(Parcels|ParcelPoints)_\d{5}\.shp", path.name, re.IGNORECASE))
            ]
            inventory = {
                "total": len(names), "points": names.count("parcelpoints"), "polygons": names.count("parcels"),
            }

    point_count = sum(record["details"].get("layer_name") == "Propertypoints" for record in completed.values())
    polygon_count = sum(record["details"].get("layer_name") == "parcels" for record in completed.values())
    if inventory is None and passthrough:
        lines = ["Canonical state GDB: county import not required."]
    elif inventory is None:
        lines = [
            f"County layers: {len(completed)}/? imported",
            f"Points: {point_count}/? | Polygons: {polygon_count}/?",
            "Layer totals unavailable: this older log has no inventory and its inputs are no longer staged.",
        ]
    elif (
        any(type(value) is not int or value < 0 for value in inventory.values())
        or inventory["points"] + inventory["polygons"] != inventory["total"]
        or point_count > inventory["points"] or polygon_count > inventory["polygons"]
    ):
        return "County progress unavailable: layer counts are inconsistent with the recorded inventory."
    else:
        lines = [
            f"County layers {_progress_bar(len(completed), inventory['total'])} imported",
            f"Points: {point_count}/{inventory['points']} | Polygons: {polygon_count}/{inventory['polygons']}",
        ]
    current_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if completed:
        last = max(completed.values(), key=lambda record: record["timestamp_utc"])
        age = max(0, int((current_time - datetime.fromisoformat(last["timestamp_utc"].replace("Z", "+00:00"))).total_seconds()))
        lines.append(f"Last completed file: {last['details']['source_name']}")
        lines.append(f"Last county completion: {age:,} seconds ago")
    timestamps = [record["timestamp_utc"] for record in [*metrics, *events] if record.get("timestamp_utc")]
    if timestamps:
        latest = max(datetime.fromisoformat(timestamp.replace("Z", "+00:00")) for timestamp in timestamps)
        age = max(0, int((current_time - latest).total_seconds()))
        lines.append(f"Last recorded preparation activity: {age:,} seconds ago")
    unlocated_points = [
        event["details"] for event in events
        if event.get("issue_code") == "STATE_INPUT_WARNING"
        and event.get("details", {}).get("reason") == "unavailable_point_geometry"
    ]
    if unlocated_points:
        missing = sum(details["missing_geometry_count"] for details in unlocated_points)
        empty = sum(details["empty_geometry_count"] for details in unlocated_points)
        retained = sum(details["retained_unavailable_geometry_count"] for details in unlocated_points)
        excluded = sum(details["excluded_unavailable_geometry_count"] for details in unlocated_points)
        lines.append(f"Point geometry unavailable: missing={missing:,} | empty={empty:,}")
        lines.append(f"Unlocated point attributes: {retained:,} retained by ID | {excluded:,} excluded for missing IDs")
    excluded_parcels = [
        event["details"] for event in events
        if event.get("issue_code") == "STATE_INPUT_WARNING"
        and event.get("details", {}).get("reason") == "missing_id_geometry_excluded"
    ]
    if excluded_parcels:
        excluded_count = sum(details["excluded_row_count"] for details in excluded_parcels)
        area = sum(details["excluded_area_square_metres_estimate"] for details in excluded_parcels)
        unavailable = sum(details["unavailable_area_estimate_count"] for details in excluded_parcels)
        lines.append(f"Unrepairable missing-ID polygons excluded: {excluded_count:,}")
        lines.append(f"Excluded source area estimate: {area / 4046.8564224:,.2f} acres (invalid geometry; not unique coverage)")
        if unavailable:
            lines.append(f"Excluded parcels without an area estimate: {unavailable:,}")
    salvaged_count = sum(
        event["details"].get("salvaged_collection_count", 0) for event in events
        if event.get("issue_code") == "STATE_INPUT_WARNING"
        and event.get("details", {}).get("reason") == "missing_id_geometry_repaired"
    )
    if salvaged_count:
        lines.append(f"Mixed repairs salvaged within preservation guards: {salvaged_count:,}")
    write_repaired = sum(
        event["details"].get("write_repaired_count", 0) for event in events
        if event.get("issue_code") == "STATE_INPUT_WARNING"
        and event.get("details", {}).get("reason") == "missing_id_geometry_repaired"
    )
    write_rejected = sum(details.get("write_rejected_count", 0) for details in excluded_parcels)
    if write_repaired or write_rejected:
        lines.append(f"GDB-write repair outcomes: {write_repaired:,} retained after retry | {write_rejected:,} excluded")
    failures = [event for event in events if event.get("issue_code") == "STATE_INPUT_FAILED"]
    if failures:
        lines.append("Preparation FAILED; the last completion is not a successful state result.")
        failure = max(failures, key=lambda event: event["timestamp_utc"]).get("details", {})
        if failure.get("reason"):
            lines.append(f"Failure reason: {failure['reason']}")
        if failure.get("error_message"):
            lines.append(failure["error_message"])
        if "affected_row_count" in failure:
            lines.append(f"Affected rows: {failure['affected_row_count']}")
        if "missing_geometry_count" in failure:
            lines.append(
                f"Geometry: missing={failure['missing_geometry_count']} | "
                f"empty={failure.get('empty_geometry_count', 'unknown')} | "
                f"incompatible={failure.get('incompatible_geometry_count', 'unknown')}"
            )
    scans = [event for event in events if event.get("issue_code") == "GDB_PREP_SCAN_PROGRESS"]
    if scans:
        latest = max(scans, key=lambda event: event["timestamp_utc"])["details"]
        lines.append(
            f"GDB scan {latest['layer_name']}: "
            f"{_progress_bar(latest['rows_assessed'], latest['scope_row_count'])} rows assessed"
        )
        lines.append(f"Scan chunks: {latest['chunks_scanned']}/{latest['total_chunks']}")
    windows = [event for event in events if event.get("issue_code") == "GDB_PREP_WINDOW_PROGRESS"]
    if windows:
        latest = max(windows, key=lambda event: event["timestamp_utc"])["details"]
        lines.append(
            f"Corruption probes {latest['layer_name']}: "
            f"{_progress_bar(latest['windows_scanned'], latest['total_windows'])} windows assessed"
        )
    return "\n".join(lines)


def build_local_preparation_report(payload: dict, log_path: Path, *, now: datetime | None = None) -> str:
    states = payload["states"]
    ready = [state for state, entry in states.items() if entry["status"] == "ready"]
    failed = [state for state, entry in states.items() if entry["status"] == "failed"]
    lines = [
        f"Local preparation: {log_path}",
        f"Status: {payload['status'].upper()}",
        f"Assessed {_progress_bar(len(ready) + len(failed), len(states))} states",
        f"Ready: {len(ready)} | Failed: {len(failed)} | Total: {len(states)}",
        f"Phase: {payload['phase']}",
    ]
    if payload["status"] == "running":
        updated = datetime.fromisoformat(payload["updated_at_utc"].replace("Z", "+00:00"))
        age = max(0, int(((now or datetime.now(timezone.utc)) - updated).total_seconds()))
        lines.append(f"Last batch update: {age:,} seconds ago; county/scan activity is shown below.")
    if failed:
        lines.append(f"Failed states: {', '.join(failed)}")
        for state in failed:
            context = states[state].get("failure_context", {})
            lines.append(f"  {state}: {states[state]['exception_type']} | {context.get('source_name', 'see state input log')}")
            if context.get("phase"):
                lines.append(f"  During: {context['phase']}")
            if context.get("reason"):
                lines.append(f"  Reason: {context['reason']}")
            if context.get("error_message"):
                lines.append(f"  {context['error_message']}")
            if "affected_row_count" in context:
                lines.append(f"  Affected rows: {context['affected_row_count']}")
            if "missing_geometry_count" in context:
                lines.append(
                    f"  Geometry: missing={context['missing_geometry_count']} | "
                    f"empty={context.get('empty_geometry_count', 'unknown')} | "
                    f"incompatible={context.get('incompatible_geometry_count', 'unknown')}"
                )
        if payload["phase"] == "stopped_on_failure":
            lines.append("Batch stopped at the first state failure; remaining states were not attempted.")
    state = payload.get("current_state")
    if state:
        lines.append(f"Current state: {state}")
        if payload["phase"] in ("prepare", "scan", "checksum") and states[state].get("input_log"):
            input_log = (log_path.parent / states[state]["input_log"]).resolve()
            if not input_log.is_relative_to(log_path.parent.resolve()):
                raise ValueError("Local preparation input log must be inside the batch output directory.")
            lines.append(build_preparation_report(log_path, state, now=now, input_log_path=input_log))
    lines.extend(["", "No AWS work is started by this local-only batch."])
    return "\n".join(lines)


def build_relay_report(console_text: str, log_path: Path, *, now: datetime | None = None) -> str:
    states: list[str] = []
    completed_states: set[str] = set()
    completed_checkpoints: set[str] = set()
    current_state = None
    state_started_at = None
    phase = "waiting for state inventory"
    failed = False
    batch_completed = False
    input_failure = None
    for line in console_text.splitlines():
        inventory = re.search(r"\[INFO\] States found: ([A-Z, ]+)$", line)
        if inventory:
            states = inventory[1].split(", ")
        action = re.search(
            r"\[INFO\] \[([A-Z]{2})\] (extract|prepare|upload|run production|download|cleanup|completed)$",
            line,
        )
        if action:
            state, phase = action.groups()
            if state != current_state:
                current_state = state
                completed_checkpoints.clear()
                state_started_at = None
                timestamp = re.match(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}", line)
                if timestamp:
                    state_started_at = datetime.strptime(timestamp[0], "%Y-%m-%d %H:%M:%S,%f")
            if phase == "completed":
                completed_states.add(state)
        checkpoint = re.match(r"\[(started|completed)\] ([a-z_]+)(?:\s|$)", line)
        if checkpoint and current_state and checkpoint[2] in PRODUCTION_CHECKPOINTS:
            if checkpoint[1] == "completed":
                completed_checkpoints.add(checkpoint[2])
            phase = f"production: {checkpoint[2]} ({checkpoint[1]})"
        if (
            line.startswith("Traceback (most recent call last):")
            or line.strip() == "KeyboardInterrupt"
            or re.search(r"\[ERROR\] \[state_input\] STATE_INPUT_FAILED:", line)
        ):
            failed = True
        identifier_failure = re.fullmatch(
            r"(?:ValueError|StateInputError): ((?:Parcels|ParcelPoints)_\d{5}\.shp) contains missing parcel identifiers "
            r"or FIPS inconsistent with its filename: missing_fips=(\d+), different_fips=(\d+), missing_apn=(\d+)\.",
            line, re.IGNORECASE,
        )
        if identifier_failure:
            source, missing_fips, different_fips, missing_apn = identifier_failure.groups()
            input_failure = (
                f"Input validation failed: {source}; missing APNs={missing_apn}, "
                f"missing FIPS={missing_fips}, mismatched FIPS={different_fips}."
            )
        if "[INFO] Batch completed | states=" in line:
            batch_completed = True

    completed = len(completed_states.intersection(states))
    status = "FAILED / INTERRUPTED" if failed else "COMPLETE" if batch_completed else "RUNNING"
    lines = [
        f"Relay log: {log_path}",
        f"Status: {status}",
        f"Batch {_progress_bar(completed, len(states))} states complete",
    ]
    if current_state:
        lines.extend([
            f"Current state: {current_state}",
            f"State {_progress_bar(len(completed_checkpoints), len(PRODUCTION_CHECKPOINTS))} production checkpoints complete",
            f"Phase: {phase}",
        ])
        if state_started_at is not None and not failed and not batch_completed and phase != "completed":
            elapsed = max(0, int(((now or datetime.now()) - state_started_at).total_seconds()))
            lines.append(f"State elapsed: {elapsed:,} seconds")
        if phase == "prepare":
            lines.append(build_preparation_report(log_path, current_state, state_started_at=state_started_at, now=now))
    if log_path.exists():
        current_time = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        last_write = datetime.fromtimestamp(log_path.stat().st_mtime, timezone.utc)
        age = max(0, int((current_time - last_write).total_seconds()))
        lines.append(f"Console last updated: {age:,} seconds ago")
    if failed:
        if phase == "prepare" and current_state:
            lines.append(
                f"Processing stopped during local input preparation; "
                f"no AWS upload or production run started for {current_state}."
            )
        else:
            lines.append("Processing stopped; this run is no longer progressing.")
        if input_failure is not None:
            lines.append(input_failure)
    elif not batch_completed:
        lines.append("No recent completion is not proof of a stall; a long operation may still be working.")
    lines.extend(["", "Bars count completed states/checkpoints, not elapsed-time percentages."])
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    log_path = Path(args.log_path)

    if not log_path.exists():
        raise FileNotFoundError(f"Structured log does not exist: {log_path}")

    while True:
        if args.relay:
            report = build_relay_report(log_path.read_text(encoding="utf-8", errors="replace"), log_path)
        elif args.local_preparation:
            report = build_local_preparation_report(load_payload(log_path), log_path)
        else:
            report = build_report(load_payload(log_path), log_path)
        if args.watch is not None:
            print("\x1bc", end="")
        print(report, flush=True)
        if args.watch is None:
            return 0
        time.sleep(max(args.watch, 0.1))


if __name__ == "__main__":
    raise SystemExit(main())
