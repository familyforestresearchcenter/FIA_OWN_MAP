from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import re
import sys
from time import perf_counter


REPO_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = REPO_ROOT / "outputs"
INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
SEVEN_ZIP = Path(r"C:\Program Files\7-Zip\7z.exe")
SKIPPED_STATES = {"AK", "HI"}

for package_name in ("ownership_pipeline", "ownership_classifier", "name_matching", "ownership_shared"):
    sys.path.insert(0, str(REPO_ROOT / "packages" / package_name / "src"))
sys.path.insert(0, str(REPO_ROOT / "packages"))  # flat packages (input_parcels) import from the packages root

from input_parcels import (  # noqa: E402
    find_gdb_skip_ranges, load_prepared_gdb_manifest, prepare_state_gdb, prepared_input_provenance,
    state_input_failure_details, write_prepared_gdb_manifest,
)
from input_parcels.log_events import LogDefinitions, PACKAGE_NAME, log_step_timing  # noqa: E402
from ownership_pipeline import LoggingSettings, StructuredLogger  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Upload state GDBs to AWS one at a time and pull results back.")
    parser.add_argument(
        "--year", type=int, required=True,
        help="Select the intake archive, local output directory, and remote prepared reference paths.",
    )
    parser.add_argument("--gdb-archive", type=Path, default=None, help="Defaults to INPUTS\\State_GDBs\\<year>.7z.")
    parser.add_argument("--start-state")
    parser.add_argument("--host")
    parser.add_argument("--key", type=Path, default=os.environ.get("OWNERSHIP_AWS_KEY"), help="SSH key; defaults to OWNERSHIP_AWS_KEY.")
    parser.add_argument("--profile", default="dev")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--max-classification-workers", type=int, default=None)
    parser.add_argument("--prepare-only", action="store_true", help="Prepare and scan every selected state locally; never contact AWS.")
    parser.add_argument(
        "--prepared-gdb-root", type=Path, default=None,
        help="Persistent prepared inputs: output root with --prepare-only, required ready intake otherwise.",
    )
    args = parser.parse_args()
    if args.key is None and not args.prepare_only:
        parser.error("--key (or OWNERSHIP_AWS_KEY) is required unless --prepare-only is set.")
    return args


def run(command: str, logger: logging.Logger) -> None:
    logger.info("$ %s", command)
    subprocess.run(command, shell=True, check=True)


def quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def discover_host(profile: str, region: str) -> str:
    import boto3

    ec2 = boto3.Session(profile_name=profile, region_name=region).client("ec2")
    response = ec2.describe_instances(Filters=[{"Name": "tag:Name", "Values": ["FIA_Ownership_Map"]}])
    for reservation in response.get("Reservations", []):
        for instance in reservation.get("Instances", []):
            if instance.get("State", {}).get("Name") != "running":
                continue
            host = instance.get("PublicDnsName") or instance.get("PublicIpAddress")
            if host:
                return host
    raise RuntimeError("No running EC2 instance with tag Name=FIA_Ownership_Map and a public host was found.")


def list_archive_states(archive_path: Path) -> list[str]:
    result = subprocess.run(
        [str(SEVEN_ZIP), "l", "-slt", str(archive_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    states: dict[str, str] = {}
    for line in result.stdout.splitlines():
        if not line.startswith("Path = "):
            continue
        name = Path(line.removeprefix("Path = ")).parts[0]
        if not re.fullmatch(r"[A-Za-z]{2}(?:\.gdb)?", name, re.IGNORECASE):
            continue
        state = Path(name).stem.upper()
        if state in states and states[state] != name:
            raise ValueError(f"Archive contains multiple input layouts for state {state}.")
        states[state] = name
    return sorted(states)


def extract_state_gdb(archive_path: Path, state: str, extract_root: Path) -> Path:
    subprocess.run(
        [str(SEVEN_ZIP), "x", str(archive_path), f"-o{extract_root}", f"{state}.gdb\\*", f"{state}\\*"],
        check=True,
        capture_output=True,
        text=True,
    )
    candidates = [path for path in (extract_root / f"{state}.gdb", extract_root / state) if path.is_dir()]
    if len(candidates) != 1:
        raise ValueError(f"Expected exactly one extracted input directory for state {state}.")
    return candidates[0]


def prepare_local_states(
    archive_path: Path, states: list[str], prepared_root: Path, output_year_root: Path,
    *, year: int, logger: logging.Logger,
) -> int:
    prepared_root = prepared_root.resolve()
    prepared_root.mkdir(parents=True, exist_ok=True)
    provenance = prepared_input_provenance(archive_path)
    progress_path = output_year_root / f"local_preparation_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
    started = perf_counter()
    progress = {
        "year": year, "status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "states": {state: {"status": "pending"} for state in states},
        "current_state": None, "phase": "starting",
    }

    def save_progress() -> None:
        progress["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        progress["elapsed_seconds"] = perf_counter() - started
        temporary = progress_path.with_suffix(".tmp")
        temporary.write_text(json.dumps(progress, indent=2), encoding="utf-8")
        temporary.replace(progress_path)

    save_progress()
    logger.info("Local preparation only; no AWS discovery, SSH, upload, or production.")
    logger.info("Local progress log: %s", progress_path)
    try:
        for state in states:
            entry = progress["states"][state]
            progress["current_state"] = state
            progress["phase"] = "validate_cached"
            entry.update(status="running", started_at_utc=datetime.now(timezone.utc).isoformat())
            state_started = perf_counter()
            local_state_root = output_year_root / state
            local_state_root.mkdir(parents=True, exist_ok=True)
            input_log = local_state_root / f"{state}_input_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json"
            entry["input_log"] = str(input_log.relative_to(output_year_root))
            prep_logger = StructuredLogger(
                state_or_region=state,
                settings=LoggingSettings(
                    json_path=input_log, debug_enabled=True, console_output=True,
                    issue_registry_path=REPO_ROOT / "config" / "fixed_issues.csv",
                    fail_on_unknown_issue_code=True,
                ),
            )
            prep_logger.flush()
            save_progress()
            destination = prepared_root / state
            try:
                if destination.exists():
                    manifest = load_prepared_gdb_manifest(
                        destination / f"{state}.gdb", destination / "prepared_input.json",
                        year=year, provenance=provenance,
                    )
                    entry["reused"] = True
                else:
                    with tempfile.TemporaryDirectory(prefix=f"local_input_{year}_{state}_") as extracted:
                        progress["phase"] = "extract"
                        save_progress()
                        source = extract_state_gdb(archive_path, state, Path(extracted))
                        with tempfile.TemporaryDirectory(prefix=f".{state}_ready_", dir=prepared_root) as staging:
                            staged_state = Path(staging) / state
                            staged_state.mkdir()
                            staged_gdb = staged_state / f"{state}.gdb"
                            progress["phase"] = "prepare"
                            save_progress()
                            prepared = prepare_state_gdb(source, staged_gdb, logger=prep_logger)
                            if prepared != staged_gdb:
                                progress["phase"] = "copy"
                                save_progress()
                                shutil.copytree(prepared, staged_gdb)
                            progress["phase"] = "scan"
                            save_progress()
                            skip_ranges = find_gdb_skip_ranges(staged_gdb, logger=prep_logger)
                            progress["phase"] = "checksum"
                            save_progress()
                            manifest = write_prepared_gdb_manifest(
                                staged_gdb, staged_state / "prepared_input.json",
                                year=year, skip_ranges=skip_ranges, provenance=provenance,
                            )
                            staged_state.rename(destination)
                    entry["reused"] = False
                entry.update(
                    status="ready", feature_counts=manifest["feature_counts"],
                    skipped_row_count=sum(stop - start for ranges in manifest["skip_ranges"].values() for start, stop in ranges),
                )
                logger.info("[%s] ready", state)
            except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
                entry.update(status="failed", exception_type=type(error).__name__)
                failures = [event for event in prep_logger.events if event["issue_code"] == "STATE_INPUT_FAILED"]
                if failures:
                    entry["failure_context"] = {
                        key: value for key, value in failures[-1]["details"].items()
                        if key in (
                            "county_fips", "source_name", "layer_name", "reason", "error_message", "affected_row_count",
                            "invalid_geometry_count", "invalid_geometry_reasons", "missing_geometry_count",
                            "empty_geometry_count", "incompatible_geometry_count", "incompatible_geometry_type_counts",
                        )
                    }
                else:
                    prep_logger.emit(
                        LogDefinitions.STATE_INPUT_FAILED, stage_name="state_input", source_package=PACKAGE_NAME,
                        details={
                            **state_input_failure_details(error), "phase": progress["phase"],
                            "elapsed_seconds": perf_counter() - state_started,
                        },
                    )
                    entry["failure_context"] = state_input_failure_details(error)
                context = entry["failure_context"]
                context["phase"] = progress["phase"]
                logger.error(
                    "[%s] failed | phase=%s | reason=%s | %s | affected_rows=%s | source=%s | see %s",
                    state, context["phase"], context.get("reason", "source_operation_failed"),
                    context.get("error_message", "State input preparation failed."),
                    context.get("affected_row_count", "unknown"), context.get("source_name", "state input"),
                    input_log,
                )
            finally:
                if entry["status"] == "running":
                    entry["status"] = "interrupted"
                entry["elapsed_seconds"] = perf_counter() - state_started
                log_step_timing(
                    prep_logger, stage_name="state_input", step_name="local_preparation",
                    elapsed_seconds=entry["elapsed_seconds"], details={"status": entry["status"]},
                )
                prep_logger.flush()
                save_progress()
            if entry["status"] == "failed":
                progress["status"] = "failed"
                progress["phase"] = "stopped_on_failure"
                break
        if progress["status"] == "running":
            progress["status"] = "complete"
            progress["current_state"] = None
            progress["phase"] = "finished"
    finally:
        if progress["status"] == "running":
            progress["status"] = "interrupted"
        progress["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
        save_progress()
    logger.info("Local preparation finished | ready=%s | failed=%s", sum(entry["status"] == "ready" for entry in progress["states"].values()), sum(entry["status"] == "failed" for entry in progress["states"].values()))
    return 0 if progress["status"] == "complete" else 1


def main() -> int:
    args = parse_args()
    output_year_root = OUTPUT_ROOT / str(args.year)
    output_year_root.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("aws_relay")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    archive_path = (
        args.gdb_archive or INPUTS_ROOT / "State_GDBs" / f"{args.year}.7z"
    ).resolve()
    if not SEVEN_ZIP.exists():
        raise FileNotFoundError(f"7-Zip was not found at {SEVEN_ZIP}")

    with tempfile.TemporaryDirectory(prefix=f"aws_relay_{args.year}_") as staging_dir:
        staging_root = Path(staging_dir)
        states = [state for state in list_archive_states(archive_path) if state not in SKIPPED_STATES]
        if not states:
            raise ValueError(f"No supported state inputs found in archive: {archive_path}")
        if args.prepare_only:
            if args.start_state:
                raise ValueError("--prepare-only resumes from validated inputs; do not use --start-state.")
            return prepare_local_states(
                archive_path, states, args.prepared_gdb_root or output_year_root / "prepared_inputs",
                output_year_root, year=args.year, logger=logger,
            )
        if args.prepared_gdb_root is not None:
            provenance = prepared_input_provenance(archive_path)
            for state in states:
                directory = args.prepared_gdb_root / state
                load_prepared_gdb_manifest(
                    directory / f"{state}.gdb", directory / "prepared_input.json",
                    year=args.year, provenance=provenance,
                )
        if args.start_state:
            start_state = args.start_state.upper()
            if start_state not in states:
                raise ValueError(f"--start-state {start_state} was not found in the filtered archive state list.")
            states = states[states.index(start_state) :]
        host = args.host or discover_host(args.profile, args.region)
        logger.info("EC2 host: %s", host)
        logger.info("Source archive: %s", archive_path)
        logger.info("Skipped states: %s", ", ".join(sorted(SKIPPED_STATES)))
        if args.start_state:
            logger.info("Start state: %s", args.start_state.upper())
        logger.info("States found: %s", ", ".join(states))

        for state in states:
            extract_root = staging_root / state
            local_state_root = output_year_root / state
            local_state_root.mkdir(parents=True, exist_ok=True)
            manifest_path = None
            if args.prepared_gdb_root is not None:
                directory = args.prepared_gdb_root / state
                gdb_path = directory / f"{state}.gdb"
                manifest_path = directory / "prepared_input.json"
            else:
                logger.info("[%s] extract", state)
                extract_root.mkdir(parents=True, exist_ok=True)
                source_path = extract_state_gdb(archive_path, state, extract_root)
                prep_logger = StructuredLogger(
                    state_or_region=state,
                    settings=LoggingSettings(
                        json_path=local_state_root / f"{state}_input_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json",
                        debug_enabled=True, console_output=True,
                        issue_registry_path=REPO_ROOT / "config" / "fixed_issues.csv",
                        fail_on_unknown_issue_code=True,
                    ),
                )
                logger.info("[%s] prepare", state)
                gdb_path = prepare_state_gdb(source_path, extract_root / "prepared" / f"{state}.gdb", logger=prep_logger)

            remote_dir = f"/dev/shm/{state}"
            remote_gdb = f"{remote_dir}/{state}.gdb"
            remote_output_dir = f"{remote_dir}/output"
            remote_work_dir = f"{remote_dir}/work"
            remote_zip = f"{remote_output_dir}/{state}.zip"

            logger.info("[%s] upload", state)
            run(
                f'ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=20 -i "{args.key}" ubuntu@{host} '
                f'"rm -rf {quote(remote_dir)} && mkdir -p {quote(remote_dir)} {quote(remote_output_dir)} {quote(remote_work_dir)}"',
                logger,
            )
            run(
                f'scp -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=20 -i "{args.key}" -r "{gdb_path}" ubuntu@{host}:{remote_dir}/',
                logger,
            )
            manifest_arg = ""
            if manifest_path is not None:
                run(
                    f'scp -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=20 -i "{args.key}" "{manifest_path}" ubuntu@{host}:{remote_dir}/prepared_input.json',
                    logger,
                )
                manifest_arg = f" --prepared-input-manifest {quote(remote_dir + '/prepared_input.json')}"

            logger.info("[%s] run production", state)
            worker_arg = (
                f" --max-classification-workers {int(args.max_classification_workers)}"
                if args.max_classification_workers is not None
                else ""
            )
            run(
                f'ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=20 -i "{args.key}" ubuntu@{host} '
                f'"cd Production && python3 run_state_production.py --year {args.year} --gdb-path {quote(remote_gdb)} --output-dir {quote(remote_output_dir)} --work-dir {quote(remote_work_dir)}{manifest_arg}{worker_arg}"',
                logger,
            )

            run(
                f'ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=20 -i "{args.key}" ubuntu@{host} "rm -rf {quote(remote_gdb)}"',
                logger,
            )

            logger.info("[%s] download", state)
            run(
                f'scp -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=20 -i "{args.key}" ubuntu@{host}:{remote_zip} "{local_state_root / f"{state}.zip"}"',
                logger,
            )

            logger.info("[%s] cleanup", state)
            run(
                f'ssh -o StrictHostKeyChecking=no -o BatchMode=yes -o ConnectTimeout=20 -i "{args.key}" ubuntu@{host} "rm -rf {quote(remote_dir)}"',
                logger,
            )
            if manifest_path is None:
                shutil.rmtree(extract_root, ignore_errors=True)
            logger.info("[%s] completed", state)

        logger.info("Batch completed | states=%s", len(states))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
