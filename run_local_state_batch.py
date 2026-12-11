"""Run state production locally for each state in the intake archive, stopping at the first failure."""
from __future__ import annotations

import argparse
import csv
import ctypes
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path

import run_aws_state_relay as relay
from ownership_input_preparation import prepare_state_gdb
from ownership_pipeline import LoggingSettings, StructuredLogger

SAMPLE_SECONDS = 30


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
        ("total_phys", ctypes.c_ulonglong), ("avail_phys", ctypes.c_ulonglong),
        ("total_page", ctypes.c_ulonglong), ("avail_page", ctypes.c_ulonglong),
        ("total_virtual", ctypes.c_ulonglong), ("avail_virtual", ctypes.c_ulonglong),
        ("avail_ext", ctypes.c_ulonglong),
    ]


def _available_gb() -> float:
    status = _MemoryStatus()
    status.length = ctypes.sizeof(_MemoryStatus)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.avail_phys / 1024**3


def _python_working_set_gb() -> float:
    output = subprocess.run(
        ["tasklist", "/fo", "csv", "/nh", "/fi", "imagename eq python.exe"],
        capture_output=True, text=True, check=False,
    ).stdout
    total_kb = 0
    for row in csv.reader(output.splitlines()):
        if len(row) >= 5:
            total_kb += int("".join(ch for ch in row[4] if ch.isdigit()) or 0)
    return total_kb / 1024**2


def _sample_memory(csv_path: Path, stop: threading.Event) -> None:
    with csv_path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["utc", "python_working_set_gb", "available_ram_gb"])
        while not stop.is_set():
            writer.writerow([datetime.now(timezone.utc).strftime("%H:%M:%S"),
                             round(_python_working_set_gb(), 2), round(_available_gb(), 2)])
            handle.flush()
            stop.wait(SAMPLE_SECONDS)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--year", type=int, default=2025)
    parser.add_argument("--start-state", required=True)
    parser.add_argument("--end-state", default=None, help="Optional last state, inclusive.")
    parser.add_argument("--max-classification-workers", type=int, default=None)
    args = parser.parse_args()

    archive = (relay.INPUTS_ROOT / "State_GDBs" / f"{args.year}.7z").resolve()
    states = [s for s in relay.list_archive_states(archive) if s not in relay.SKIPPED_STATES]
    states = states[states.index(args.start_state.upper()):]
    if args.end_state:
        states = states[: states.index(args.end_state.upper()) + 1]
    year_root = relay.OUTPUT_ROOT / str(args.year)
    log_root = relay.OUTPUT_ROOT / "relay_logs"

    for state in states:
        state_root = year_root / state
        state_root.mkdir(parents=True, exist_ok=True)
        print(f"[{state}] extract + prepare", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"local_{args.year}_{state}_") as staging:
            staging_root = Path(staging)
            source = relay.extract_state_gdb(archive, state, staging_root)
            prep_logger = StructuredLogger(
                state_or_region=state,
                settings=LoggingSettings(
                    json_path=state_root / f"{state}_input_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}.json",
                    debug_enabled=True, console_output=True,
                    issue_registry_path=relay.REPO_ROOT / "config" / "fixed_issues.csv",
                    fail_on_unknown_issue_code=True,
                ),
            )
            gdb = prepare_state_gdb(source, staging_root / "prepared" / f"{state}.gdb", logger=prep_logger)
            output_dir = staging_root / "output"
            work_dir = staging_root / "work"
            output_dir.mkdir()
            work_dir.mkdir()

            print(f"[{state}] run production", flush=True)
            stop = threading.Event()
            sampler = threading.Thread(
                target=_sample_memory, args=(log_root / f"local_mem_{state}.csv", stop), daemon=True,
            )
            sampler.start()
            command = [
                sys.executable, "run_state_production.py", "--year", str(args.year), "--gdb-path", str(gdb),
                "--output-dir", str(output_dir), "--work-dir", str(work_dir),
                "--pad-path", str(relay.REPO_ROOT / "data" / "pad_public_fs_overlay_rework.shp"),
            ]
            if args.max_classification_workers is not None:
                command += ["--max-classification-workers", str(args.max_classification_workers)]
            try:
                result = subprocess.run(command, cwd=relay.REPO_ROOT, check=False)
            finally:
                stop.set()
                sampler.join()
            if result.returncode != 0:
                print(f"[{state}] FAILED with exit code {result.returncode}; stopping.", flush=True)
                return result.returncode
            shutil.copy2(output_dir / f"{state}.zip", state_root / f"{state}.zip")
        print(f"[{state}] completed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
