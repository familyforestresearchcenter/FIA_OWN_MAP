"""Sample python process memory every few seconds into a CSV (Windows, stdlib only).

Usage: python tools/sample_process_memory.py <out.csv> [--interval 5] [--root-pid PID]
Records each python process's working set, its parent pid, and system free RAM.
Stops when the root pid exits (if given) or on Ctrl+C. Never kills anything.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from datetime import datetime
from pathlib import Path

PROCESS_QUERY = (
    "$p = Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
    "Select-Object ProcessId,ParentProcessId,WorkingSetSize; "
    "$o = Get-CimInstance Win32_OperatingSystem; "
    "@{free_kb=$o.FreePhysicalMemory; procs=@($p)} | ConvertTo-Json -Compress -Depth 4"
)


def sample() -> dict:
    output = subprocess.run(
        ["powershell", "-NoProfile", "-Command", PROCESS_QUERY], capture_output=True, text=True, check=True
    ).stdout
    return json.loads(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--interval", type=float, default=5.0)
    parser.add_argument("--root-pid", type=int, default=None)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["time", "free_ram_gb", "pid", "parent_pid", "working_set_gb"])
        try:
            while True:
                snapshot = sample()
                now = datetime.now().isoformat(timespec="seconds")
                free_gb = round(snapshot["free_kb"] / 1024**2, 2)
                processes = snapshot["procs"]
                for process in processes:
                    writer.writerow(
                        [now, free_gb, process["ProcessId"], process["ParentProcessId"],
                         round(process["WorkingSetSize"] / 1024**3, 2)]
                    )
                handle.flush()
                if args.root_pid is not None and not any(p["ProcessId"] == args.root_pid for p in processes):
                    return 0
                time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
