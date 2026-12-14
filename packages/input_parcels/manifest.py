from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

from . import gdb
from .errors import StateInputError
from .gdb import validate_state_gdb
from .helpers.geometry import TARGET_CRS
from .points import DEFAULT_POINT_COLUMNS


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepared_input_provenance(archive_path: Path) -> dict:
    info = archive_path.stat()
    return {
        "archive_name": archive_path.name, "archive_size": info.st_size,
        "archive_mtime_ns": info.st_mtime_ns,
        "preparation_sha256": _file_sha256(Path(gdb.__file__)),
        "point_columns": list(DEFAULT_POINT_COLUMNS), "crs": TARGET_CRS,
    }


def _gdb_file_hashes(gdb_path: Path) -> dict:
    return {
        path.relative_to(gdb_path).as_posix(): _file_sha256(path)
        for path in sorted(gdb_path.rglob("*")) if path.is_file()
    }


def _validate_prepared_skip_ranges(skip_ranges: dict, counts: dict[str, int]) -> None:
    if not isinstance(skip_ranges, dict):
        raise StateInputError("invalid_skip_ranges", "Prepared input skip ranges must be an object.")
    for layer, ranges in skip_ranges.items():
        if not isinstance(layer, str):
            raise StateInputError("invalid_skip_ranges", "Prepared input skip range layer names must be text.")
        canonical = next((name for name in counts if name.lower() == layer.lower()), None)
        if canonical is None or not isinstance(ranges, list):
            raise StateInputError("invalid_skip_ranges", "Prepared input skip ranges reference an invalid layer.")
        previous_stop = 0
        for pair in ranges:
            if (
                not isinstance(pair, (list, tuple)) or len(pair) != 2
                or any(type(value) is not int for value in pair)
                or not previous_stop <= pair[0] < pair[1] <= counts[canonical]
            ):
                raise StateInputError("invalid_skip_ranges", "Prepared input skip ranges are unordered or outside their layer.")
            previous_stop = pair[1]


def write_prepared_gdb_manifest(
    gdb_path: Path, manifest_path: Path, *, year: int, skip_ranges: dict, provenance: dict,
) -> dict:
    counts = validate_state_gdb(gdb_path)
    _validate_prepared_skip_ranges(skip_ranges, counts)
    manifest = {
        "schema_version": 1, "status": "ready", "year": year,
        "state": gdb_path.stem.upper(), "gdb_name": gdb_path.name,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": provenance, "feature_counts": counts,
        "skip_ranges": skip_ranges, "gdb_files": _gdb_file_hashes(gdb_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def load_prepared_gdb_manifest(
    gdb_path: Path, manifest_path: Path, *, year: int, provenance: dict | None = None,
) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict) or type(manifest.get("schema_version")) is not int
        or manifest.get("schema_version") != 1 or manifest.get("status") != "ready"
        or type(manifest.get("year")) is not int or manifest.get("year") != year
        or manifest.get("state") != gdb_path.stem.upper()
        or manifest.get("gdb_name") != gdb_path.name
        or not isinstance(manifest.get("provenance"), dict)
    ):
        raise StateInputError("prepared_manifest_mismatch", "Prepared input manifest does not match the state, year, or readiness contract.")
    if provenance is not None and manifest.get("provenance") != provenance:
        raise StateInputError("prepared_source_changed", "Prepared input source or preparation policy has changed; existing inputs were not overwritten.")
    counts = validate_state_gdb(gdb_path)
    if (
        manifest.get("feature_counts") != counts
        or any(type(value) is not int for value in manifest["feature_counts"].values())
    ):
        raise StateInputError("prepared_count_mismatch", "Prepared input feature counts have changed.")
    _validate_prepared_skip_ranges(manifest.get("skip_ranges"), counts)
    if not manifest.get("gdb_files") or manifest["gdb_files"] != _gdb_file_hashes(gdb_path):
        raise StateInputError("prepared_checksum_mismatch", "Prepared input GDB file checksums have changed.")
    return manifest
