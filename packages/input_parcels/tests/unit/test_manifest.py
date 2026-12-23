import json
import shutil
from pathlib import Path

import pytest

from county_fixtures import write_county
from input_parcels.src.helpers.gdb import prepare_state_gdb
from input_parcels.src.helpers.manifest import (
    load_prepared_gdb_manifest, prepared_input_provenance, write_prepared_gdb_manifest,
)


def test_prepared_manifest_survives_transfer_and_preserves_scan_ranges(tmp_path: Path, prep_logger) -> None:
    source = tmp_path / "source"
    write_county(source, "04003")
    write_county(source, "04003", point=True)
    prepared = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)
    archive = tmp_path / "2015.7z"
    archive.write_bytes(b"synthetic source archive")
    provenance = prepared_input_provenance(archive)
    manifest_path = tmp_path / "prepared_input.json"
    write_prepared_gdb_manifest(
        prepared, manifest_path, year=2015, skip_ranges={"parcels": [(0, 1)]}, provenance=provenance,
    )
    transferred = tmp_path / "transfer" / "AZ.gdb"
    shutil.copytree(prepared, transferred)

    actual = load_prepared_gdb_manifest(transferred, manifest_path, year=2015, provenance=provenance)

    assert {"parcels": [[0, 1]]} == actual["skip_ranges"]
    assert {"parcels": 1, "Propertypoints": 1} == actual["feature_counts"]
    assert "AZ" == actual["state"]
    assert actual["gdb_files"]
    assert all(not Path(name).is_absolute() for name in actual["gdb_files"])
    assert str(tmp_path) not in manifest_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("problem", [
    "year", "state", "status", "version", "counts", "boolean_counts", "hash", "extra_file", "provenance",
    "missing_ranges", "unknown_layer", "negative_range", "reversed_range", "outside_range",
    "boolean_range", "overlapping_ranges", "malformed_json",
])
def test_prepared_manifest_rejects_stale_or_invalid_inputs(tmp_path: Path, prep_logger, problem: str) -> None:
    source = tmp_path / "source"
    write_county(source, "04003")
    prepared = prepare_state_gdb(source, tmp_path / "prepared" / "AZ.gdb", logger=prep_logger)
    path = tmp_path / "prepared_input.json"
    provenance = {"source": "synthetic"}
    manifest = write_prepared_gdb_manifest(prepared, path, year=2015, skip_ranges={}, provenance=provenance)
    if problem in ("year", "state", "status", "version"):
        field, value = {
            "year": ("year", 2025), "state": ("state", "DE"),
            "status": ("status", "pending"), "version": ("schema_version", 2),
        }[problem]
        manifest[field] = value
    elif problem == "counts":
        manifest["feature_counts"]["parcels"] = 2
    elif problem == "boolean_counts":
        manifest["feature_counts"]["parcels"] = True
    elif problem == "hash":
        manifest["gdb_files"][next(iter(manifest["gdb_files"]))] = "incorrect"
    elif problem == "extra_file":
        (prepared / "unrecorded.txt").write_text("unexpected", encoding="utf-8")
    elif problem == "provenance":
        manifest["provenance"] = {"source": "different"}
    else:
        manifest["skip_ranges"] = {
            "missing_ranges": None, "unknown_layer": {"other": []},
            "negative_range": {"parcels": [[-1, 1]]}, "reversed_range": {"parcels": [[1, 0]]},
            "outside_range": {"parcels": [[0, 2]]}, "boolean_range": {"parcels": [[False, 1]]},
            "overlapping_ranges": {"parcels": [[0, 1], [0, 1]]}, "malformed_json": {},
        }[problem]
    path.write_text("{" if problem == "malformed_json" else json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError):
        load_prepared_gdb_manifest(prepared, path, year=2015, provenance=provenance)
