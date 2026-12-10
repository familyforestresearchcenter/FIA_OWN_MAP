import importlib.util
import json
import logging
import shutil
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest
import geopandas as gpd
import pyogrio
from shapely.geometry import Point, box


def _load_relay():
    path = Path(__file__).resolve().parents[4] / "run_aws_state_relay.py"
    spec = importlib.util.spec_from_file_location("run_aws_state_relay", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["AZ.gdb", "AZ.gdb\\gdb", "DE.gdb", "DE.gdb\\gdb"], ["AZ", "DE"]),
        (["AZ", "AZ\\Parcels_04003.shp", "DE", "DE\\ParcelPoints_10001.shp"], ["AZ", "DE"]),
        (["readme.txt", "OR_Sample.mxd"], []),
    ],
)
def test_list_archive_states_recognizes_both_delivery_layouts(monkeypatch, paths, expected) -> None:
    module = _load_relay()
    monkeypatch.setattr(
        module.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="\n".join(f"Path = {path}" for path in paths)),
    )

    actual = module.list_archive_states(Path("source.7z"))

    assert expected == actual


def test_list_archive_states_rejects_duplicate_state_layouts(monkeypatch) -> None:
    module = _load_relay()
    monkeypatch.setattr(
        module.subprocess, "run",
        lambda *args, **kwargs: SimpleNamespace(stdout="Path = DE\nPath = DE.gdb\n"),
    )

    with pytest.raises(ValueError, match="multiple input layouts"):
        module.list_archive_states(Path("source.7z"))


@pytest.mark.parametrize("directory", ["DE", "DE.gdb"])
def test_extract_state_gdb_returns_the_detected_source_layout(tmp_path: Path, monkeypatch, directory: str) -> None:
    module = _load_relay()
    observed = []

    def fake_run(command, **kwargs):
        observed.append(command)
        (tmp_path / directory).mkdir()

    monkeypatch.setattr(module.subprocess, "run", fake_run)

    actual = module.extract_state_gdb(Path("source.7z"), "DE", tmp_path)

    assert tmp_path / directory == actual
    assert ["DE.gdb\\*", "DE\\*"] == observed[0][-2:]


@pytest.mark.parametrize("directory", ["DE", "DE.gdb"])
def test_extract_state_gdb_reads_real_archive_with_one_matching_pattern(tmp_path: Path, directory: str) -> None:
    module = _load_relay()
    if not module.SEVEN_ZIP.is_file():
        pytest.skip("7-Zip is required for archive extraction integration coverage.")
    source = tmp_path / "source"
    (source / directory).mkdir(parents=True)
    (source / directory / "payload.txt").write_text("synthetic input", encoding="utf-8")
    archive = tmp_path / "inputs.7z"
    module.subprocess.run(
        [str(module.SEVEN_ZIP), "a", str(archive), directory],
        cwd=source, check=True, capture_output=True, text=True,
    )
    output = tmp_path / "extracted"
    output.mkdir()

    actual = module.extract_state_gdb(archive, "DE", output)

    assert "synthetic input" == (actual / "payload.txt").read_text(encoding="utf-8")
    assert ["DE"] == module.list_archive_states(archive)


def test_relay_chooses_year_archive_and_rejects_empty_intake_before_contacting_aws(tmp_path: Path, monkeypatch) -> None:
    module = _load_relay()
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path / "scripts" / "pipeline")
    monkeypatch.setattr(module, "INPUTS_ROOT", tmp_path / "INPUTS")
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(
        module, "parse_args",
        lambda: Namespace(year=2015, gdb_archive=None, start_state=None, prepare_only=False, prepared_gdb_root=None),
    )
    observed = []

    def fake_list(path):
        observed.append(path)
        return []

    def fail_discovery(*args):
        raise AssertionError("No AWS call should be made for empty intake.")

    monkeypatch.setattr(module, "list_archive_states", fake_list)
    monkeypatch.setattr(module, "discover_host", fail_discovery)

    with pytest.raises(ValueError, match="No supported state inputs"):
        module.main()

    assert [tmp_path / "INPUTS" / "State_GDBs" / "2015.7z"] == observed


@pytest.mark.parametrize(("year", "workers"), [(2015, None), (2025, 3)])
def test_relay_uploads_prepared_gdb_and_forwards_reference_year(
    tmp_path: Path, monkeypatch, capsys, year: int, workers: int | None,
) -> None:
    module = _load_relay()
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(
        module, "parse_args",
        lambda: Namespace(
            year=year, gdb_archive=tmp_path / f"{year}.7z", start_state=None,
            host="example.invalid", profile="test", region="test",
            key=tmp_path / "test.pem", max_classification_workers=workers,
            prepare_only=False, prepared_gdb_root=None,
        ),
    )
    monkeypatch.setattr(module, "list_archive_states", lambda path: ["DE"])
    observed = {}

    def fake_extract(archive, state, extract_root):
        source = extract_root / state
        source.mkdir()
        return source

    def fake_prepare(source, output, **kwargs):
        observed["source_name"] = source.name
        observed["prepared"] = str(output)
        output.mkdir(parents=True)
        return output

    commands = []
    monkeypatch.setattr(module, "extract_state_gdb", fake_extract)
    monkeypatch.setattr(module, "prepare_state_gdb", fake_prepare)
    monkeypatch.setattr(module, "run", lambda command, logger: commands.append(command))

    assert 0 == module.main()
    assert "DE" == observed["source_name"]
    uploads = [command for command in commands if command.startswith("scp ") and " -r " in command]
    assert 1 == len(uploads)
    assert observed["prepared"] in uploads[0]
    production_commands = [command for command in commands if "python3 run_state_production.py " in command]
    assert 1 == len(production_commands)
    assert f"--year {year} --gdb-path '/dev/shm/DE/DE.gdb'" in production_commands[0]
    if workers is None:
        assert "--max-classification-workers" not in production_commands[0]
    else:
        assert f"--max-classification-workers {workers}" in production_commands[0]
    downloads = [command for command in commands if command.startswith("scp ") and " -r " not in command]
    assert 1 == len(downloads)
    assert str(tmp_path / "outputs" / str(year) / "DE" / "DE.zip") in downloads[0]
    actual = capsys.readouterr().err
    for phase in ("extract", "prepare", "upload", "run production", "download", "cleanup", "completed"):
        assert f"[DE] {phase}" in actual
    assert "Batch completed | states=1" in actual


@pytest.fixture
def local_archive(tmp_path: Path):
    module = _load_relay()
    if not module.SEVEN_ZIP.is_file():
        pytest.skip("7-Zip is required for archive integration coverage.")
    source = tmp_path / "source"
    from ownership_pipeline.helpers.spatial.points_spatial_table import DEFAULT_POINT_COLUMNS

    for state, fips, apns in (("AL", "01001", ["0007", "0007"]), ("DE", "10001", ["0007", "UNK"])):
        directory = source / state
        directory.mkdir(parents=True)
        parcel_columns = {"FIPS": [fips] * 2, "PARCELAPN": apns}
        if state == "AL":
            parcel_columns["PRCLDMPID"] = ["SUPPLIED-DUPLICATE"] * 2
        gpd.GeoDataFrame(
            parcel_columns,
            geometry=[box(0, 0, 1, 1), box(2, 0, 3, 1)], crs="EPSG:4269",
        ).to_file(directory / f"Parcels_{fips}.shp", engine="pyogrio")
        columns = {"FIPS": [fips], "PARCELAPN": ["0007"], **{c: [""] for c in DEFAULT_POINT_COLUMNS}}
        gpd.GeoDataFrame(columns, geometry=[Point(0.5, 0.5)], crs="EPSG:4269").to_file(
            directory / f"ParcelPoints_{fips}.shp", engine="pyogrio",
        )
    archive = tmp_path / "2015.7z"
    module.subprocess.run(
        [str(module.SEVEN_ZIP), "a", str(archive), "AL", "DE"],
        cwd=source, check=True, capture_output=True,
    )
    return module, archive


def test_local_preparation_continues_after_replacing_ambiguous_apns_without_contacting_aws(
    tmp_path: Path, monkeypatch, local_archive,
) -> None:
    module, _ = local_archive
    source = tmp_path / "source"
    parcel_path = source / "AL" / "Parcels_01001.shp"
    table = pyogrio.read_dataframe(parcel_path).drop(columns="PRCLDMPID")
    pyogrio.write_dataframe(table, parcel_path, driver="ESRI Shapefile")
    archive = tmp_path / "recoverable.7z"
    module.subprocess.run(
        [str(module.SEVEN_ZIP), "a", str(archive), "AL", "DE"],
        cwd=source, check=True, capture_output=True,
    )
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(module, "OUTPUT_ROOT", outputs)
    monkeypatch.setattr(module.sys, "argv", [
        "run_aws_state_relay.py", "--year", "2015", "--gdb-archive", str(archive), "--prepare-only",
    ])

    def forbid_network(*args, **kwargs):
        raise AssertionError("Local-only preparation must not contact AWS.")

    monkeypatch.setattr(module, "discover_host", forbid_network)
    monkeypatch.setattr(module, "run", forbid_network)

    assert 0 == module.main()

    progress_path = next((outputs / "2015").glob("local_preparation_*.json"))
    progress = json.loads(progress_path.read_text())
    assert "complete" == progress["status"]
    assert ["ready", "ready"] == [progress["states"][state]["status"] for state in ("AL", "DE")]
    root = outputs / "2015" / "prepared_inputs"
    parcels = pyogrio.read_dataframe(root / "AL" / "AL.gdb", layer="parcels")
    assert ["SYNTHETIC:01001:1", "SYNTHETIC:01001:2"] == parcels["PRCLDMPID"].tolist()
    assert ["0007", "0007"] == parcels["PARCELAPN"].tolist()
    assert all((root / state / "prepared_input.json").is_file() for state in ("AL", "DE"))
    payload = json.loads((progress_path.parent / progress["states"]["AL"]["input_log"]).read_text())
    warnings = [
        event["details"] for events in payload["events"].values() for event in events
        if event["details"].get("reason") == "non_unique_parcel_apn"
    ]
    assert 1 == len(warnings)
    assert 1 == warnings[0]["conflicting_key_count"]
    assert 2 == warnings[0]["affected_row_count"] == warnings[0]["synthetic_parcel_count"]


def test_local_preparation_stops_on_first_failure_before_extracting_next_state(
    tmp_path: Path, monkeypatch, local_archive, caplog,
) -> None:
    module, archive = local_archive
    outputs = tmp_path / "outputs"
    monkeypatch.setattr(module, "OUTPUT_ROOT", outputs)
    monkeypatch.setattr(module.sys, "argv", [
        "run_aws_state_relay.py", "--year", "2015", "--gdb-archive", str(archive), "--prepare-only",
    ])

    def forbid_network(*args, **kwargs):
        raise AssertionError("Local-only preparation must not contact AWS.")

    monkeypatch.setattr(module, "discover_host", forbid_network)
    monkeypatch.setattr(module, "run", forbid_network)
    extract = module.extract_state_gdb
    extracted = []

    def extract_first(path, state, extract_root):
        extracted.append(state)
        return extract(path, state, extract_root)

    monkeypatch.setattr(module, "extract_state_gdb", extract_first)

    assert 1 == module.main()

    root = outputs / "2015" / "prepared_inputs"
    assert ["AL"] == extracted
    assert not (root / "DE").exists()
    assert not (root / "AL").exists()
    assert not list(root.glob(".*_ready_*"))
    progress = json.loads(max((outputs / "2015").glob("local_preparation_*.json")).read_text())
    assert "failed" == progress["status"]
    assert "stopped_on_failure" == progress["phase"]
    assert "AL" == progress["current_state"]
    assert ["failed", "pending"] == [progress["states"][state]["status"] for state in ("AL", "DE")]
    assert "Parcels_01001.shp" == progress["states"]["AL"]["failure_context"]["source_name"]
    assert "conflicting_parcel_ids" == progress["states"]["AL"]["failure_context"]["reason"]
    assert "prepare" == progress["states"]["AL"]["failure_context"]["phase"]
    assert 2 == progress["states"]["AL"]["failure_context"]["affected_row_count"]
    assert "conflicting parcels rows" in caplog.text


def test_local_preparation_resumes_successes_before_retrying_failed_state(tmp_path: Path, monkeypatch, local_archive) -> None:
    module, archive = local_archive
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    root = tmp_path / "ready"
    logger = logging.getLogger("test")
    assert 1 == module.prepare_local_states(archive, ["DE", "AL"], root, outputs, year=2015, logger=logger)
    manifest_path = root / "DE" / "prepared_input.json"
    before = manifest_path.read_bytes()
    extract = module.extract_state_gdb

    def extract_unfinished(path, state, extract_root):
        assert state != "DE", "A ready state must not be re-extracted."
        return extract(path, state, extract_root)

    monkeypatch.setattr(module, "extract_state_gdb", extract_unfinished)
    assert 1 == module.prepare_local_states(archive, ["DE", "AL"], root, outputs, year=2015, logger=logger)
    assert before == manifest_path.read_bytes()
    progress = json.loads(max(outputs.glob("local_preparation_*.json")).read_text())
    assert progress["states"]["DE"]["reused"] is True


def test_local_preparation_preserves_geometry_counts_in_failure_context(
    tmp_path: Path, local_archive, caplog,
) -> None:
    module, _ = local_archive
    source = tmp_path / "source"
    point_path = source / "DE" / "ParcelPoints_10001.shp"
    table = pyogrio.read_dataframe(point_path)
    table["geometry"] = gpd.GeoSeries([box(0, 0, 1, 1)], crs=table.crs)
    pyogrio.write_dataframe(table, point_path, driver="ESRI Shapefile")
    archive = tmp_path / "wrong_point_geometry.7z"
    module.subprocess.run(
        [str(module.SEVEN_ZIP), "a", str(archive), "AL", "DE"],
        cwd=source, check=True, capture_output=True,
    )
    outputs = tmp_path / "outputs"
    outputs.mkdir()

    assert 1 == module.prepare_local_states(
        archive, ["DE", "AL"], tmp_path / "ready", outputs, year=2015, logger=logging.getLogger("test"),
    )

    progress = json.loads(next(outputs.glob("local_preparation_*.json")).read_text())
    assert "stopped_on_failure" == progress["phase"]
    assert "pending" == progress["states"]["AL"]["status"]
    context = progress["states"]["DE"]["failure_context"]
    assert "incompatible_geometry" == context["reason"]
    assert 1 == context["affected_row_count"]
    assert [0, 0, 1] == [
        context["missing_geometry_count"], context["empty_geometry_count"], context["incompatible_geometry_count"],
    ]
    assert {"Polygon": 1} == context["incompatible_geometry_type_counts"]
    assert "missing=0, empty=0, incompatible=1" in caplog.text


def test_local_preparation_stops_after_scan_failure_without_logging_private_payload(
    tmp_path: Path, monkeypatch, local_archive, caplog,
) -> None:
    module, archive = local_archive
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    ready = tmp_path / "ready"

    def unreadable_scan(*args, **kwargs):
        raise RuntimeError("PRIVATE SOURCE CONTENT")

    monkeypatch.setattr(module, "find_gdb_skip_ranges", unreadable_scan)

    assert 1 == module.prepare_local_states(
        archive, ["DE", "AL"], ready, outputs, year=2015, logger=logging.getLogger("test"),
    )

    progress = json.loads(next(outputs.glob("local_preparation_*.json")).read_text())
    assert "failed" == progress["status"]
    assert "stopped_on_failure" == progress["phase"]
    assert "pending" == progress["states"]["AL"]["status"]
    assert "scan" == progress["states"]["DE"]["failure_context"]["phase"]
    assert not (ready / "DE").exists()
    assert "PRIVATE SOURCE" not in json.dumps(progress)
    assert "PRIVATE SOURCE" not in caplog.text
    input_log = json.loads((outputs / progress["states"]["DE"]["input_log"]).read_text())
    assert 1 == len([event for event in input_log["events"]["ERROR"] if event["issue_code"] == "STATE_INPUT_FAILED"])


def test_prepared_relay_refuses_incomplete_intake_before_any_aws_call(
    tmp_path: Path, monkeypatch, local_archive,
) -> None:
    module, archive = local_archive
    monkeypatch.setenv("OWNERSHIP_AWS_KEY", "unused.pem")
    monkeypatch.setattr(module, "OUTPUT_ROOT", tmp_path / "outputs")
    monkeypatch.setattr(module.sys, "argv", [
        "run_aws_state_relay.py", "--year", "2015", "--gdb-archive", str(archive),
        "--prepared-gdb-root", str(tmp_path / "not_ready"),
    ])

    def forbid_network(*args, **kwargs):
        raise AssertionError("Incomplete intake must fail before contacting AWS.")

    monkeypatch.setattr(module, "discover_host", forbid_network)
    monkeypatch.setattr(module, "run", forbid_network)
    with pytest.raises(FileNotFoundError):
        module.main()


def test_prepared_relay_uploads_manifest_without_reextracting_or_deleting_intake(
    tmp_path: Path, monkeypatch, local_archive,
) -> None:
    module, archive = local_archive
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    ready = tmp_path / "ready"
    assert 0 == module.prepare_local_states(archive, ["DE"], ready, outputs, year=2015, logger=logging.getLogger("test"))
    before = (ready / "DE" / "prepared_input.json").read_bytes()
    monkeypatch.setenv("OWNERSHIP_AWS_KEY", "unused.pem")
    monkeypatch.setattr(module, "OUTPUT_ROOT", outputs)
    monkeypatch.setattr(module, "list_archive_states", lambda path: ["DE"])
    monkeypatch.setattr(module.sys, "argv", [
        "run_aws_state_relay.py", "--year", "2015", "--gdb-archive", str(archive),
        "--prepared-gdb-root", str(ready), "--host", "example.invalid",
    ])

    def forbid_preparation(*args, **kwargs):
        raise AssertionError("Prepared intake must not be rebuilt.")

    monkeypatch.setattr(module, "extract_state_gdb", forbid_preparation)
    monkeypatch.setattr(module, "prepare_state_gdb", forbid_preparation)
    commands = []
    monkeypatch.setattr(module, "run", lambda command, logger: commands.append(command))

    assert 0 == module.main()

    assert any("scp " in command and "prepared_input.json" in command for command in commands)
    assert any("--prepared-input-manifest '/dev/shm/DE/prepared_input.json'" in command for command in commands)
    assert before == (ready / "DE" / "prepared_input.json").read_bytes()
    assert (ready / "DE" / "DE.gdb").is_dir()


def test_local_preparation_records_interrupt_and_publishes_no_partial_state(
    tmp_path: Path, monkeypatch, local_archive,
) -> None:
    module, archive = local_archive
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    ready = tmp_path / "ready"

    def interrupt_scan(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(module, "find_gdb_skip_ranges", interrupt_scan)
    with pytest.raises(KeyboardInterrupt):
        module.prepare_local_states(archive, ["DE"], ready, outputs, year=2015, logger=logging.getLogger("test"))

    progress = json.loads(next(outputs.glob("local_preparation_*.json")).read_text())
    assert "interrupted" == progress["status"] == progress["states"]["DE"]["status"]
    assert not (ready / "DE").exists()
    assert not list(ready.glob(".*_ready_*"))


@pytest.mark.parametrize("damage", ["gdb", "manifest", "source"])
def test_local_preparation_copies_canonical_gdb_and_never_overwrites_invalid_cache(
    tmp_path: Path, monkeypatch, local_archive, damage: str,
) -> None:
    module, archive = local_archive
    outputs = tmp_path / "outputs"
    outputs.mkdir()
    initial = tmp_path / "initial"
    logger = logging.getLogger("test")
    assert 0 == module.prepare_local_states(archive, ["DE"], initial, outputs, year=2015, logger=logger)
    canonical = tmp_path / "source" / "AZ.gdb"
    shutil.copytree(initial / "DE" / "DE.gdb", canonical)
    source_files = {path.name: path.read_bytes() for path in canonical.iterdir() if path.is_file()}
    canonical_archive = tmp_path / "canonical.7z"
    module.subprocess.run(
        [str(module.SEVEN_ZIP), "a", str(canonical_archive), "AZ.gdb"],
        cwd=canonical.parent, check=True, capture_output=True,
    )
    ready = tmp_path / "ready"

    assert 0 == module.prepare_local_states(canonical_archive, ["AZ"], ready, outputs, year=2015, logger=logger)

    assert source_files == {path.name: path.read_bytes() for path in (ready / "AZ" / "AZ.gdb").iterdir() if path.is_file()}
    assert source_files == {path.name: path.read_bytes() for path in canonical.iterdir() if path.is_file()}
    manifest_path = ready / "AZ" / "prepared_input.json"
    if damage == "gdb":
        (ready / "AZ" / "AZ.gdb" / "unexpected.txt").write_text("changed", encoding="utf-8")
    elif damage == "manifest":
        manifest_path.write_text("{", encoding="utf-8")
    else:
        canonical_archive.touch()
        provenance = module.prepared_input_provenance(canonical_archive)
        provenance["archive_size"] += 1
        monkeypatch.setattr(module, "prepared_input_provenance", lambda path: provenance)
    before = manifest_path.read_bytes()

    def forbid_rebuild(*args, **kwargs):
        raise AssertionError("Invalid cached inputs must not be overwritten.")

    monkeypatch.setattr(module, "extract_state_gdb", forbid_rebuild)
    assert 1 == module.prepare_local_states(canonical_archive, ["AZ"], ready, outputs, year=2015, logger=logger)
    assert before == manifest_path.read_bytes()
    progress = json.loads(max(outputs.glob("local_preparation_*.json")).read_text())
    assert "failed" == progress["states"]["AZ"]["status"]
    input_log = json.loads((outputs / progress["states"]["AZ"]["input_log"]).read_text())
    failures = [event for event in input_log["events"]["ERROR"] if event["issue_code"] == "STATE_INPUT_FAILED"]
    assert 1 == len(failures)
    assert failures[0]["details"]["elapsed_seconds"] >= 0
