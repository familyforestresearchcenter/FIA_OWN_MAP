import importlib.util
import zipfile
from argparse import Namespace
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import Polygon, box

from ownership_pipeline import (
    OwnershipDataset,
    assert_encoded_ownership_landcover_raster_contract,
    assert_final_output_table_contract,
    assert_join_index_raster_contract,
)
from ownership_pipeline.encoding_resources import final_encoded_codes
from ownership_pipeline.helpers.schemas.final_output_schema import default_final_output_schema


def _write_raster(path: Path, array: np.ndarray, *, dtype: str, nodata: int) -> None:
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs="EPSG:4326",
        transform=from_origin(0, 2, 1, 1),
        nodata=nodata,
    ) as dataset:
        dataset.write(array, 1)


def _load_run_state_production_module():
    repo_root = Path(__file__).resolve().parents[4]
    module_path = repo_root / "run_state_production.py"
    spec = importlib.util.spec_from_file_location("run_state_production", module_path)
    if spec is None or spec.loader is None:
        raise AssertionError(f"Unable to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("valid", [False, True])
def test_production_uses_verified_manifest_without_compiling_or_scanning(tmp_path: Path, monkeypatch, valid: bool) -> None:
    import pyogrio
    from ownership_pipeline.helpers.spatial.gdb_prep import write_prepared_gdb_manifest
    from ownership_pipeline.logging import LoggingSettings, StructuredLogger

    module = _load_run_state_production_module()
    gdb = tmp_path / "DE.gdb"
    pyogrio.write_dataframe(
        gpd.GeoDataFrame({"PRCLDMPID": ["10001:0007"]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4269"),
        gdb, layer="parcels", driver="OpenFileGDB",
    )
    from ownership_pipeline.helpers.spatial.points_spatial_table import DEFAULT_POINT_COLUMNS
    from shapely.geometry import Point
    pyogrio.write_dataframe(
        gpd.GeoDataFrame(
            {"PRCLDMPID": ["10001:0007"], **{column: [""] for column in DEFAULT_POINT_COLUMNS}},
            geometry=[Point(0.5, 0.5)], crs="EPSG:4269",
        ), gdb, layer="Propertypoints", driver="OpenFileGDB",
    )
    manifest_path = tmp_path / "prepared_input.json"
    write_prepared_gdb_manifest(
        gdb, manifest_path, year=2015, skip_ranges={"parcels": [(0, 1)]}, provenance={"source": "synthetic"},
    )
    if not valid:
        (gdb / "unexpected.txt").write_text("changed", encoding="utf-8")
    logger = StructuredLogger(settings=LoggingSettings(json_path=tmp_path / "log.json", console_output=False))
    args = Namespace(gdb_path=gdb, year=2015, prepared_input_manifest=manifest_path, console_progress=False)

    def forbid_reprocessing(*args, **kwargs):
        raise AssertionError("Prepared GDBs must not be recompiled or rescanned.")

    monkeypatch.setattr(module, "prepare_state_gdb", forbid_reprocessing)
    monkeypatch.setattr(module, "find_gdb_skip_ranges", forbid_reprocessing)
    if valid:
        actual = module.resolve_production_gdb(args, tmp_path / "work", logger)
        assert (gdb, {"parcels": [(0, 1)]}) == actual
    else:
        with pytest.raises(ValueError, match="checksums"):
            module.resolve_production_gdb(args, tmp_path / "work", logger)


@pytest.mark.parametrize("year", [2015, 2016, 2025])
@pytest.mark.parametrize("reference_root", ["data", "AWS_INPUTS"])
def test_production_year_selects_matching_prepared_references(
    tmp_path: Path, monkeypatch, year: int, reference_root: str,
) -> None:
    module = _load_run_state_production_module()
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(module, "INPUTS_ROOT", tmp_path / "INPUTS")
    root = tmp_path / reference_root
    expected = {
        "pad_path": root / "reference_layers" / str(year) / "prepared" / "pad_public_fs_overlay.shp",
        "tribal_path": root / "reference_layers" / str(year) / "tribal" / "bia_aian_national_lar.geojson",
        "landcover_path": root / f"landcover_nlcd{year}_tcc{year}_forest10.tif",
    }
    for path in expected.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(
        module.sys, "argv",
        ["run_state_production.py", "--year", str(year), "--gdb-path", "DE.gdb", "--output-dir", "output"],
    )

    actual = module.parse_args()

    assert year == actual.year
    assert expected == {name: getattr(actual, name) for name in expected}


@pytest.mark.parametrize("reference_root", ["data", "AWS_INPUTS", "INPUTS"])
def test_production_without_year_preserves_2025_reference_locations(
    tmp_path: Path, monkeypatch, reference_root: str,
) -> None:
    module = _load_run_state_production_module()
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(module, "INPUTS_ROOT", tmp_path / "INPUTS")
    root = tmp_path / reference_root
    if reference_root == "AWS_INPUTS":
        pad_path = root / "pad_public_fs_overlay.shp"
        tribal_path = root / "bia_aian_national_lar.geojson"
        landcover_path = root / "landcover_nlcd2025_tcc2025_forest10.tif"
    else:
        pad_path = tmp_path / "data" / "pad_public_fs_overlay.shp"
        tribal_path = (
            root / "Indigenous_Lands_BIA_AIAN_National_LAR.shp" if reference_root == "INPUTS"
            else root / "reference_layers" / "2025" / "tribal" / "bia_aian_national_lar.geojson"
        )
        landcover_path = tmp_path / "data" / "landcover_nlcd2025_tcc2025_forest10.tif"
    expected = {"pad_path": pad_path, "tribal_path": tribal_path, "landcover_path": landcover_path}
    for path in expected.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    monkeypatch.setattr(
        module.sys, "argv", ["run_state_production.py", "--gdb-path", "DE.gdb", "--output-dir", "output"],
    )

    actual = module.parse_args()

    assert 2025 == actual.year
    assert expected == {name: getattr(actual, name) for name in expected}


def test_production_reference_overrides_take_precedence_over_year_defaults(tmp_path: Path, monkeypatch) -> None:
    module = _load_run_state_production_module()
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(module, "INPUTS_ROOT", tmp_path / "INPUTS")
    expected = {
        "pad_path": tmp_path / "custom references" / "proxy_pad.shp",
        "tribal_path": tmp_path / "custom references" / "live_tribal.geojson",
        "landcover_path": tmp_path / "custom references" / "landcover.tif",
    }
    argv = ["run_state_production.py", "--year", "2015", "--gdb-path", "DE.gdb", "--output-dir", "output"]
    for name, path in expected.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        argv.extend([f"--{name.replace('_', '-')}", str(path)])
    monkeypatch.setattr(module.sys, "argv", argv)

    actual = module.parse_args()

    assert 2015 == actual.year
    assert expected == {name: getattr(actual, name) for name in expected}


@pytest.mark.parametrize(
    ("year", "missing_name"),
    [(2015, "pad_path"), (2015, "tribal_path"), (2015, "landcover_path"), (2025, "landcover_path")],
)
def test_production_rejects_missing_year_references_before_processing(
    tmp_path: Path, monkeypatch, capsys, year: int, missing_name: str,
) -> None:
    module = _load_run_state_production_module()
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "DATA_ROOT", tmp_path / "data")
    monkeypatch.setattr(module, "INPUTS_ROOT", tmp_path / "INPUTS")
    references = {
        "pad_path": Path("reference_layers") / str(year) / "prepared" / "pad_public_fs_overlay.shp",
        "tribal_path": Path("reference_layers") / str(year) / "tribal" / "bia_aian_national_lar.geojson",
        "landcover_path": Path(f"landcover_nlcd{year}_tcc{year}_forest10.tif"),
    }
    for name, path in references.items():
        if name != missing_name:
            path = module.DATA_ROOT / path
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    for path in (
        module.DATA_ROOT / "landcover_nlcd2024_tcc2023_forest10.tif",
        tmp_path / "AWS_INPUTS" / "pad_public_fs_overlay.shp",
        tmp_path / "AWS_INPUTS" / "bia_aian_national_lar.geojson",
        tmp_path / "AWS_INPUTS" / "landcover_nlcd2025_tcc2025_forest10.tif",
    ):
        if year == 2025 and path.name == "landcover_nlcd2025_tcc2025_forest10.tif":
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    output_dir = tmp_path / "output"
    monkeypatch.setattr(
        module.sys, "argv",
        [
            "run_state_production.py", "--year", str(year), "--gdb-path", "DE.gdb",
            "--output-dir", str(output_dir),
        ],
    )

    with pytest.raises(SystemExit) as error:
        module.main()

    assert 2 == error.value.code
    actual = capsys.readouterr().err
    assert f"Missing reference inputs for --year {year}" in actual
    assert f"--{missing_name.replace('_', '-')}" in actual
    assert references[missing_name].name in actual
    assert not output_dir.exists()


def test_final_output_table_contract_accepts_expected_deliverable_schema(final_output_source_table) -> None:
    schema = default_final_output_schema()
    source = final_output_source_table().rename(
        columns={
            "Centroid_X": "CENTROID_LONG_EPSG4269",
            "Centroid_Y": "CENTROID_LAT_EPSG4269",
            "owncd": "OWNCD",
            "ownership_id": "OWNERSHIP_ID",
        }
    )
    row = {}
    state_values = {"STATE_FIPS": "10", "STATE": "DE"}
    for column in schema.columns:
        if column in schema.landcover_proportion_columns:
            row[column] = 0.0
        elif column in schema.derived_columns:
            row[column] = 0
        elif column in state_values:
            row[column] = state_values[column]
        else:
            row[column] = source.loc[0, column]

    dataset = OwnershipDataset(table=pd.DataFrame([row]), id_col="PRCLDMPID")

    assert_final_output_table_contract(dataset)


def test_final_output_schema_places_state_columns_right_after_fips() -> None:
    columns = default_final_output_schema().columns

    expected = ("FIPS", "STATE_FIPS", "STATE", "PARCELAPN")
    got = columns[1:5]
    assert expected == got
    assert 64 == len(columns)


def test_final_output_table_contract_rejects_reordered_columns(final_output_source_table) -> None:
    schema = default_final_output_schema()
    dataset = OwnershipDataset(
        table=pd.DataFrame(columns=list(reversed(schema.columns))),
        id_col="PRCLDMPID",
    )

    with pytest.raises(ValueError, match="do not match the expected contract"):
        assert_final_output_table_contract(dataset)


def test_join_index_raster_contract_accepts_expected_deliverable_raster(tmp_path: Path) -> None:
    raster_path = tmp_path / "DE_join_index.tif"
    _write_raster(raster_path, np.array([[0, -1], [12, 13]], dtype=np.int32), dtype="int32", nodata=-1)

    assert_join_index_raster_contract(raster_path)


def test_encoded_raster_contract_accepts_expected_deliverable_raster(tmp_path: Path) -> None:
    raster_path = tmp_path / "DE_Final_Encoded.tif"
    valid_code = int(final_encoded_codes()[0]["raster_code"])
    _write_raster(raster_path, np.array([[0, valid_code], [valid_code, 0]], dtype=np.uint8), dtype="uint8", nodata=0)

    assert_encoded_ownership_landcover_raster_contract(raster_path)


def test_state_output_package_contains_only_expected_deliverables(tmp_path: Path) -> None:
    module = _load_run_state_production_module()
    zip_path = tmp_path / "DE.zip"
    final_table_path = tmp_path / "DE_Full_Data_Table.csv"
    join_index_path = tmp_path / "DE_join_index.tif"
    encoded_raster_path = tmp_path / "DE_Final_Encoded.tif"
    log_path = tmp_path / "DE_pipeline_log.json"
    scratch_path = tmp_path / "DE_landcover_crop.tif"

    final_table_path.write_text("JOIN_INDEX,PRCLDMPID\n7,parcel-1\n", encoding="utf-8")
    _write_raster(join_index_path, np.array([[0]], dtype=np.int32), dtype="int32", nodata=-1)
    _write_raster(encoded_raster_path, np.array([[0]], dtype=np.uint8), dtype="uint8", nodata=0)
    log_path.write_text('{"status":"ok"}\n', encoding="utf-8")
    scratch_path.write_text("not for packaging\n", encoding="utf-8")

    written_path = module.write_state_output_package(
        zip_path,
        final_table_path=final_table_path,
        join_index_path=join_index_path,
        encoded_raster_path=encoded_raster_path,
        log_path=log_path,
    )

    assert written_path == zip_path
    with zipfile.ZipFile(zip_path) as archive:
        assert sorted(archive.namelist()) == [
            "DE_Final_Encoded.tif",
            "DE_Full_Data_Table.csv",
            "DE_join_index.tif",
            "DE_pipeline_log.json",
        ]
        assert "DE_landcover_crop.tif" not in archive.namelist()
def test_run_state_production_main_rasterizes_geospatial_preprocessing_output(tmp_path: Path, monkeypatch) -> None:
    module = _load_run_state_production_module()
    gdb_path = tmp_path / "DE.gdb"
    county_path = tmp_path / "county.geojson"
    state_reference_path = tmp_path / "states.geojson"
    pad_path = tmp_path / "pad.shp"
    tribal_path = tmp_path / "tribal.geojson"
    landcover_path = tmp_path / "landcover.tif"
    output_dir = tmp_path / "output"
    work_dir = tmp_path / "work"
    gdb_path.mkdir()
    gpd.GeoDataFrame({"STATEFP": ["10"]}, geometry=[box(-1, -1, 2, 2)], crs="EPSG:4326").to_file(county_path, driver="GeoJSON")
    gpd.GeoDataFrame({"STATEFP": ["10"], "STUSPS": ["DE"]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326").to_file(state_reference_path, driver="GeoJSON")
    pad_path.write_text("", encoding="utf-8")
    tribal_path.write_text("{}", encoding="utf-8")
    _write_raster(landcover_path, np.array([[1]], dtype=np.uint8), dtype="uint8", nodata=0)

    parcel_table = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["parcel-1"],
            "JOIN_INDEX": [0],
            "PARCEL_AREA": [1.5],
            "Centroid_X": [-75.5],
            "Centroid_Y": [39.1],
            "COUNTY_NAME": ["Kent"],
            "OWN1": ["ALPHA LLC"],
            "OWN2": [""],
            "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )
    captured = {}

    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            gdb_path=gdb_path,
            output_dir=output_dir,
            work_dir=work_dir,
            console_progress=False,
            no_state_boundary=False,
            prepared_input_manifest=None,
            save_classified=None,
            load_classified=None,
            county_path=county_path,
            state_reference_path=state_reference_path,
            pad_path=pad_path,
            tribal_path=tribal_path,
            landcover_path=landcover_path,
            parcel_chunk_size=2,
            max_classification_workers=3,
        ),
    )
    prepared_gdb_path = tmp_path / "prepared" / "DE.gdb"
    scanned_gdb_paths = []

    def fake_find_skip_ranges(gdb_path, **kwargs):
        scanned_gdb_paths.append(gdb_path)
        return {"Parcels": [(1, 2)], "Propertypoints": [(4, 6)]}

    monkeypatch.setattr(module, "find_gdb_skip_ranges", fake_find_skip_ranges)
    monkeypatch.setattr(module, "prepare_state_gdb", lambda *args, **kwargs: prepared_gdb_path)

    def _fake_rasterize(input_table, landcover_raster_path, output_path, *, state_boundary):
        captured["has_crs"] = hasattr(input_table, "crs")
        captured["geometry_name"] = input_table.geometry.name
        captured["state_bounds"] = tuple(state_boundary.total_bounds)
        _write_raster(Path(output_path), np.array([[0]], dtype=np.int32), dtype="int32", nodata=-1)

    def _fake_crop(_, __, cropped_landcover_path):
        _write_raster(Path(cropped_landcover_path), np.array([[1]], dtype=np.uint8), dtype="uint8", nodata=0)

    class _StubOrchestrator:
        logger = None

        def classify_dataset(self, dataset, **kwargs):
            return dataset.assign(stage="classification", owncd=[41], cleaned_owner=["ALPHA LLC"])

        def match_dataset(self, dataset, **kwargs):
            return dataset.assign(
                stage="name_matching",
                ownership_id=["own-1"],
                ownership_seed_key=["seed-1"],
                household_id=[None],
                household_seed_key=[None],
            )

        def resolve_ownership_overrides(self, dataset):
            return dataset

        def apply_landcover_distributions(self, dataset, **kwargs):
            return dataset.assign(stage="landcover_distribution", **{"Open Water": [1.0]})

        def build_final_output_table(self, dataset):
            return OwnershipDataset(
                table=pd.DataFrame(
                    {
                        "JOIN_INDEX": [0],
                        "PRCLDMPID": ["parcel-1"],
                        "PARCEL_AREA": [1.5],
                        "CENTROID_LONG_EPSG4269": [-75.5],
                        "CENTROID_LAT_EPSG4269": [39.1],
                        "COUNTY_NAME": ["Kent"],
                        "OWNERSHIP_ID": ["own-1"],
                        "OWNCD": [41],
                    }
                ),
                stage="final_output",
                id_col="PRCLDMPID",
            )

    monkeypatch.setattr(module, "rasterize_parcel_join_index", _fake_rasterize)
    monkeypatch.setattr(module, "crop_landcover_to_join_index", _fake_crop)
    monkeypatch.setattr(module, "default_ownership_pipeline_orchestrator", lambda: _StubOrchestrator())
    monkeypatch.setattr(
        module,
        "build_encoded_ownership_landcover_raster",
        lambda *args, **kwargs: _write_raster(
            Path(kwargs["encoded_raster_path"]),
            np.array([[1]], dtype=np.uint8),
            dtype="uint8",
            nodata=0,
        ),
    )
    monkeypatch.setattr(module, "assert_join_index_raster_contract", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "assert_final_output_table_contract", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "assert_encoded_ownership_landcover_raster_contract", lambda *args, **kwargs: None)

    observed_gdb_paths: list[Path] = []
    observed_parcel_skip_ranges: list[object] = []
    observed_point_skip_ranges: list[object] = []
    observed_parcel_columns: list[object] = []

    def _fake_build_preprocessing_parcel_table(gdb_path_arg, *args, **kwargs):
        observed_gdb_paths.append(Path(gdb_path_arg))
        observed_parcel_skip_ranges.append(kwargs.get("parcel_skip_ranges"))
        observed_point_skip_ranges.append(kwargs.get("point_skip_ranges"))
        observed_parcel_columns.append(kwargs.get("parcel_columns"))
        return parcel_table.copy()

    monkeypatch.setattr(module, "build_preprocessing_parcel_table", _fake_build_preprocessing_parcel_table)

    exit_code = module.main()

    assert exit_code == 0
    assert [("FIPS", "PARCELAPN")] == observed_parcel_columns
    assert captured == {"has_crs": True, "geometry_name": "geometry", "state_bounds": (-1, -1, 2, 2)}
    assert observed_gdb_paths == [prepared_gdb_path]
    assert [prepared_gdb_path] == scanned_gdb_paths
    assert observed_parcel_skip_ranges == [[(1, 2)]]
    assert observed_point_skip_ranges == [[(4, 6)]]
    assert (output_dir / "DE.zip").exists()


def test_run_state_production_main_prints_local_progress_when_enabled(tmp_path: Path, monkeypatch, capsys) -> None:
    module = _load_run_state_production_module()
    gdb_path = tmp_path / "DE.gdb"
    county_path = tmp_path / "county.geojson"
    state_reference_path = tmp_path / "states.geojson"
    pad_path = tmp_path / "pad.shp"
    tribal_path = tmp_path / "tribal.geojson"
    landcover_path = tmp_path / "landcover.tif"
    output_dir = tmp_path / "output"
    work_dir = tmp_path / "work"
    gdb_path.mkdir()
    gpd.GeoDataFrame({"STATEFP": ["10"]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:4326").to_file(county_path, driver="GeoJSON")
    gpd.GeoDataFrame({"STATEFP": ["10"], "STUSPS": ["DE"]}, geometry=[box(0, 0, 2, 2)], crs="EPSG:4326").to_file(state_reference_path, driver="GeoJSON")
    pad_path.write_text("", encoding="utf-8")
    tribal_path.write_text("{}", encoding="utf-8")
    _write_raster(landcover_path, np.array([[1]], dtype=np.uint8), dtype="uint8", nodata=0)

    parcel_table = gpd.GeoDataFrame(
        {
            "PRCLDMPID": ["parcel-1"],
            "JOIN_INDEX": [0],
            "PARCEL_AREA": [1.5],
            "Centroid_X": [-75.5],
            "Centroid_Y": [39.1],
            "COUNTY_NAME": ["Kent"],
            "OWN1": ["ALPHA LLC"],
            "OWN2": [""],
            "geometry": [Polygon([(0, 0), (0, 1), (1, 1), (1, 0)])],
        },
        geometry="geometry",
        crs="EPSG:4326",
    )

    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: Namespace(
            gdb_path=gdb_path,
            output_dir=output_dir,
            work_dir=work_dir,
            console_progress=True,
            no_state_boundary=False,
            prepared_input_manifest=None,
            save_classified=None,
            load_classified=None,
            county_path=county_path,
            state_reference_path=state_reference_path,
            pad_path=pad_path,
            tribal_path=tribal_path,
            landcover_path=landcover_path,
            parcel_chunk_size=2,
            max_classification_workers=3,
        ),
    )
    monkeypatch.setattr(module, "find_gdb_skip_ranges", lambda gdb_path, **kwargs: {})
    monkeypatch.setattr(module, "prepare_state_gdb", lambda source_path, *args, **kwargs: source_path)
    monkeypatch.setattr(module, "build_preprocessing_parcel_table", lambda *args, **kwargs: parcel_table.copy())
    monkeypatch.setattr(module, "finalize_preprocessing_dataset", lambda parcel_table, **kwargs: OwnershipDataset(table=parcel_table.drop(columns="geometry"), id_col="PRCLDMPID"))

    class _StubOrchestrator:
        logger = None

        def classify_dataset(self, dataset, **kwargs):
            return dataset.assign(stage="classification", owncd=[41], cleaned_owner=["ALPHA LLC"])

        def match_dataset(self, dataset, **kwargs):
            return dataset.assign(
                stage="name_matching",
                ownership_id=["own-1"],
                ownership_seed_key=["seed-1"],
                household_id=[None],
                household_seed_key=[None],
            )

        def resolve_ownership_overrides(self, dataset):
            return dataset

        def apply_landcover_distributions(self, dataset, **kwargs):
            return dataset.assign(stage="landcover_distribution", **{"Open Water": [1.0]})

        def build_final_output_table(self, dataset):
            return OwnershipDataset(
                table=pd.DataFrame(
                    {
                        "JOIN_INDEX": [0],
                        "PRCLDMPID": ["parcel-1"],
                        "PARCEL_AREA": [1.5],
                        "CENTROID_LONG_EPSG4269": [-75.5],
                        "CENTROID_LAT_EPSG4269": [39.1],
                        "COUNTY_NAME": ["Kent"],
                        "OWNERSHIP_ID": ["own-1"],
                        "OWNCD": [41],
                    }
                ),
                stage="final_output",
                id_col="PRCLDMPID",
            )

    monkeypatch.setattr(module, "default_ownership_pipeline_orchestrator", lambda: _StubOrchestrator())
    monkeypatch.setattr(
        module,
        "rasterize_parcel_join_index",
        lambda *args, **kwargs: _write_raster(Path(args[2]), np.array([[0]], dtype=np.int32), dtype="int32", nodata=-1),
    )
    monkeypatch.setattr(
        module,
        "crop_landcover_to_join_index",
        lambda *args, **kwargs: _write_raster(Path(args[2]), np.array([[1]], dtype=np.uint8), dtype="uint8", nodata=0),
    )
    monkeypatch.setattr(
        module,
        "build_encoded_ownership_landcover_raster",
        lambda *args, **kwargs: _write_raster(
            Path(kwargs["encoded_raster_path"]),
            np.array([[1]], dtype=np.uint8),
            dtype="uint8",
            nodata=0,
        ),
    )
    monkeypatch.setattr(module, "assert_join_index_raster_contract", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "assert_final_output_table_contract", lambda *args, **kwargs: None)
    monkeypatch.setattr(module, "assert_encoded_ownership_landcover_raster_contract", lambda *args, **kwargs: None)

    exit_code = module.main()

    assert exit_code == 0
    output = capsys.readouterr().out
    assert "[started] local_run | state=DE" in output
    assert "monitor_pipeline_log.py" in output
    assert "[completed] state_boundary" in output
    assert "[completed] state_input" in output
    assert "[completed] classification" in output
    assert "[completed] state_packaging" in output
    assert str(output_dir / "DE.zip") in output
