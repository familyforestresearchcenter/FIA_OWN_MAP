import geopandas as gpd
import pandas as pd
import pyogrio
import pytest
from shapely.geometry import box

from ownership_huc_analysis.logging import HucValueError, build_huc_logger
from ownership_pipeline.helpers.schemas.final_output_schema import default_final_output_schema
from ownership_huc_analysis.delivery import build_delivery_package, build_readme

HUC8 = "04300108"
FOLDER = f"{HUC8}_Lake_Champlain"


def _write_inputs(tmp_path, csv_ids=("0001", "0002", "0003"), gdb_ids=("0001", "0002", "0003"), pct=(100.0, 40.0, 5.5)):
    parcels = gpd.GeoDataFrame(
        {
            "PRCLDMPID": list(gdb_ids), "PARCELAPN": [f"APN{i}" for i in gdb_ids], "FIPS": "36031", "SOURCE_STATE": "NY",
            "PCT_IN_HUC": list(pct)[: len(gdb_ids)], "PARCEL_AREA_FULL": [12.5, 33.75, 266.0][: len(gdb_ids)],
        },
        geometry=[box(i, 0, i + 1, 1) for i, _ in enumerate(gdb_ids)], crs="EPSG:4269",
    )
    gdb = tmp_path / f"{HUC8}.gdb"
    pyogrio.write_dataframe(parcels, gdb, layer="parcels", driver="OpenFileGDB", promote_to_multi=True, geometry_type="MultiPolygon")
    columns = default_final_output_schema().columns
    table = pd.DataFrame({column: "0" for column in columns}, index=range(len(csv_ids)))
    table["PRCLDMPID"] = list(csv_ids)
    table["PARCEL_AREA"] = [12.5 + i for i in range(len(csv_ids))]
    table["STATE"] = ["NY", "NY", "VT"][: len(csv_ids)]
    table["OWNCD"] = ["45", "45", "-99"][: len(csv_ids)]
    table["OWN1"] = "SYNTHETIC OWNER"
    csv = tmp_path / "table.csv"
    table.to_csv(csv, index=False)
    (tmp_path / f"{HUC8}_symbology_preview.png").write_bytes(b"synthetic-png")
    return gdb, csv


def test_delivery_gpkg_has_only_approved_fields_and_preserves_strings(tmp_path) -> None:
    gdb, csv = _write_inputs(tmp_path)

    metrics = build_delivery_package(HUC8, gdb, csv, tmp_path / "out")

    got = pyogrio.read_dataframe(tmp_path / "out" / FOLDER / f"{HUC8}_Parcels.gpkg", layer="parcels")
    expected_columns = ["PRCLDMPID", "FIPS", "PARCELAPN", "PARCEL_AREA", "STATE", "PCT_IN_HUC", "PARCEL_AREA_FULL", "geometry"]
    assert expected_columns == list(got.columns)
    assert ["0001", "0002", "0003"] == sorted(got["PRCLDMPID"])
    assert [12.5, 13.5, 14.5] == sorted(got["PARCEL_AREA"])
    assert 4269 == got.crs.to_epsg()
    assert 3 == metrics["parcel_count"]
    got_csv = pd.read_csv(tmp_path / "out" / FOLDER / f"{HUC8}_Full_Data_Table.csv", dtype=str, keep_default_na=False)
    expected_csv_columns = [*default_final_output_schema().columns, "PCT_IN_HUC", "PARCEL_AREA_FULL"]
    assert expected_csv_columns == list(got_csv.columns)
    assert [("100.0", "12.5"), ("40.0", "33.75"), ("5.5", "266.0")] == list(zip(got_csv["PCT_IN_HUC"], got_csv["PARCEL_AREA_FULL"]))
    assert pd.read_csv(csv, dtype=str).equals(got_csv[list(default_final_output_schema().columns)])
    assert b"synthetic-png" == (tmp_path / "out" / FOLDER / f"{HUC8}_symbology_preview.png").read_bytes()
    assert not (tmp_path / "out" / f"{FOLDER}.staging").exists()


def test_delivery_fails_when_clip_values_are_missing(tmp_path) -> None:
    gdb, csv = _write_inputs(tmp_path, pct=(100.0, float("nan"), 5.5))
    logger = build_huc_logger(None)

    with pytest.raises(HucValueError, match="missing PCT_IN_HUC"):
        build_delivery_package(HUC8, gdb, csv, tmp_path / "out", logger)

    assert not (tmp_path / "out" / FOLDER).exists()
    assert not (tmp_path / "out" / f"{FOLDER}.staging").exists()


def test_delivery_fails_when_parcels_and_csv_do_not_match_one_to_one(tmp_path) -> None:
    gdb, csv = _write_inputs(tmp_path, csv_ids=("0001", "0002"))
    logger = build_huc_logger(None)

    with pytest.raises(HucValueError, match="1:1"):
        build_delivery_package(HUC8, gdb, csv, tmp_path / "out", logger)

    got_codes = [event["issue_code"] for event in logger.events if event["event_type"] == "issue"]
    assert ["HUC_INPUT_INVALID"] == got_codes
    assert not (tmp_path / "out" / FOLDER).exists()
    assert not (tmp_path / "out" / f"{FOLDER}.staging").exists()


def test_readme_contains_counts_and_all_schema_columns(tmp_path) -> None:
    _, csv = _write_inputs(tmp_path)
    table = pd.read_csv(csv, dtype=str, usecols=["PRCLDMPID", "PARCEL_AREA", "STATE", "OWNCD"])

    got = build_readme(HUC8, "Lake_Champlain", table)

    assert "Parcels: 3 (NY 2, VT 1)" in got
    assert "| 45 | Family | classifier | 2 |" in got
    assert "| -99 | Missing or incomplete ownership attributes | missing_or_incomplete_attributes | 1 |" in got
    assert "| LC_41_PROP | " in got
    assert "| PCT_IN_HUC | " in got and "| PARCEL_AREA_FULL | " in got
    assert f"{len(default_final_output_schema().columns) + 2} columns" in got
    missing = [column for column in default_final_output_schema().columns if f"`{column}`" not in got and f"| {column} |" not in got]
    assert [] == missing


def test_delivery_refuses_existing_folder_unless_overwrite(tmp_path) -> None:
    gdb, csv = _write_inputs(tmp_path)
    build_delivery_package(HUC8, gdb, csv, tmp_path / "out")
    marker = tmp_path / "out" / FOLDER / "marker.txt"
    marker.write_text("old")

    with pytest.raises(FileExistsError):
        build_delivery_package(HUC8, gdb, csv, tmp_path / "out")
    assert marker.exists()

    build_delivery_package(HUC8, gdb, csv, tmp_path / "out", overwrite=True)
    assert not marker.exists()
    assert (tmp_path / "out" / FOLDER / f"{HUC8}_README.md").exists()
