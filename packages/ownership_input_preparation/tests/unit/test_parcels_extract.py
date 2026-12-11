from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import pytest

from ownership_input_preparation.extract.parcels import (
    assign_join_index,
    calculate_parcel_metrics,
    clean_parcels,
    preprocess_parcels_from_gdb,
    read_parcels,
)


INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", Path(__file__).resolve().parents[4] / "INPUTS"))
DE_GDB_PATH = INPUTS_ROOT / "State_GDBs" / "Completed" / "DE.gdb"
TX_GDB_PATH = INPUTS_ROOT / "State_GDBs" / "Completed" / "TX.gdb"


def test_parcel_spatial_table_reads_and_preprocesses_real_de_gdb() -> None:
    if not DE_GDB_PATH.exists():
        pytest.skip(f"Missing real test fixture: {DE_GDB_PATH}")
    result = preprocess_parcels_from_gdb(
        DE_GDB_PATH,
        keep_columns=("PRCLDMPID", "geometry"),
        rows=1000,
    )

    assert str(result.attrs["metadata"]["layer_name"]).lower() == "parcels"
    assert "PRCLDMPID" in result.columns
    assert "geometry" in result.columns
    assert result.crs.to_string() == "EPSG:4269"
    assert len(result) == 1000
    assert result["PRCLDMPID"].notna().all()
    assert "JOIN_INDEX" in result.columns
    assert "PARCEL_AREA" in result.columns
    assert "Centroid" in result.columns
    assert "Centroid_X" in result.columns
    assert "Centroid_Y" in result.columns


def test_parcel_spatial_table_area_matches_5070_acre_formula() -> None:
    if not DE_GDB_PATH.exists():
        pytest.skip(f"Missing real test fixture: {DE_GDB_PATH}")
    parcel_table = read_parcels(
        DE_GDB_PATH,
        keep_columns=("PRCLDMPID", "geometry"),
        rows=100,
    )
    parcel_table = clean_parcels(parcel_table, keep_columns=("PRCLDMPID", "geometry"))

    result = calculate_parcel_metrics(assign_join_index(parcel_table))
    expected_area = parcel_table.to_crs("EPSG:5070").geometry.area / 4046.8564224

    assert result.crs.to_string() == "EPSG:4269"
    assert "JOIN_INDEX" in result.columns
    assert pd.Series(result["PARCEL_AREA"]).round(9).equals(pd.Series(expected_area).round(9))
    assert "Centroid" in result.columns
    assert "Centroid_X" in result.columns
    assert "Centroid_Y" in result.columns


def test_assign_join_index_honors_start_index() -> None:
    if not DE_GDB_PATH.exists():
        pytest.skip(f"Missing real test fixture: {DE_GDB_PATH}")
    parcel_table = read_parcels(
        DE_GDB_PATH,
        keep_columns=("PRCLDMPID", "geometry"),
        rows=3,
    )
    parcel_table = clean_parcels(parcel_table, keep_columns=("PRCLDMPID", "geometry"))

    result = assign_join_index(parcel_table, start_index=5)

    assert list(result["JOIN_INDEX"]) == [5, 6, 7]


def test_read_parcels_skips_supplied_bad_ranges(monkeypatch) -> None:
    calls: list[tuple[int, int]] = []

    monkeypatch.setattr(
        "ownership_input_preparation.extract.parcels.pyogrio.read_info",
        lambda path, *, layer: {"features": 6},
    )

    def fake_read_file(path, *, layer, engine, columns, rows):
        calls.append((rows.start, rows.stop))
        return pd.DataFrame({"PRCLDMPID": [f"id-{index}" for index in range(rows.start, rows.stop)], "geometry": [None] * (rows.stop - rows.start)})

    monkeypatch.setattr("ownership_input_preparation.extract.parcels.gpd.read_file", fake_read_file)

    parcel_table = read_parcels("AZ.gdb", keep_columns=("PRCLDMPID",), skip_ranges=[(2, 4)])

    assert calls == [(0, 2), (4, 6)]
    assert list(parcel_table["PRCLDMPID"]) == ["id-0", "id-1", "id-4", "id-5"]


def test_parcel_spatial_table_tx_scale_smoke_is_opt_in() -> None:
    if os.environ.get("OWNERSHIP_PIPELINE_ENABLE_LARGE_GDB") != "1":
        pytest.skip("Set OWNERSHIP_PIPELINE_ENABLE_LARGE_GDB=1 to run the TX parcel smoke test.")

    result = preprocess_parcels_from_gdb(
        TX_GDB_PATH,
        keep_columns=("PRCLDMPID", "geometry"),
        rows=5000,
    )

    assert len(result) == 5000
    assert result.crs.to_string() == "EPSG:4269"
    assert "JOIN_INDEX" in result.columns
    assert "PARCEL_AREA" in result.columns
    assert "Centroid" in result.columns
