from pathlib import Path

import pandas as pd

import pytest

from ownership_pipeline import (
    OwnershipDataset,
    apply_ownership_overrides,
    build_final_output_table,
)
from ownership_classifier.schemas.io import ClassificationRow
from ownership_classifier.schemas.results import (
    ClassificationFeatureResult,
    ClassificationReconciliationResult,
    ClassificationResult,
    HardGateResult,
    LinearModelInferenceResult,
)
from ownership_pipeline.encoding_resources import encoding_dictionary_payload


def test_ownership_dataset_from_csv_keeps_only_requested_columns(tmp_path: Path) -> None:
    csv_path = tmp_path / "owners.csv"
    csv_path.write_text(
        "source_id,owner1,owner2,drop_me\n"
        "1,ALPHA LLC,,noise\n",
        encoding="utf-8",
    )

    dataset = OwnershipDataset.from_csv(
        csv_path,
        keep_columns=("source_id", "owner1"),
        id_col="source_id",
    )

    assert list(dataset.table.columns) == ["source_id", "owner1"]
    assert dataset.id_col == "source_id"


def test_ownership_dataset_assign_returns_new_stage_view() -> None:
    dataset = OwnershipDataset(table=pd.DataFrame({"source_id": ["1"], "owner1": ["ALPHA LLC"]}))

    updated = dataset.assign(stage="classification", owncd=[41])

    assert dataset.stage == "input"
    assert "owncd" not in dataset.table.columns
    assert updated.stage == "classification"
    assert updated.table.loc[0, "owncd"] == 41


def test_classification_context_frame_normalizes_text_columns() -> None:
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "source_id": ["1", "2"],
                "owner1": [" ALPHA LLC ", None],
                "owner2": ["", " BETA "],
                "state": [" de ", None],
                "county": [" Kent ", "  "],
            }
        )
    )

    frame = dataset.classification_context_frame()

    assert frame.to_dict(orient="records") == [
        {"owner1": "ALPHA LLC", "owner2": "", "state": "de"},
        {"owner1": "", "owner2": "BETA", "state": ""},
    ]


def test_ownership_dataset_from_parcel_table_drops_geometry() -> None:
    parcel_table = __import__("geopandas").GeoDataFrame(
        {"PRCLDMPID": ["1"], "geometry": [__import__("shapely.geometry").geometry.Point(0, 0)]},
        geometry="geometry",
        crs="EPSG:4269",
    )

    dataset = OwnershipDataset.from_parcel_table(parcel_table)

    assert dataset.id_col == "PRCLDMPID"
    assert "geometry" not in dataset.table.columns


def test_build_final_output_table_applies_final_names(final_output_source_table) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table(
            PRCLDMPID=["1", "2", "3", "4"],
            JOIN_INDEX=[10, 11, 12, 13],
            PARCEL_AREA=[1.0, 2.0, 3.0, 4.0],
            Centroid_X=[-100.0, -101.0, -102.0, -103.0],
            Centroid_Y=[40.0, 41.0, 42.0, 43.0],
            ownership_id=["own-1", "own-2", "own-3", "own-4"],
            owncd=[44, 25, 31, 41],
            **{
                "Open Water": [0.1, 0.2, 0.3, 0.4],
                "Deciduous Forest": [0.9, 0.8, 0.7, 0.6],
            },
        ),
        id_col="PRCLDMPID",
    )

    got = build_final_output_table(dataset)

    expected_values = {
        "OWNCD": [44, 25, 31, 41],
        "OWNERSHIP_ID": ["own-1", "own-2", "own-3", "own-4"],
        "CENTROID_LONG_EPSG4269": [-100.0, -101.0, -102.0, -103.0],
        "CENTROID_LAT_EPSG4269": [40.0, 41.0, 42.0, 43.0],
        "LC_11_PROP": [0.1, 0.2, 0.3, 0.4],
        "LC_41_PROP": [0.9, 0.8, 0.7, 0.6],
        "LC_21_PROP": [0.0, 0.0, 0.0, 0.0],
        "LC_101_PROP": [0.0, 0.0, 0.0, 0.0],
    }
    assert "final_output" == got.stage
    for column, expected in expected_values.items():
        assert expected == got.table[column].tolist(), column
    expected_columns = [
        "PRCLDMPID",
        "FIPS",
        "STATE_FIPS",
        "STATE",
        "PARCELAPN",
        "CENTROID_LONG_EPSG4269",
        "CENTROID_LAT_EPSG4269",
        "PARCEL_AREA",
        "COUNTY_FIPS",
        "COUNTY_NAME",
        "IL_Flag",
        "GOV_Flag",
        "OWN1",
        "OWN2",
        "MCAREOFNAM",
        "MHSNUMB",
        "MPREDIR",
        "MSTNAME",
        "MMODE",
        "MUNITPRFX",
        "MUNITNUM",
        "MCITY",
        "MSTATE",
        "MZIP",
        "MZIP4",
        "LC_0_PROP",
        "LC_11_PROP",
        "LC_12_PROP",
        "LC_21_PROP",
        "LC_22_PROP",
        "LC_23_PROP",
        "LC_24_PROP",
        "LC_31_PROP",
        "LC_41_PROP",
        "LC_42_PROP",
        "LC_43_PROP",
        "LC_51_PROP",
        "LC_52_PROP",
        "LC_71_PROP",
        "LC_72_PROP",
        "LC_73_PROP",
        "LC_74_PROP",
        "LC_81_PROP",
        "LC_82_PROP",
        "LC_90_PROP",
        "LC_95_PROP",
        "LC_101_PROP",
        "LC_102_PROP",
        "LC_103_PROP",
        "LC_104_PROP",
        "LC_105_PROP",
        "OWNERSHIP_ID",
        "OWNCD",
        "household_id",
        "is_junior",
        "classification_source",
        "classification_reason",
        "Total_Parcels_Owned",
        "Forest_Total",
        "Forest_Area",
        "Total_Forest_Acres_Owned",
        "Forest_Parcel",
        "Total_Forest_Parcels_Owned",
        "JOIN_INDEX",
    ]
    assert expected_columns == list(got.table.columns)


def test_apply_ownership_overrides_resolves_tribal_and_unknown_public_flags() -> None:
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "PRCLDMPID": ["1", "2", "3", "4"],
                "owncd": [-99, -99, -99, 41],
                "OWNERSHIP_OVERRIDE_FLAG": [1, 2, 3, 3],
            }
        ),
        id_col="PRCLDMPID",
    )

    result = apply_ownership_overrides(dataset)

    assert result.stage == "ownership_overrides"
    assert result.table.loc[0, "owncd"] == 44
    assert result.table.loc[1, "owncd"] == 26
    assert result.table.loc[2, "owncd"] == 13
    assert result.table.loc[3, "owncd"] == 41


def test_build_final_output_table_derives_state_columns_per_row_from_fips(final_output_source_table) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table(
            PRCLDMPID=["a", "b", "c", "d", "e"],
            FIPS=["06037", "01001", "37001", "50007", "72001"],
        ),
        id_col="PRCLDMPID",
    )

    got = build_final_output_table(dataset).table

    expected_state_fips = ["06", "01", "37", "50", "72"]
    expected_state = ["CA", "AL", "NC", "VT", "PR"]
    assert expected_state_fips == got["STATE_FIPS"].tolist()
    assert expected_state == got["STATE"].tolist()
    assert ["06037", "01001", "37001", "50007", "72001"] == got["FIPS"].tolist()


@pytest.mark.parametrize("bad_fips", ["00001", "99001", "", None])
def test_build_final_output_table_rejects_unknown_state_prefix(final_output_source_table, bad_fips) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table(PRCLDMPID=["a", "b"], FIPS=["06037", bad_fips]),
        id_col="PRCLDMPID",
    )

    with pytest.raises(ValueError, match="unknown state prefix"):
        build_final_output_table(dataset)


def test_state_fips_mapping_is_unique_and_well_formed() -> None:
    from ownership_pipeline.helpers.schemas.final_output_schema import STATE_FIPS_TO_USPS

    got = STATE_FIPS_TO_USPS
    assert all(len(key) == 2 and key.isdigit() for key in got)
    assert all(len(value) == 2 and value.isupper() for value in got.values())
    assert len(set(got.values())) == len(got)
    assert {"NY", "VT", "NC", "SC", "TN", "WI", "DC"} <= set(got.values())


def test_build_final_output_table_keeps_mailing_block_text_and_combined_address_unchanged(final_output_source_table) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table(
            MUNITPRFX=["APT"], MUNITNUM=["007"], MCITY=["TUCSON"], MSTATE=["AZ"], MZIP=["01234"], MZIP4=["0056"],
            MHSNUMB=["12"], MPREDIR=["N"], MSTNAME=["PINE"], MMODE=["RD"],
        ),
        id_col="PRCLDMPID",
    )

    got = build_final_output_table(dataset).table.loc[0]

    expected = {
        "MUNITPRFX": "APT", "MUNITNUM": "007", "MCITY": "TUCSON", "MSTATE": "AZ", "MZIP": "01234", "MZIP4": "0056",
    }
    assert expected == {column: got[column] for column in expected}
    # combined_address (name-matching input) must ignore the new mailing fields.
    expected_address = "12 N PINE RD"
    got_address = OwnershipDataset(table=dataset.table.assign(owncd=45)).to_name_match_rows()[0].combined_address
    assert expected_address == got_address


def test_build_final_output_table_requires_join_key_source(final_output_source_table) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table().drop(columns=["JOIN_INDEX"]),
        id_col="PRCLDMPID",
    )

    with pytest.raises(KeyError, match="Missing raster join key source"):
        build_final_output_table(dataset)


def test_build_final_output_table_derives_forest_columns_in_acres(final_output_source_table) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table(
            PRCLDMPID=["a", "b", "c", "d"],
            PARCEL_AREA=[1.0, 1.0, 2.0, 4.0],
            LC_41_PROP=[0.5, 0.75, 0.0, 0.25],
            LC_90_PROP=[0.0, 0.0, 0.0, 0.25],
            LC_101_PROP=[0.0, 0.0, 0.25, 0.0],
            LC_82_PROP=[0.5, 0.25, 0.75, 0.5],
        ),
        id_col="PRCLDMPID",
    )

    got = build_final_output_table(dataset).table

    expected_forest_total = [0.5, 0.75, 0.25, 0.5]
    # PARCEL_AREA is already acres: Forest_Area = Forest_Total * PARCEL_AREA with no conversion.
    expected_forest_area = [0.5, 0.75, 0.5, 2.0]
    # Boundary: exactly 0.5 acres is not a forest parcel; strictly more is.
    expected_forest_parcel = [0, 1, 0, 1]
    assert expected_forest_total == got["Forest_Total"].tolist()
    assert expected_forest_area == got["Forest_Area"].tolist()
    assert expected_forest_parcel == got["Forest_Parcel"].tolist()


def test_build_final_output_table_derives_per_owner_totals(final_output_source_table) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table(
            PRCLDMPID=["a", "b", "c", "d"],
            PARCEL_AREA=[2.0, 4.0, 8.0, 1.0],
            LC_41_PROP=[0.5, 0.5, 0.25, 1.0],
            ownership_id=["own-1", "own-1", "own-2", "own-3"],
        ),
        id_col="PRCLDMPID",
    )

    got = build_final_output_table(dataset).table

    expected_parcels = [2, 2, 1, 1]
    expected_acres = [3.0, 3.0, 2.0, 1.0]
    expected_forest_parcels = [2, 2, 1, 1]
    assert expected_parcels == got["Total_Parcels_Owned"].tolist()
    assert expected_acres == got["Total_Forest_Acres_Owned"].tolist()
    assert expected_forest_parcels == got["Total_Forest_Parcels_Owned"].tolist()


def test_build_final_output_table_requires_full_table_source_columns(final_output_source_table) -> None:
    dataset = OwnershipDataset(
        table=final_output_source_table().drop(columns=["FIPS", "classification_reason"]),
        id_col="PRCLDMPID",
    )

    with pytest.raises(KeyError, match="FIPS") as error:
        build_final_output_table(dataset)

    expected = "classification_reason"
    got = str(error.value)
    assert expected in got


def test_landcover_dictionary_json_captures_collapsed_groups_and_forest_flags() -> None:
    payload = encoding_dictionary_payload()
    landcover_by_code = {entry["code"]: entry for entry in payload["landcover_classes"]}
    group_by_key = {entry["key"]: entry for entry in payload["landcover_encoding_groups"]}
    forested_codes = tuple(entry["code"] for entry in payload["landcover_classes"] if entry["is_forested"])

    assert len(payload["landcover_classes"]) == 26
    assert landcover_by_code[0]["final_encoding_group"] == "unknown"
    assert landcover_by_code[0]["is_forested"] is False
    assert landcover_by_code[21]["final_encoding_group"] == "developed"
    assert landcover_by_code[24]["collapse_in_final_encoding"] is True
    assert tuple(group_by_key["developed"]["codes"]) == (21, 22, 23, 24)
    assert landcover_by_code[31]["final_encoding_group"] == "barren_ice_sparse"
    assert landcover_by_code[12]["final_encoding_group"] == "barren_ice_sparse"
    assert landcover_by_code[41]["is_forested"] is True
    assert landcover_by_code[90]["is_forested"] is True
    assert landcover_by_code[95]["is_forested"] is False
    assert landcover_by_code[101]["source"] == "tcc_recoded"
    assert landcover_by_code[105]["is_forested"] is True
    assert 101 in forested_codes


def _classification_result(source_id: str, feature_values: dict[str, bool]) -> ClassificationResult:
    return ClassificationResult(
        row=ClassificationRow(source_id=source_id, owner1="ALPHA", owner2=None, state=None, county=None),
        normalized="ALPHA",
        hard_gate=HardGateResult(),
        features=ClassificationFeatureResult(feature_values=feature_values),
        model=LinearModelInferenceResult(available=False, top_label=None),
        reconciliation=ClassificationReconciliationResult(final_class=45, source="model"),
    )


def test_with_classification_results_sets_is_junior_and_propagates_to_name_match_rows() -> None:
    dataset = OwnershipDataset(table=pd.DataFrame({"source_id": ["1"], "owner1": ["ALPHA"]}))

    result = dataset.with_classification_results([_classification_result("1", {"contains_junior": True})])

    got = (bool(result.table.loc[0, "is_junior"]), result.to_name_match_rows()[0].is_junior)
    expected = (True, True)
    assert got == expected


def test_with_classification_results_is_junior_false_when_features_empty() -> None:
    dataset = OwnershipDataset(table=pd.DataFrame({"source_id": ["1"], "owner1": ["ALPHA"]}))

    result = dataset.with_classification_results([_classification_result("1", {})])

    got = (bool(result.table.loc[0, "is_junior"]), result.to_name_match_rows()[0].is_junior)
    expected = (False, False)
    assert got == expected


def test_to_name_match_rows_defaults_missing_flags_and_builds_mailing_address() -> None:
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "source_id": ["1"],
                "owncd": [45],
                "owner1": ["ALPHA FAMILY"],
                "owner2": [None],
                "cleaned_owner": ["ALPHA FAMILY"],
                "MHSNUMB": ["12"],
                "MPREDIR": [None],
                "MSTNAME": ["PINE"],
                "MMODE": ["RD"],
            }
        ),
        id_col="source_id",
    )

    got = dataset.to_name_match_rows()[0]

    expected = ("12 PINE RD", False, False)
    assert (got.combined_address, got.is_junior, got.is_unavailable) == expected


def test_to_name_match_columns_hold_the_same_values_as_rows() -> None:
    dataset = OwnershipDataset(
        table=pd.DataFrame(
            {
                "source_id": [1, 2, 3],
                "owncd": [45, 41, -99],
                "owner1": ["ALPHA FAMILY", " beta llc ", None],
                "owner2": [None, "GAMMA", ""],
                "cleaned_owner": ["ALPHA FAMILY", None, "X"],
                "MHSNUMB": [12.0, None, 7.0],
                "MSTNAME": ["PINE", "OAK", None],
                "is_junior": [True, None, False],
            }
        ),
    )

    rows = dataset.to_name_match_rows()
    columns = dataset.to_name_match_columns()

    assert columns.to_rows() == rows


def test_to_name_match_rows_zero_row_table_returns_empty_rows() -> None:
    table = pd.DataFrame({"source_id": [], "owner1": [], "MHSNUMB": [], "MSTNAME": []}, dtype=object)

    got = OwnershipDataset(table=table).to_name_match_rows()

    assert got == ()


@pytest.mark.parametrize(
    ("columns", "expected"),
    [
        pytest.param(
            {"MHSNUMB": ["12"], "MPREDIR": ["N"], "MSTNAME": ["PINE"], "MMODE": ["RD"]},
            "12 N PINE RD",
            id="parts-in-legacy-order",
        ),
        pytest.param({"MSTNAME": ["PINE"], "combined_address": ["1 OAK ST"]}, "1 OAK ST", id="present-column-wins"),
        pytest.param({"combined_address": [None]}, "", id="present-column-missing-value"),
        pytest.param({}, "", id="no-address-columns"),
        pytest.param(
            {"MHSNUMB": [pd.NA], "MPREDIR": [None], "MSTNAME": ["PINE"], "MMODE": [pd.NA]},
            "PINE",
            id="na-and-none-parts",
        ),
        pytest.param(
            {"MHSNUMB": ["  12 "], "MPREDIR": [""], "MSTNAME": ["PINE   CREEK"], "MMODE": [" RD"]},
            "12 PINE CREEK RD",
            id="whitespace-collapsed",
        ),
        pytest.param(
            {"MHSNUMB": [12.0], "MSTNAME": ["PINE"]},
            "12 PINE",
            id="float-house-number",
        ),
        pytest.param(
            {"MHSNUMB": [12.0, None], "MSTNAME": ["PINE", "OAK"]},
            "12 PINE",
            id="float-house-number-with-nan",
        ),
        pytest.param({"MHSNUMB": ["N15084"], "MSTNAME": ["PINE"]}, "N15084 PINE", id="text-house-number-kept"),
    ],
)
def test_to_name_match_rows_combined_address(columns: dict[str, list[object]], expected: str) -> None:
    size = max((len(values) for values in columns.values()), default=1)
    table = pd.DataFrame({"source_id": [str(index) for index in range(size)], "owncd": 45, **columns})

    got = OwnershipDataset(table=table).to_name_match_rows()[0].combined_address

    assert got == expected


def test_to_name_match_rows_nan_house_number_row_is_empty_part() -> None:
    table = pd.DataFrame({"source_id": ["1", "2"], "owncd": 45, "MHSNUMB": [12.0, None], "MSTNAME": ["PINE", "OAK"]})

    got = tuple(row.combined_address for row in OwnershipDataset(table=table).to_name_match_rows())

    expected = ("12 PINE", "OAK")
    assert got == expected


@pytest.mark.parametrize(
    ("junior", "unavailable", "expected"),
    [
        pytest.param([True, None, pd.NA], [None, pd.NA, True], ((True, False), (False, False), (False, True)), id="object-none-na"),
        pytest.param([True, False, None], [False, True, None], ((True, False), (False, True), (False, False)), id="mixed-bool-none"),
    ],
)
def test_to_name_match_rows_flags_treat_missing_as_false(
    junior: list[object], unavailable: list[object], expected: tuple[tuple[bool, bool], ...]
) -> None:
    table = pd.DataFrame(
        {
            "source_id": ["1", "2", "3"],
            "owncd": 45,
            "is_junior": pd.Series(junior, dtype=object),
            "is_unavailable": pd.Series(unavailable, dtype=object),
        }
    )

    got = tuple((row.is_junior, row.is_unavailable) for row in OwnershipDataset(table=table).to_name_match_rows())

    assert got == expected


def test_to_name_match_rows_cleaned_owner_nan_becomes_empty() -> None:
    table = pd.DataFrame({"source_id": ["1", "2"], "owncd": 45, "cleaned_owner": [None, "ALPHA"]})

    got = tuple(row.cleaned_owner for row in OwnershipDataset(table=table).to_name_match_rows())

    expected = ("", "ALPHA")
    assert got == expected

