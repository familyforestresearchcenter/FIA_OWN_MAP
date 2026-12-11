from __future__ import annotations

from ...dataset import OwnershipDataset
from ownership_shared.schemas.final_output import STATE_FIPS_TO_USPS, default_final_output_schema

FOREST_PARCEL_MIN_ACRES = 0.5

def build_final_output_table(
    dataset: OwnershipDataset,
    *,
    raster_join_source_candidates: tuple[str, ...] = ("PARCEL_RASTER_ID", "JOIN_INDEX"),
) -> OwnershipDataset:
    schema = default_final_output_schema()
    start_ids = set(dataset.table[dataset.id_col].dropna().astype(str))
    table = dataset.table.copy()

    join_source = None
    for column in raster_join_source_candidates:
        if column in table.columns:
            join_source = column
            break
    if join_source is None:
        raise KeyError(
            "Missing raster join key source. Expected one of: "
            + ", ".join(raster_join_source_candidates)
        )

    rename_map = {
        "Centroid_X": "CENTROID_LONG_EPSG4269",
        "Centroid_Y": "CENTROID_LAT_EPSG4269",
        "owncd": "OWNCD",
        "ownership_id": "OWNERSHIP_ID",
    }
    rename_map.update(schema.rename_map)
    table["JOIN_INDEX"] = table[join_source].astype(int)
    table = table.rename(columns=rename_map)

    for column in schema.landcover_proportion_columns:
        if column not in table.columns:
            table[column] = 0.0

    missing_required: list[str] = []
    for column in schema.required_columns:
        if column not in table.columns:
            missing_required.append(column)
    if missing_required:
        raise KeyError(f"Missing required final output columns: {missing_required}")

    table = _add_state_columns(table)
    table = _add_forest_and_owner_totals(table, schema)
    table = table.loc[:, list(schema.columns)].copy()
    end_ids = set(table[dataset.id_col].dropna().astype(str))
    if start_ids != end_ids:
        missing_ids = sorted(start_ids - end_ids)
        extra_ids = sorted(end_ids - start_ids)
        raise RuntimeError(f"Final output coverage changed: missing={len(missing_ids)} extra={len(extra_ids)}")
    if len(table) != len(dataset.table):
        raise RuntimeError(
            f"Final output row count changed: started with {len(dataset.table)} rows and ended with {len(table)} rows"
        )

    return OwnershipDataset(
        table=table,
        stage="final_output",
        id_col=dataset.id_col,
        geometry_col=dataset.geometry_col,
        metadata=dict(dataset.metadata),
    )


def _add_state_columns(table):
    # Per-row from the 5-digit county FIPS: HUC runs span states, so the run code cannot be used.
    state_fips = table["FIPS"].astype("string").str.strip().str[:2]
    state = state_fips.map(STATE_FIPS_TO_USPS)
    invalid = state.isna()
    if invalid.any():
        bad = sorted(table.loc[invalid, "FIPS"].astype(str).unique())[:10]
        raise ValueError(f"FIPS values with unknown state prefix ({int(invalid.sum())} rows): {bad}")
    table["STATE_FIPS"] = state_fips.astype(object)
    table["STATE"] = state.astype(object)
    return table


def _add_forest_and_owner_totals(table, schema):
    owner_groups = table.groupby("OWNERSHIP_ID", dropna=False)
    table["Total_Parcels_Owned"] = owner_groups["OWNERSHIP_ID"].transform("size")
    table["Forest_Total"] = table[list(schema.forest_proportion_columns)].astype("float64").sum(axis=1)
    # PARCEL_AREA is already in acres (area_m2 / 4046.8564224), so no km2 conversion is applied.
    table["Forest_Area"] = table["Forest_Total"] * table["PARCEL_AREA"]
    table["Forest_Parcel"] = (table["Forest_Area"] > FOREST_PARCEL_MIN_ACRES).astype(int)
    owner_groups = table.groupby("OWNERSHIP_ID", dropna=False)
    table["Total_Forest_Acres_Owned"] = owner_groups["Forest_Area"].transform("sum")
    table["Total_Forest_Parcels_Owned"] = owner_groups["Forest_Parcel"].transform("sum")
    return table


def assert_final_output_table_contract(dataset: OwnershipDataset) -> None:
    expected_columns = default_final_output_schema().columns
    actual_columns = tuple(dataset.table.columns)
    if actual_columns != expected_columns:
        raise ValueError(
            "Final output table columns do not match the expected contract: "
            f"expected={list(expected_columns)} actual={list(actual_columns)}"
        )
