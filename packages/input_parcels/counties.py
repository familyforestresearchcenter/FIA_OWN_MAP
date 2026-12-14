from pathlib import Path

import geopandas as gpd

from .log_events import LogDefinitions, MetricNames, PACKAGE_NAME, StructuredLogger
from ownership_shared.schemas.parcel_columns import CENTROID_COL, GEOMETRY_COL, PARCEL_ID_COL
from .helpers.geometry import TARGET_CRS, ensure_crs, unique_columns


def read_state_boundaries(
    county_path: str | Path,
    state_reference_path: str | Path,
    *,
    state_code: str | None = None,
) -> gpd.GeoDataFrame:
    counties = gpd.read_file(county_path, engine="pyogrio", columns=["STATEFP", "geometry"])
    states = gpd.read_file(state_reference_path, engine="pyogrio", columns=["STATEFP", "STUSPS"])
    for table, columns in ((counties, {"STATEFP"}), (states, {"STATEFP", "STUSPS"})):
        missing = columns - set(table.columns)
        if missing:
            raise ValueError(f"Boundary reference is missing required columns: {sorted(missing)}")
    boundaries = counties.merge(states[["STATEFP", "STUSPS"]], on="STATEFP", how="left", validate="many_to_one")
    if boundaries["STUSPS"].isna().any():
        raise ValueError("County boundaries include STATEFP identifiers absent from the state reference.")
    if state_code is not None:
        boundaries = boundaries.loc[boundaries["STUSPS"] == state_code.upper()].copy()
        if boundaries.empty:
            raise ValueError(f"No county boundaries found for state: {state_code}")
    return boundaries


def read_counties(
    path: str | Path,
    *,
    keep_columns: tuple[str, ...] | list[str] | None = None,
    rows: slice | int | None = None,
) -> gpd.GeoDataFrame:
    resolved_columns = unique_columns(keep_columns, "COUNTYFP", "NAME")
    table = gpd.read_file(
        str(path),
        engine="pyogrio",
        columns=resolved_columns,
        rows=rows,
    )
    table.attrs["metadata"] = {"path": str(path)}
    return table


def apply_counties_to_parcels(
    parcel_table: gpd.GeoDataFrame,
    county_table: gpd.GeoDataFrame,
    *,
    parcel_id_col: str = PARCEL_ID_COL,
    centroid_col: str = CENTROID_COL,
    geometry_col: str = GEOMETRY_COL,
    logger: StructuredLogger | None = None,
) -> gpd.GeoDataFrame:
    counties = ensure_crs(county_table).loc[:, ["COUNTYFP", "NAME", geometry_col]].copy()
    target = ensure_crs(parcel_table).copy()
    target["COUNTY_NAME"] = None
    target["COUNTY_FIPS"] = None

    parcel_points = gpd.GeoDataFrame(
        target[[parcel_id_col, centroid_col]].copy(),
        geometry=centroid_col,
        crs=TARGET_CRS,
    )
    centroid_join = gpd.sjoin(parcel_points, counties, how="left", predicate="within").drop(columns=["index_right"], errors="ignore")
    target.loc[centroid_join.index, "COUNTY_NAME"] = centroid_join["NAME"].values
    target.loc[centroid_join.index, "COUNTY_FIPS"] = centroid_join["COUNTYFP"].values

    missing_mask = target["COUNTY_NAME"].isna()
    fallback_row_count = int(missing_mask.sum())
    fallback_ids = target.loc[missing_mask, parcel_id_col].dropna().astype(str).head(25).tolist()
    if missing_mask.any():
        missing_parcels = gpd.GeoDataFrame(
            target.loc[missing_mask, [parcel_id_col, geometry_col]].copy(),
            geometry=geometry_col,
            crs=TARGET_CRS,
        )
        fallback_join = gpd.sjoin(missing_parcels, counties, how="left", predicate="intersects").drop(columns=["index_right"], errors="ignore")
        fallback_join = fallback_join.loc[~fallback_join.index.duplicated(keep="first")]
        target.loc[fallback_join.index, "COUNTY_NAME"] = fallback_join["NAME"].values
        target.loc[fallback_join.index, "COUNTY_FIPS"] = fallback_join["COUNTYFP"].values
    unresolved_row_count = int(target["COUNTY_NAME"].isna().sum())
    unresolved_ids = (
        target.loc[target["COUNTY_NAME"].isna(), parcel_id_col]
        .dropna()
        .astype(str)
        .head(25)
        .tolist()
    )

    if logger is not None:
        logger.metric(
            "preprocessing",
            MetricNames.FALLBACK_ROW_COUNT,
            fallback_row_count,
            source_package=PACKAGE_NAME,
            details={"dataset": "counties"},
        )
        logger.metric(
            "preprocessing",
            MetricNames.UNRESOLVED_ROW_COUNT,
            unresolved_row_count,
            source_package=PACKAGE_NAME,
            details={"dataset": "counties"},
        )
        if fallback_row_count > 0:
            logger.emit(
                LogDefinitions.COUNTY_FALLBACK_APPLIED,
                stage_name="preprocessing",
                source_package=PACKAGE_NAME,
                details={
                    "fallback_row_count": fallback_row_count,
                    "sample_prcldmpids": fallback_ids,
                },
            )
        if unresolved_row_count > 0:
            logger.emit(
                LogDefinitions.COUNTY_UNRESOLVED_ROWS,
                stage_name="preprocessing",
                source_package=PACKAGE_NAME,
                details={
                    "unresolved_row_count": unresolved_row_count,
                    "sample_prcldmpids": unresolved_ids,
                },
            )

    target.attrs = dict(parcel_table.attrs)
    return gpd.GeoDataFrame(target, geometry=geometry_col, crs=TARGET_CRS)
