from pathlib import Path

import geopandas as gpd

from .log_events import MetricNames, PACKAGE_NAME, StructuredLogger
from ownership_shared.schemas.parcel_columns import CENTROID_COL, GEOMETRY_COL, PARCEL_ID_COL
from .helpers.geometry import TARGET_CRS, ensure_crs


def read_tribal_footprint(
    path: str | Path,
    *,
    rows: slice | int | None = None,
) -> gpd.GeoDataFrame:
    table = gpd.read_file(str(path), engine="pyogrio", rows=rows)
    name_col = next((column for column in ("Name", "NAME", "LARNAME") if column in table.columns), None)
    if name_col is None:
        raise ValueError(f"Could not find a tribal name column in {path}.")
    table = table[[name_col, GEOMETRY_COL]].rename(columns={name_col: "Name"})
    table = ensure_crs(table)
    table["IL_Flag"] = 1
    return table


def apply_tribal_to_parcels(
    parcel_table: gpd.GeoDataFrame,
    tribal_table: gpd.GeoDataFrame,
    *,
    parcel_id_col: str = PARCEL_ID_COL,
    centroid_col: str = CENTROID_COL,
    flag_col: str = "IL_Flag",
    logger: StructuredLogger | None = None,
) -> gpd.GeoDataFrame:
    target = ensure_crs(parcel_table)
    target = target.copy()
    parcel_points = gpd.GeoDataFrame(
        target[[parcel_id_col, centroid_col]].copy(),
        geometry=centroid_col,
        crs=TARGET_CRS,
    )
    joined = gpd.sjoin(
        parcel_points,
        tribal_table[["Name", "IL_Flag", GEOMETRY_COL]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")
    joined = joined.loc[~joined.index.duplicated(keep="first")]
    target[flag_col] = joined["IL_Flag"].fillna(0).astype("int8")
    if logger is not None:
        logger.metric(
            "preprocessing",
            MetricNames.FLAGGED_ROW_COUNT,
            int((target[flag_col] == 1).sum()),
            source_package=PACKAGE_NAME,
            details={"dataset": "tribal", "flag_col": flag_col},
        )
    target.attrs = dict(parcel_table.attrs)
    return gpd.GeoDataFrame(target, geometry=GEOMETRY_COL, crs=TARGET_CRS)
