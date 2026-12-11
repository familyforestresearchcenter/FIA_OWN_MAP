from pathlib import Path

import geopandas as gpd

from ..logging import LogDefinitions, MetricNames, PACKAGE_NAME, StructuredLogger
from ownership_shared.schemas.parcel_columns import GEOMETRY_COL, PARCEL_ID_COL
from ..helpers.geometry import TARGET_CRS, ensure_crs

PAD_CLASS_TO_FLAG = {25: 2, 31: 3, 32: 4}


def read_pad_footprint(
    path: str | Path,
    *,
    rows: slice | int | None = None,
) -> gpd.GeoDataFrame:
    table = gpd.read_file(
        str(path),
        engine="pyogrio",
        columns=["INC_Field", GEOMETRY_COL],
        rows=rows,
    )
    table = ensure_crs(table)
    table = gpd.GeoDataFrame(
        table.loc[table["INC_Field"].isin(PAD_CLASS_TO_FLAG)].copy(),
        geometry=GEOMETRY_COL,
        crs=TARGET_CRS,
    )
    table["GOV_Flag"] = table["INC_Field"].map(PAD_CLASS_TO_FLAG).astype("int8")
    return table[["GOV_Flag", GEOMETRY_COL]].copy()


def apply_pad_to_parcels(
    parcel_table: gpd.GeoDataFrame,
    pad_table: gpd.GeoDataFrame,
    *,
    parcel_id_col: str = PARCEL_ID_COL,
    geometry_col: str = GEOMETRY_COL,
    gov_flag_col: str = "GOV_Flag",
    override_col: str = "OWNERSHIP_OVERRIDE_FLAG",
    tribal_flag_col: str = "IL_Flag",
    logger: StructuredLogger | None = None,
) -> gpd.GeoDataFrame:
    target = ensure_crs(parcel_table)
    joined = gpd.sjoin(
        target.drop(columns=["index_right"], errors="ignore"),
        pad_table[[gov_flag_col, geometry_col]],
        how="left",
        predicate="within",
    ).drop(columns=["index_right"], errors="ignore")
    overlap_mask = joined.duplicated(subset=[parcel_id_col], keep=False)
    overlap_row_count = int(overlap_mask.sum())
    overlap_ids = joined.loc[overlap_mask, parcel_id_col].dropna().astype(str).drop_duplicates().head(25).tolist()
    rank_map = {2: 0, 3: 1, 4: 2}
    joined["_rank"] = joined[gov_flag_col].map(rank_map).fillna(3).astype("int8")
    reduced = joined.sort_values([parcel_id_col, "_rank"]).drop_duplicates(subset=[parcel_id_col], keep="first").drop(columns=["_rank"])
    tribal_flags = reduced[tribal_flag_col] if tribal_flag_col in reduced.columns else 0
    reduced[override_col] = reduced[gov_flag_col]
    reduced.loc[tribal_flags == 1, override_col] = 1
    if logger is not None:
        logger.metric(
            "preprocessing",
            MetricNames.OVERLAY_FEATURE_COUNT,
            len(pad_table),
            source_package=PACKAGE_NAME,
            details={"dataset": "pad"},
        )
        logger.metric(
            "preprocessing",
            MetricNames.OVERLAP_ROW_COUNT,
            overlap_row_count,
            source_package=PACKAGE_NAME,
            details={"dataset": "pad"},
        )
        logger.metric(
            "preprocessing",
            MetricNames.FLAGGED_ROW_COUNT,
            int(reduced[override_col].notna().sum()),
            source_package=PACKAGE_NAME,
            details={"dataset": "pad", "flag_col": override_col},
        )
        if overlap_row_count > 0:
            logger.emit(
                LogDefinitions.PAD_OVERLAP_REDUCED,
                stage_name="preprocessing",
                source_package=PACKAGE_NAME,
                details={
                    "overlap_row_count": overlap_row_count,
                    "sample_prcldmpids": overlap_ids,
                },
            )
    result = gpd.GeoDataFrame(reduced, geometry=geometry_col, crs="EPSG:4269")
    result.attrs = dict(parcel_table.attrs)
    return result
