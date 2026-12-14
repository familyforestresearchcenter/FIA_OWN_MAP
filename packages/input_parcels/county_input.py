from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from .errors import StateInputError
from .geometry_repair import repair_missing_parcel_geometry
from .helpers.geometry import TARGET_CRS
from .log_events import LogDefinitions, PACKAGE_NAME, StructuredLogger
from .points import DEFAULT_POINT_COLUMNS


def _read_county_table(path: Path, layer: str, info: dict) -> gpd.GeoDataFrame:
    required = {"FIPS", "PARCELAPN"}
    if layer == "Propertypoints":
        required.update(column for column in DEFAULT_POINT_COLUMNS if column != "MCAREOFNAM")
    missing = required - set(info["fields"])
    if missing:
        raise StateInputError("missing_required_columns", f"{path.name} is missing required columns: {sorted(missing)}")
    columns = ["FIPS", "PARCELAPN"]
    if "PRCLDMPID" in info["fields"]:
        columns.append("PRCLDMPID")
    if layer == "Propertypoints":
        columns.extend(column for column in DEFAULT_POINT_COLUMNS if column in info["fields"])
    table = gpd.read_file(path, engine="pyogrio", columns=columns)
    if len(table) != int(info["features"]):
        raise StateInputError("source_count_mismatch", f"Read feature count differs for {path.name}: expected={info['features']} actual={len(table)}")
    if table.crs is None:
        raise StateInputError("missing_crs", f"{path.name} must declare a CRS.")
    return table


def _check_geometry(table: gpd.GeoDataFrame, path: Path, layer: str) -> tuple[pd.Series, pd.Series]:
    allowed = ["Polygon", "MultiPolygon"] if layer == "parcels" else ["Point", "MultiPoint"]
    missing_geometry = table.geometry.isna()
    empty_geometry = table.geometry.is_empty
    unavailable_geometry = missing_geometry | empty_geometry
    incompatible_geometry = ~unavailable_geometry & ~table.geom_type.isin(allowed)
    if incompatible_geometry.any() or (layer == "parcels" and unavailable_geometry.any()):
        raise StateInputError(
            "incompatible_geometry",
            f"{path.name} contains missing, empty, or incompatible geometry: "
            f"missing={int(missing_geometry.sum())}, empty={int(empty_geometry.sum())}, "
            f"incompatible={int(incompatible_geometry.sum())}.",
            affected_row_count=int(incompatible_geometry.sum()) + (int(unavailable_geometry.sum()) if layer == "parcels" else 0),
            missing_geometry_count=int(missing_geometry.sum()),
            empty_geometry_count=int(empty_geometry.sum()),
            incompatible_geometry_count=int(incompatible_geometry.sum()),
            incompatible_geometry_type_counts={
                geometry_type: int(count)
                for geometry_type, count in table.loc[incompatible_geometry].geom_type.value_counts().sort_index().items()
            },
        )
    return missing_geometry, empty_geometry


def _normalize_county_keys(table: gpd.GeoDataFrame, path: Path, fips: str) -> pd.Series:
    """Strip FIPS and APN in place, check the FIPS, and return the blank-APN mask."""
    table["FIPS"] = table["FIPS"].astype("string").str.strip()
    table["PARCELAPN"] = table["PARCELAPN"].astype("string").str.strip()
    missing_fips = int(table["FIPS"].isna().sum())
    different_fips = int((table["FIPS"].notna() & table["FIPS"].ne(fips)).sum())
    blank_apn = table["PARCELAPN"].isna() | table["PARCELAPN"].eq("")
    if missing_fips or different_fips:
        raise StateInputError(
            "invalid_county_fips",
            f"{path.name} contains missing parcel identifiers or FIPS inconsistent with its filename: "
            f"missing_fips={missing_fips}, different_fips={different_fips}, missing_apn={int(blank_apn.sum())}.",
            affected_row_count=missing_fips + different_fips,
        )
    return blank_apn


def _build_parcel_ids(
    table: gpd.GeoDataFrame, blank_apn: pd.Series, path: Path, layer: str, fips: str, logger: StructuredLogger,
) -> pd.Series:
    """Fill PRCLDMPID from FIPS:APN where absent and return the mask of rows that lacked an ID."""
    existing_ids = (
        table["PRCLDMPID"].astype("string")
        if "PRCLDMPID" in table else pd.Series(pd.NA, index=table.index, dtype="string")
    )
    missing_id = existing_ids.isna() | existing_ids.str.strip().eq("")
    placeholder_apn = table["PARCELAPN"].str.upper().isin(("UNK", "WATER", "ROW"))
    normal_ids = (table["FIPS"] + ":" + table["PARCELAPN"]).mask(blank_apn | placeholder_apn)
    table["PRCLDMPID"] = existing_ids.mask(missing_id, normal_ids)
    unidentified_placeholders = table.loc[missing_id & placeholder_apn, "PARCELAPN"]
    if not unidentified_placeholders.empty:
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                "reason": "placeholder_apn", "source_name": path.name, "layer_name": layer,
                "county_fips": fips, "affected_row_count": len(unidentified_placeholders),
                "placeholder_apn_counts": {
                    marker: int(count)
                    for marker, count in unidentified_placeholders.str.upper().value_counts().sort_index().items()
                },
            },
        )
        logger.flush()
    return missing_id


def _clean_point_rows(
    table: gpd.GeoDataFrame, path: Path, fips: str, source_row_count: int,
    missing_geometry: pd.Series, empty_geometry: pd.Series, logger: StructuredLogger,
) -> gpd.GeoDataFrame:
    layer = "Propertypoints"
    unavailable_geometry = missing_geometry | empty_geometry
    unidentified = table["PRCLDMPID"].isna()
    if unidentified.any():
        table = table.loc[~unidentified].copy()
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                "reason": "missing_point_apn", "source_name": path.name, "layer_name": layer,
                "county_fips": fips, "source_row_count": source_row_count,
                "excluded_row_count": int(unidentified.sum()), "retained_row_count": len(table),
            },
        )
        logger.flush()
    if unavailable_geometry.any():
        retained_unavailable = int(unavailable_geometry.loc[table.index].sum())
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                "reason": "unavailable_point_geometry", "source_name": path.name,
                "layer_name": layer, "county_fips": fips, "source_row_count": source_row_count,
                "affected_row_count": int(unavailable_geometry.sum()),
                "missing_geometry_count": int(missing_geometry.sum()),
                "empty_geometry_count": int(empty_geometry.sum()), "incompatible_geometry_count": 0,
                "retained_unavailable_geometry_count": retained_unavailable,
                "excluded_unavailable_geometry_count": int(unavailable_geometry.sum()) - retained_unavailable,
                "ownership_policy": "attribute_join_by_parcel_id",
            },
        )
        logger.flush()
    if "MCAREOFNAM" not in table.columns:
        table["MCAREOFNAM"] = ""
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={"reason": "unavailable_source_field", "source_name": path.name, "field": "MCAREOFNAM"},
        )
    for column in DEFAULT_POINT_COLUMNS:
        table[column] = table[column].astype("string").fillna("")
    return table


def _resolve_conflicting_keys(
    table: gpd.GeoDataFrame, path: Path, layer: str, fips: str, missing_id: pd.Series, logger: StructuredLogger,
) -> gpd.GeoDataFrame:
    if layer == "Propertypoints":
        comparison = table[["PRCLDMPID", *DEFAULT_POINT_COLUMNS]]
    else:
        comparison = table[["PRCLDMPID"]].assign(geometry_wkb=table.geometry.to_wkb())
    comparison = comparison.drop_duplicates()
    conflicting = comparison.duplicated(subset="PRCLDMPID", keep=False)
    if not conflicting.any():
        return table
    conflicting_keys = comparison.loc[conflicting, "PRCLDMPID"].drop_duplicates()
    affected = table["PRCLDMPID"].isin(conflicting_keys)
    if layer == "parcels":
        if not missing_id.loc[table.index[affected]].all():
            raise StateInputError(
                "conflicting_parcel_ids",
                f"{path.name} contains {int(conflicting.sum())} conflicting {layer} rows sharing parcel identifiers.",
                affected_row_count=int(conflicting.sum()),
            )
        _assign_synthetic_parcel_ids(table, fips, table.index[affected])
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                "reason": "non_unique_parcel_apn", "source_name": path.name,
                "layer_name": layer, "county_fips": fips,
                "conflicting_key_count": len(conflicting_keys), "affected_row_count": int(affected.sum()),
                "synthetic_parcel_count": int(affected.sum()), "retained_row_count": len(table),
                "ownership_policy": "unknown_without_point_attributes",
            },
        )
    else:
        logger.emit(
            LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
            details={
                "reason": "conflicting_point_attributes", "source_name": path.name,
                "layer_name": layer, "county_fips": fips,
                "conflicting_key_count": len(conflicting_keys),
                "conflicting_row_count": int(affected.sum()),
                "retained_row_count": len(table), "selection_policy": "first_point_per_parcel_key",
            },
        )
    logger.flush()
    return table


def read_county_input(path: Path, layer: str, fips: str, logger: StructuredLogger) -> gpd.GeoDataFrame:
    info = pyogrio.read_info(path)
    table = _read_county_table(path, layer, info)
    missing_geometry, empty_geometry = _check_geometry(table, path, layer)
    blank_apn = _normalize_county_keys(table, path, fips)
    missing_id = _build_parcel_ids(table, blank_apn, path, layer, fips, logger)
    if layer == "parcels" and table["PRCLDMPID"].isna().any():
        table = _assign_missing_parcel_ids(table, fips, logger, source_name=path.name)
    if layer == "Propertypoints":
        table = _clean_point_rows(
            table, path, fips, int(info["features"]), missing_geometry, empty_geometry, logger,
        )
    table = _resolve_conflicting_keys(table, path, layer, fips, missing_id, logger)
    columns = ["PRCLDMPID", "FIPS", "PARCELAPN"]
    if layer == "Propertypoints":
        columns.extend(DEFAULT_POINT_COLUMNS)
    return table[columns + ["geometry"]].to_crs(TARGET_CRS)


def _assign_synthetic_parcel_ids(
    parcels: gpd.GeoDataFrame, fips: str, indices: pd.Index | list[int],
) -> None:
    synthetic_ids = pd.Series(
        [f"SYNTHETIC:{fips}:{index + 1}" for index in indices], index=indices, dtype="string",
    )
    if parcels["PRCLDMPID"].isin(synthetic_ids).any():
        raise StateInputError("synthetic_id_collision", f"County {fips} has existing IDs colliding with generated synthetic parcel IDs.")
    parcels.loc[indices, "PRCLDMPID"] = synthetic_ids
    parcels.attrs["synthetic_parcel_ids"] = [
        *parcels.attrs.get("synthetic_parcel_ids", []), *synthetic_ids.tolist(),
    ]


def _assign_missing_parcel_ids(
    parcels: gpd.GeoDataFrame, fips: str, logger: StructuredLogger, *, source_name: str,
) -> gpd.GeoDataFrame:
    parcels = repair_missing_parcel_geometry(parcels, fips, logger, source_name=source_name)
    missing = parcels.loc[parcels["PRCLDMPID"].isna()]
    retained = []
    for position, geometry in enumerate(missing.geometry):
        candidates = missing.sindex.query(geometry, predicate="intersects")
        if not any(
            other < position and geometry.equals(missing.geometry.iloc[other])
            for other in candidates
        ):
            retained.append(missing.index[position])
    parcels = parcels.loc[parcels["PRCLDMPID"].notna() | parcels.index.isin(retained)].copy()
    _assign_synthetic_parcel_ids(parcels, fips, retained)
    logger.emit(
        LogDefinitions.STATE_INPUT_WARNING, stage_name="state_input", source_package=PACKAGE_NAME,
        details={
            "reason": "missing_parcel_id", "county_fips": fips,
            "missing_parcel_id_count": len(missing), "collapsed_row_count": len(missing) - len(retained),
            "synthetic_parcel_count": len(retained), "ownership_policy": "unknown_without_point_attributes",
        },
    )
    logger.flush()
    return parcels
