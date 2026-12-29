from __future__ import annotations

import json
import re
import shutil
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio
from shapely.geometry import MultiPolygon, Polygon
from shared.src.helpers.logging import StructuredLogger

from .logging import (
    PACKAGE_NAME,
    HucFileExistsError,
    HucLogDefinitions,
    HucValueError,
    build_huc_logger,
    fail_stage,
    huc_stage,
    log_step_timing,
)

EXTRACT_STAGE_NAME = "huc_extract"
SOURCE_STATE_COL = "SOURCE_STATE"
PARCEL_ID_COL = "PRCLDMPID"
TARGET_CRS = "EPSG:4269"
TARGET_EPSG = 4269
POINT_CHUNK_SIZE = 500_000
PARCEL_SELECTION = "whole_parcels_intersecting_huc"
IN_HUC_AREA_COL = "PARCEL_AREA_IN_HUC"
PCT_IN_HUC_COL = "PCT_IN_HUC"
SQUARE_METERS_PER_ACRE = 4046.8564224
HUC8_PATTERN = re.compile(r"[0-9]{8}")


def validate_huc8(huc8: str, logger: StructuredLogger | None = None) -> None:
    """Raise HUC_INPUT_INVALID unless huc8 is exactly eight ASCII digits (it is used in a where clause and file names)."""
    if isinstance(huc8, str) and HUC8_PATTERN.fullmatch(huc8):
        return
    raise fail_stage(
        logger or build_huc_logger(None), EXTRACT_STAGE_NAME, HucLogDefinitions.HUC_INPUT_INVALID,
        HucValueError("huc8 must be exactly 8 digits."), {"reason": "huc8_not_8_digits"},
    )

def _layer_name(gdb_path: Path, canonical: str) -> str:
    matches = [str(layer[0]) for layer in pyogrio.list_layers(gdb_path) if str(layer[0]).lower() == canonical.lower()]
    if len(matches) != 1:
        raise ValueError(f"{gdb_path.name} must contain exactly one {canonical} layer.")
    return matches[0]


def read_huc_polygon(huc_json_path: Path, huc8: str, logger: StructuredLogger | None = None):
    validate_huc8(huc8, logger)
    hucs = pyogrio.read_dataframe(huc_json_path, where=f"huc8 = '{huc8}'")
    if len(hucs) != 1:
        raise ValueError(f"Expected exactly one HUC-8 {huc8} in {huc_json_path.name}, found {len(hucs)}.")
    return hucs.to_crs(TARGET_CRS).geometry.make_valid().iloc[0]


def select_state_parcels(state_gdb: Path, huc_polygon, logger: StructuredLogger | None = None) -> gpd.GeoDataFrame:
    """Whole parcels that intersect the HUC, one row per PRCLDMPID, with PARCEL_AREA_IN_HUC and PCT_IN_HUC.

    Geometry is not cut. Parcels whose overlap with the HUC has no polygon area (edge-touching only) are dropped.
    Counts are in `result.attrs` (parcels_intersecting, parcels_crossing, parcels_dropped_empty).
    """
    parcels = pyogrio.read_dataframe(state_gdb, layer=_layer_name(state_gdb, "parcels"), bbox=huc_polygon.bounds)
    if parcels.crs is None or parcels.crs.to_epsg() != TARGET_EPSG:
        raise fail_stage(
            logger or build_huc_logger(None), EXTRACT_STAGE_NAME, HucLogDefinitions.HUC_INPUT_INVALID,
            HucValueError(f"{state_gdb.name} parcels CRS must be {TARGET_CRS}."), {"reason": "parcels_crs_mismatch"},
        )
    parcels = parcels.loc[parcels.geometry.notna() & ~parcels.geometry.is_empty].copy()
    parcels.geometry = parcels.geometry.make_valid()
    parcels = parcels.loc[parcels.geometry.intersects(huc_polygon)].reset_index(drop=True)  # unique index for boolean-mask assignment
    intersecting = len(parcels)
    full_acres = _acres(parcels.geometry)
    crossing = ~parcels.geometry.within(huc_polygon)
    in_huc_geometry = gpd.GeoSeries(
        [_polygon_parts(geometry.intersection(huc_polygon)) if is_crossing else geometry
         for geometry, is_crossing in zip(parcels.geometry, crossing)],
        index=parcels.index, crs=parcels.crs,
    )
    empty = in_huc_geometry.is_empty  # parcels that only touch the HUC edge
    dropped_empty = int((crossing & empty).sum())
    keep = ~empty
    parcels = parcels.loc[keep].copy()  # whole parcels are kept; the clip is only used to measure the in-HUC part
    in_huc_geometry, crossing = in_huc_geometry.loc[keep], crossing.loc[keep]
    parcels["_full_acres"] = full_acres.loc[keep]
    parcels[IN_HUC_AREA_COL] = parcels["_full_acres"]
    parcels.loc[crossing, IN_HUC_AREA_COL] = _acres(in_huc_geometry[crossing])
    crossing_count = int(crossing.sum())
    if parcels[PARCEL_ID_COL].duplicated().any():  # multipart sources: one row per parcel ID
        sums = {"_full_acres": "sum", IN_HUC_AREA_COL: "sum"}
        aggregation = {column: sums.get(column, "first") for column in parcels.columns if column not in ("geometry", PARCEL_ID_COL)}
        parcels = parcels.dissolve(by=PARCEL_ID_COL, aggfunc=aggregation, sort=False, dropna=False, as_index=False)
    parcels[PCT_IN_HUC_COL] = (100 * parcels[IN_HUC_AREA_COL] / parcels["_full_acres"]).clip(0, 100).round(4)
    parcels = parcels.drop(columns="_full_acres")
    parcels.attrs.update(parcels_intersecting=intersecting, parcels_crossing=crossing_count, parcels_dropped_empty=dropped_empty)
    return parcels


def _acres(geometry: gpd.GeoSeries) -> pd.Series:
    """Area in acres in EPSG:5070 (same formula as parcel_spatial_table)."""
    return geometry.to_crs("EPSG:5070").area / SQUARE_METERS_PER_ACRE


def _polygon_list(geometry) -> list:
    if geometry.geom_type == "Polygon":
        return [] if geometry.is_empty else [geometry]
    if geometry.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [polygon for part in geometry.geoms for polygon in _polygon_list(part)]
    return []


def _polygon_parts(geometry):
    """Polygon/MultiPolygon pieces of a geometry; anything else (lines, points) becomes an empty polygon."""
    polygons = _polygon_list(geometry)
    if not polygons:
        return Polygon()
    return polygons[0] if len(polygons) == 1 else MultiPolygon(polygons)


def select_state_points(state_gdb: Path, parcel_ids: set[str]) -> gpd.GeoDataFrame:
    """Points for the selected parcels, preserving source order, duplicates, and attributes."""
    layer = _layer_name(state_gdb, "Propertypoints")
    total = int(pyogrio.read_info(state_gdb, layer=layer)["features"])
    kept = []
    for start in range(0, total, POINT_CHUNK_SIZE):
        chunk = pyogrio.read_dataframe(state_gdb, layer=layer, skip_features=start, max_features=POINT_CHUNK_SIZE)
        kept.append(chunk.loc[chunk[PARCEL_ID_COL].astype(str).isin(parcel_ids)])
    if not kept:  # zero points: read the empty layer so the schema (and PRCLDMPID) is preserved
        return pyogrio.read_dataframe(state_gdb, layer=layer)
    return pd.concat(kept, ignore_index=True)


def build_huc_gdb(
    huc8: str,
    huc_polygon,
    state_gdbs: dict[str, Path],
    output_dir: Path,
    logger: StructuredLogger | None = None,
) -> dict:
    """Build `<output_dir>/<huc8>.gdb` via a staging GDB; returns count metrics (no owner text)."""
    logger = logger or build_huc_logger(None)
    details = {"huc8": huc8}
    with huc_stage(logger, EXTRACT_STAGE_NAME, details=details):
        validate_huc8(huc8, logger)
        started = time.monotonic()
        final_path = output_dir / f"{huc8}.gdb"
        staged = output_dir / f"{huc8}.staging.gdb"
        if final_path.exists():
            raise fail_stage(
                logger, EXTRACT_STAGE_NAME, HucLogDefinitions.HUC_OUTPUT_EXISTS,
                HucFileExistsError(f"HUC GDB already exists; remove it or choose another output directory: {final_path.name}"),
                details,
            )
        output_dir.mkdir(parents=True, exist_ok=True)
        if staged.exists():
            raise fail_stage(
                logger, EXTRACT_STAGE_NAME, HucLogDefinitions.HUC_OUTPUT_EXISTS,
                HucFileExistsError(f"Leftover staging GDB must be removed first: {staged.name}"),
                details,
            )

        try:
            seen_ids: set[str] = set()
            sources = []
            written = False
            for state, gdb in sorted(state_gdbs.items()):
                state_started = time.monotonic()
                parcels = select_state_parcels(gdb, huc_polygon, logger)
                if parcels.empty:
                    continue
                ids = set(parcels[PARCEL_ID_COL].dropna().astype(str))
                duplicated = seen_ids & ids
                if duplicated:
                    raise fail_stage(
                        logger, EXTRACT_STAGE_NAME, HucLogDefinitions.HUC_PARCEL_IDS_REPEAT_ACROSS_STATES,
                        HucValueError(
                            f"{len(duplicated)} parcel IDs repeat across states in HUC {huc8}, e.g. {sorted(duplicated)[:3]}"
                        ),
                        {**details, "state": state, "repeated_parcel_id_count": len(duplicated)},
                    )
                seen_ids |= ids
                points = select_state_points(gdb, ids)
                parcels[SOURCE_STATE_COL] = state
                points[SOURCE_STATE_COL] = state
                pyogrio.write_dataframe(
                    parcels, staged, layer="parcels", driver="OpenFileGDB", append=written,
                    promote_to_multi=True, geometry_type="MultiPolygon",
                )
                pyogrio.write_dataframe(
                    points, staged, layer="Propertypoints", driver="OpenFileGDB", append=written,
                    geometry_type="Point",
                )
                written = True
                source = {
                    "state": state,
                    "parcel_count": len(parcels),
                    "point_count": len(points),
                    "parcels_without_points": len(ids - set(points[PARCEL_ID_COL].astype(str))),
                    **parcels.attrs,
                }
                state_elapsed = time.monotonic() - state_started
                sources.append({**source, "elapsed_seconds": round(state_elapsed, 2)})
                for name, value in source.items():
                    if name != "state":
                        logger.metric(
                            EXTRACT_STAGE_NAME, name, value, unit="rows",
                            source_package=PACKAGE_NAME, details={**details, "state": state},
                        )
                log_step_timing(
                    logger, stage_name=EXTRACT_STAGE_NAME, step_name="select_state",
                    elapsed_seconds=state_elapsed, row_count=len(parcels), details={**details, "state": state},
                )
                logger.emit(
                    HucLogDefinitions.HUC_STATE_COMPLETED, stage_name=EXTRACT_STAGE_NAME,
                    source_package=PACKAGE_NAME, details={**details, **source},
                )
            if not written:
                raise fail_stage(
                    logger, EXTRACT_STAGE_NAME, HucLogDefinitions.HUC_NO_PARCELS,
                    HucValueError(f"No parcels intersect HUC {huc8}."), details,
                )
            staged.rename(final_path)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)  # only the staging path created by this call
            raise
        metrics = {
            "huc8": huc8,
            "crs": TARGET_CRS,
            "parcel_selection": PARCEL_SELECTION,
            "sources": sources,
            "parcel_count": sum(item["parcel_count"] for item in sources),
            "point_count": sum(item["point_count"] for item in sources),
            **{key: sum(item[key] for item in sources) for key in ("parcels_intersecting", "parcels_crossing", "parcels_dropped_empty")},
            "elapsed_seconds": round(time.monotonic() - started, 2),
        }
        logger.metric(EXTRACT_STAGE_NAME, "parcel_count", metrics["parcel_count"], unit="rows", source_package=PACKAGE_NAME, details=details)
        logger.metric(EXTRACT_STAGE_NAME, "point_count", metrics["point_count"], unit="rows", source_package=PACKAGE_NAME, details=details)
    return metrics


def extract_huc_gdb(
    huc8: str,
    huc_json_path: Path,
    state_gdbs: dict[str, Path],
    output_dir: Path,
    logger: StructuredLogger | None = None,
) -> dict:
    """Read the HUC polygon, build its GDB, and write `<huc8>_extract_manifest.json` from the same metrics."""
    logger = logger or build_huc_logger(None)
    metrics = build_huc_gdb(huc8, read_huc_polygon(huc_json_path, huc8, logger), state_gdbs, output_dir, logger)
    (output_dir / f"{huc8}_extract_manifest.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


__all__ = [
    "build_huc_gdb",
    "extract_huc_gdb",
    "read_huc_polygon",
    "select_state_parcels",
    "select_state_points",
    "validate_huc8",
]
