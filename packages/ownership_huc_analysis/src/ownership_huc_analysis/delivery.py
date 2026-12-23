from __future__ import annotations

import shutil
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
import pyogrio

from ownership_shared.encodings import landcover_classes, ownership_classes
from ownership_shared.schemas.final_output import default_final_output_schema
from ownership_shared.logging import StructuredLogger

from .extract import PARCEL_ID_COL, TARGET_CRS, TARGET_EPSG, _layer_name, validate_huc8
from .logging import PACKAGE_NAME, HucFileExistsError, HucLogDefinitions, HucValueError, build_huc_logger, fail_stage, huc_stage

DELIVERY_STAGE_NAME = "huc_delivery"
DELIVERY_HUCS = {
    "04300108": "Lake_Champlain",
    "06010105": "Upper_French_Broad",
    "07070002": "Lake_Dubay",
}
PARCEL_LAYER = "parcels"
GPKG_ID_COLUMNS = (PARCEL_ID_COL, "FIPS", "PARCELAPN")
CSV_JOIN_COLUMNS = (PARCEL_ID_COL, "PARCEL_AREA", "STATE", "OWNCD")
FAMILY_OWNCD = 45
DATA_YEAR_NOTE = "2026 data year, built from 2025 reference inputs."

COLUMN_DOCS = {
    "Identity": {
        "PRCLDMPID": "Parcel ID; the key that links this table to the parcel layer. Keep as text.",
        "FIPS": "County FIPS from the parcel source (text; leading zeros matter).",
        "PARCELAPN": "County assessor parcel number as supplied by the source (text).",
        "JOIN_INDEX": "Internal pipeline row index used to join rasters; not meaningful for analysis.",
    },
    "State and county": {
        "STATE_FIPS": "2-digit state FIPS taken from the first two digits of FIPS (text).",
        "STATE": "USPS state code derived from STATE_FIPS.",
        "COUNTY_FIPS": "3-digit county FIPS (text).",
        "COUNTY_NAME": "County name.",
    },
    "Centroid and area": {
        "CENTROID_LONG_EPSG4269": "Parcel centroid longitude (EPSG:4269).",
        "CENTROID_LAT_EPSG4269": "Parcel centroid latitude (EPSG:4269).",
        "PARCEL_AREA": "Area in acres of the whole parcel, including any part outside the HUC.",
    },
    "Flags": {
        "IL_Flag": "1 when the parcel overlaps Indigenous lands, else 0.",
        "GOV_Flag": "Government-land flag from the protected-areas overlay (PAD-US); 0 when no overlap.",
    },
    "Owner name": {
        "OWN1": "Primary owner name as supplied by the source.",
        "OWN2": "Secondary owner name as supplied by the source.",
    },
    "Mailing address": {
        "MCAREOFNAM": "Mailing care-of name.",
        "MHSNUMB": "Mailing house number.",
        "MPREDIR": "Mailing street pre-direction.",
        "MSTNAME": "Mailing street name.",
        "MMODE": "Mailing street suffix or mode.",
        "MUNITPRFX": "Mailing unit prefix.",
        "MUNITNUM": "Mailing unit number.",
        "MCITY": "Mailing city.",
        "MSTATE": "Mailing state.",
        "MZIP": "Mailing ZIP code (text).",
        "MZIP4": "Mailing ZIP+4 extension (text).",
    },
    "Ownership": {
        "OWNERSHIP_ID": "Name-matched owner grouping. Parcels that share an OWNERSHIP_ID belong to the same owner.",
        "OWNCD": "Ownership class code; see the OWNCD table below.",
        "household_id": (
            "Groups family-owner records that the deduplication and grouping placed in one household "
            "(HOUSE-nnnnnnn, blank when none). IDs are numbered per pipeline run and are not comparable between HUC folders."
        ),
        "is_junior": "True when the owner name contains a junior (Jr) marker.",
        "classification_source": "Which classification step produced OWNCD.",
        "classification_reason": "Short reason recorded by that step.",
        "Total_Parcels_Owned": "Number of parcels in this file with the same OWNERSHIP_ID.",
    },
    "Forest metrics": {
        "Forest_Total": "Sum of the LC_*_PROP proportions of all forested land-cover classes (marked below).",
        "Forest_Area": "Forest_Total * PARCEL_AREA, in acres.",
        "Forest_Parcel": "1 when Forest_Area is above 0.5 acres, else 0.",
        "Total_Forest_Acres_Owned": "Sum of Forest_Area over parcels in this file with the same OWNERSHIP_ID.",
        "Total_Forest_Parcels_Owned": "Sum of Forest_Parcel over parcels in this file with the same OWNERSHIP_ID.",
    },
}
EXTRA_COLUMN_DOCS = {
    "PARCEL_AREA_IN_HUC": "Area in acres of the part of the parcel that lies inside the HUC boundary; equals PARCEL_AREA for parcels entirely inside.",
    "PCT_IN_HUC": "Percent (0-100) of the whole parcel that lies inside the HUC; 100 for parcels entirely inside.",
}
EXTRA_COLUMNS = tuple(EXTRA_COLUMN_DOCS)


def _fail(logger: StructuredLogger, definition, message: str, details: dict) -> Exception:
    return fail_stage(logger, DELIVERY_STAGE_NAME, definition, HucValueError(message), details)


def read_csv_join_table(csv_path: Path, logger: StructuredLogger, details: dict) -> pd.DataFrame:
    """Read only the columns needed for the join and README; IDs stay text."""
    header = set(pd.read_csv(csv_path, nrows=0).columns)
    expected = set(default_final_output_schema().columns)
    if header != expected:
        raise _fail(
            logger, HucLogDefinitions.HUC_INPUT_INVALID, "CSV columns do not match the final output schema.",
            {**details, "reason": "csv_columns_mismatch", "missing": sorted(expected - header)[:10], "extra": sorted(header - expected)[:10]},
        )
    table = pd.read_csv(csv_path, usecols=list(CSV_JOIN_COLUMNS), dtype=str, keep_default_na=False)
    table["PARCEL_AREA"] = pd.to_numeric(table["PARCEL_AREA"], errors="raise")
    return table


def build_parcel_layer(gdb_path: Path, table: pd.DataFrame, logger: StructuredLogger, details: dict) -> gpd.GeoDataFrame:
    """Parcel polygons with approved non-owner fields; requires a 1:1 PRCLDMPID match with the CSV table."""
    parcels = pyogrio.read_dataframe(gdb_path, layer=_layer_name(gdb_path, PARCEL_LAYER), columns=[*GPKG_ID_COLUMNS, *EXTRA_COLUMNS])
    if parcels.crs is None or parcels.crs.to_epsg() != TARGET_EPSG:
        raise _fail(logger, HucLogDefinitions.HUC_INPUT_INVALID, f"Parcel CRS must be {TARGET_CRS}.", {**details, "reason": "parcels_crs_mismatch"})
    parcel_ids = parcels[PARCEL_ID_COL].astype(str)
    csv_ids = table[PARCEL_ID_COL]
    only_gdb, only_csv = set(parcel_ids) - set(csv_ids), set(csv_ids) - set(parcel_ids)
    if parcel_ids.duplicated().any() or csv_ids.duplicated().any() or only_gdb or only_csv:
        raise _fail(
            logger, HucLogDefinitions.HUC_INPUT_INVALID, "Parcel layer and CSV do not match 1:1 on PRCLDMPID.",
            {
                **details, "reason": "parcel_csv_not_one_to_one", "parcel_rows": len(parcels), "csv_rows": len(table),
                "duplicate_parcel_ids": int(parcel_ids.duplicated().sum()), "duplicate_csv_ids": int(csv_ids.duplicated().sum()),
                "only_in_parcels": len(only_gdb), "only_in_csv": len(only_csv),
            },
        )
    missing_values = int(parcels[list(EXTRA_COLUMNS)].isna().any(axis=1).sum())
    if missing_values:
        raise _fail(
            logger, HucLogDefinitions.HUC_INPUT_INVALID, f"Parcel layer has missing {', '.join(EXTRA_COLUMNS)} values.",
            {**details, "reason": "huc_clip_values_missing", "parcels_missing_values": missing_values},
        )
    by_id = table.set_index(PARCEL_ID_COL)
    parcels[PARCEL_ID_COL] = parcel_ids
    parcels["PARCEL_AREA"] = parcel_ids.map(by_id["PARCEL_AREA"]).to_numpy()
    parcels["STATE"] = parcel_ids.map(by_id["STATE"]).to_numpy()
    return parcels[[PARCEL_ID_COL, "FIPS", "PARCELAPN", "PARCEL_AREA", "STATE", *EXTRA_COLUMNS, "geometry"]]


def write_delivery_csv(csv_path: Path, target: Path, parcels: gpd.GeoDataFrame) -> None:
    """Copy the run CSV with PARCEL_AREA_IN_HUC and PCT_IN_HUC appended as the last two columns."""
    table = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    by_id = parcels.set_index(PARCEL_ID_COL)
    for column in EXTRA_COLUMNS:
        table[column] = table[PARCEL_ID_COL].map(by_id[column]).map(str)
    table.to_csv(target, index=False)


def _markdown_table(header: tuple[str, ...], rows: list[tuple]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return lines


def build_readme(huc8: str, name: str, table: pd.DataFrame) -> str:
    """Analyst guide generated from the schema, package data, and the CSV counts."""
    schema = default_final_output_schema()
    forest_columns = set(schema.forest_proportion_columns)
    landcover_rows = [
        (f'LC_{int(entry["code"])}_PROP', entry["name"], "yes" if f'LC_{int(entry["code"])}_PROP' in forest_columns else "no")
        for entry in landcover_classes()
    ]
    documented = [column for group in COLUMN_DOCS.values() for column in group] + list(schema.landcover_proportion_columns)
    if sorted(documented) != sorted(schema.columns):
        raise HucValueError("Column documentation does not match the final output schema.")
    state_counts = table["STATE"].value_counts().sort_index()
    owncd_counts = table["OWNCD"].value_counts()
    owncd_rows = [
        (entry["code"], entry["name"], entry["source_derived_from"], int(owncd_counts.get(str(entry["code"]), 0)))
        for entry in ownership_classes()
    ]
    title = name.replace("_", " ")
    lines = [
        f"# {huc8} {title}: family forest ownership data package", "",
        "## What this package is", "",
        f"- Watershed: HUC-8 {huc8} ({title}).",
        f"- States: {', '.join(state_counts.index)}.",
        f"- Parcels: {len(table)} (" + ", ".join(f"{state} {count}" for state, count in state_counts.items()) + ").",
        "- Every parcel that crosses the HUC boundary is included whole. All pipeline columns (`PARCEL_AREA`, `LC_*_PROP`, `Forest_*`, `Total_*`) describe the whole parcel; "
        "`PARCEL_AREA_IN_HUC` and `PCT_IN_HUC` report the part of each parcel inside the HUC boundary.",
        "- No filters were applied: every parcel is included, whatever its owner class, size, or forest cover.",
        f"- Data year: {DATA_YEAR_NOTE}", "",
        "Files:", "",
        f"- `{huc8}_Full_Data_Table.csv`: one row per parcel, {len(schema.columns) + len(EXTRA_COLUMNS)} columns "
        f"({len(schema.columns)} pipeline columns, then {' and '.join(f'`{column}`' for column in EXTRA_COLUMNS)}).",
        f"- `{huc8}_Parcels.gpkg`: GeoPackage, layer `{PARCEL_LAYER}`, parcel polygons (whole parcels) in {TARGET_CRS} with only "
        + ", ".join(f"`{column}`" for column in (*GPKG_ID_COLUMNS, "PARCEL_AREA", "STATE", *EXTRA_COLUMNS))
        + ". `PARCEL_AREA` is in acres. It has no owner fields.",
        f"- `{huc8}_symbology_preview.png`: map preview of the watershed using the standard ownership/land-cover colors, clipped to the HUC outline (red) with state lines (black).",
        f"- `{huc8}_README.md`: this guide.", "",
        "## Column dictionary", "",
    ]
    for group, columns in COLUMN_DOCS.items():
        lines += [f"### {group}", ""] + _markdown_table(("Column", "Definition"), list(columns.items())) + [""]
    lines += [
        "### HUC boundary reference (last two CSV columns)", "",
        *_markdown_table(("Column", "Definition"), list(EXTRA_COLUMN_DOCS.items())), "",
        "### Land cover (LC_ codes)", "",
        "`LC_<code>_PROP` is the proportion (0-1) of the whole parcel covered by that land-cover class.", "",
        *_markdown_table(("Column", "Class", "Forested"), landcover_rows), "",
        "## Ownership classes (OWNCD)", "",
        f"`{FAMILY_OWNCD}` is Family; `-99` means ownership attributes were missing or incomplete.", "",
        *_markdown_table(("OWNCD", "Class", "Derived from", "Parcels in this file"), owncd_rows), "",
        "## Linking the files", "",
        "- CSV and parcel layer join 1:1 on `PRCLDMPID`; the build fails if the two do not match exactly.",
        "- Parcels link to their owner through `OWNERSHIP_ID` (many parcels per owner).",
        "- Keep ID columns (`PRCLDMPID`, `FIPS`, `PARCELAPN`, `OWNERSHIP_ID`, ZIP codes) as text so leading zeros survive.",
        "- geopandas: `parcels = gpd.read_file(\"<HUC8>_Parcels.gpkg\", layer=\"parcels\")`, then "
        "`parcels.merge(table, on=\"PRCLDMPID\", how=\"left\", validate=\"one_to_one\", suffixes=(\"\", \"_csv\"))`.",
        "- QGIS: add the CSV as a delimited text layer with field-type detection off (all text), then use Layer Properties > Joins on `PRCLDMPID`.",
        "- ArcGIS Pro: import the CSV with ID fields as Text, then Add Join (or Join Field) from the parcel layer to the table on `PRCLDMPID`.", "",
    ]
    return "\r\n".join(lines)


def build_delivery_package(
    huc8: str,
    gdb_path: Path,
    csv_path: Path,
    output_dir: Path,
    logger: StructuredLogger | None = None,
    *,
    overwrite: bool = False,
) -> dict:
    """Build `<output_dir>/<huc8>_<Name>` via a staging folder; returns counts only (no owner text)."""
    logger = logger or build_huc_logger(None)
    details = {"huc8": huc8}
    with huc_stage(logger, DELIVERY_STAGE_NAME, details=details):
        validate_huc8(huc8, logger)
        if huc8 not in DELIVERY_HUCS:
            raise _fail(logger, HucLogDefinitions.HUC_INPUT_INVALID, "huc8 is not a delivery HUC.", {**details, "reason": "huc8_not_in_delivery_set"})
        started = time.monotonic()
        name = DELIVERY_HUCS[huc8]
        final_path = output_dir / f"{huc8}_{name}"
        staged = output_dir / f"{huc8}_{name}.staging"
        if final_path.exists() and not overwrite:
            raise fail_stage(
                logger, DELIVERY_STAGE_NAME, HucLogDefinitions.HUC_OUTPUT_EXISTS,
                HucFileExistsError(f"Delivery folder already exists; use --overwrite to replace it: {final_path.name}"), details,
            )
        if staged.exists():
            raise fail_stage(
                logger, DELIVERY_STAGE_NAME, HucLogDefinitions.HUC_OUTPUT_EXISTS,
                HucFileExistsError(f"Leftover staging folder must be removed first: {staged.name}"), details,
            )
        table = read_csv_join_table(csv_path, logger, details)
        preview_path = csv_path.with_name(f"{huc8}_symbology_preview.png")
        if not preview_path.is_file():
            raise _fail(logger, HucLogDefinitions.HUC_INPUT_INVALID, "Symbology preview PNG is missing.", {**details, "reason": "preview_missing"})
        parcels = build_parcel_layer(gdb_path, table, logger, details)
        staged.mkdir(parents=True)
        try:
            write_delivery_csv(csv_path, staged / f"{huc8}_Full_Data_Table.csv", parcels)
            shutil.copyfile(preview_path, staged / preview_path.name)
            pyogrio.write_dataframe(parcels, staged / f"{huc8}_Parcels.gpkg", layer=PARCEL_LAYER, driver="GPKG")
            with (staged / f"{huc8}_README.md").open("w", encoding="utf-8", newline="") as handle:
                handle.write(build_readme(huc8, name, table))
            if final_path.exists():  # --overwrite: replace only after the new package is complete
                shutil.rmtree(final_path)
            staged.rename(final_path)
        except BaseException:
            shutil.rmtree(staged, ignore_errors=True)  # only the staging path created by this call
            raise
        metrics = {"huc8": huc8, "parcel_count": len(parcels), "elapsed_seconds": round(time.monotonic() - started, 2)}
        logger.metric(DELIVERY_STAGE_NAME, "parcel_count", metrics["parcel_count"], unit="rows", source_package=PACKAGE_NAME, details=details)
    return metrics


__all__ = ["DELIVERY_HUCS", "build_delivery_package", "build_parcel_layer", "build_readme", "read_csv_join_table"]
