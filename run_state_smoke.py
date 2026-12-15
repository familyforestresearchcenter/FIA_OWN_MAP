from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import rasterio


REPO_ROOT = Path(__file__).resolve().parent
PACKAGES_ROOT = REPO_ROOT / "packages"
for package_name in (
    "ownership_pipeline",
    "ownership_classifier",
    "name_matching",
    "ownership_shared",
    "configure_input_reference_data",
):
    sys.path.insert(0, str(PACKAGES_ROOT / package_name / "src"))
sys.path.insert(0, str(PACKAGES_ROOT))  # flat packages (input_parcels) import from the packages root

from configure_input_reference_data.helpers.reference_manifest import latest_reference_asset_path  # noqa: E402
from input_parcels import build_parcel_table, find_gdb_skip_ranges, layer_skip_ranges, prepare_state_gdb, read_state_boundaries  # noqa: E402
from ownership_pipeline import (  # noqa: E402
    LoggingSettings,
    StructuredLogger,
    assert_encoded_ownership_landcover_raster_contract,
    assert_final_output_table_contract,
    assert_join_index_raster_contract,
    build_encoded_ownership_landcover_raster,
    crop_landcover_to_join_index,
    finalize_dataset,
    default_ownership_pipeline_orchestrator,
    rasterize_parcel_join_index,
)


INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
COUNTY_PATH = INPUTS_ROOT / "tl_2020_us_county" / "tl_2020_us_county.shp"
STATE_REFERENCE_PATH = INPUTS_ROOT / "PADUS4_0Geodatabase" / "tl_2022_us_state.shp"
PAD_PATH = REPO_ROOT / "data" / "pad_public_fs_overlay.shp"
LANDCOVER_FALLBACK_PATH = REPO_ROOT / "data" / "landcover_nlcd2024_tcc2023_forest10.tif"


def _default_tribal_path() -> Path:
    candidate = latest_reference_asset_path("tribal_lands")
    if candidate is not None:
        return candidate
    return INPUTS_ROOT / "Indigenous_Lands_BIA_AIAN_National_LAR.shp"


def _default_landcover_path() -> Path:
    candidates = sorted((REPO_ROOT / "data").glob("landcover_nlcd*_tcc*_forest10.tif"))
    if candidates:
        return candidates[-1]
    return LANDCOVER_FALLBACK_PATH


TRIBAL_PATH = _default_tribal_path()
LANDCOVER_PATH = _default_landcover_path()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the full ownership pipeline smoke harness for one state.")
    parser.add_argument("--state", required=True, help="Two-letter state code, for example DE or PA.")
    parser.add_argument(
        "--gdb-path", type=Path, default=None,
        help="Optional canonical STATE.gdb or STATE county directory.",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory. Defaults to data/<STATE>_smoke_test.",
    )
    parser.add_argument("--max-classification-workers", type=int, default=None)
    return parser.parse_args()


def build_paths(state_code: str, output_dir: str | None) -> dict[str, Path]:
    state_code = state_code.upper()
    base = Path(output_dir) if output_dir is not None else REPO_ROOT / "data" / f"{state_code}_smoke_test"
    base.mkdir(parents=True, exist_ok=True)
    return {
        "base": base,
        "gdb_path": INPUTS_ROOT / "State_GDBs" / "Completed" / f"{state_code}.gdb",
        "county_path": COUNTY_PATH,
        "state_reference_path": STATE_REFERENCE_PATH,
        "tribal_path": TRIBAL_PATH,
        "pad_path": PAD_PATH,
        "landcover_path": LANDCOVER_PATH,
        "join_index_raster_path": base / f"{state_code}_join_index.tif",
        "cropped_landcover_path": base / f"{state_code}_landcover_crop.tif",
        "owncd_raster_path": base / f"{state_code}_owncd.tif",
        "encoded_raster_path": base / f"{state_code}_ownership_landcover_encoded.tif",
        "final_table_path": base / f"{state_code}_final_table.csv",
        "log_path": base / f"{state_code}_pipeline_log.json",
    }


def validate_inputs(paths: dict[str, Path]) -> None:
    required_keys = ("gdb_path", "county_path", "state_reference_path", "tribal_path", "pad_path", "landcover_path")
    missing_paths: list[str] = []
    for key in required_keys:
        if not paths[key].exists():
            missing_paths.append(f"{key}: {paths[key]}")
    if missing_paths:
        raise FileNotFoundError("Missing required inputs:\n- " + "\n- ".join(missing_paths))


def main() -> int:
    args = parse_args()
    state_code = args.state.upper()
    paths = build_paths(state_code, args.output_dir)
    if args.gdb_path is not None:
        paths["gdb_path"] = args.gdb_path
    validate_inputs(paths)
    state_boundary = read_state_boundaries(
        paths["county_path"], paths["state_reference_path"], state_code=state_code
    )

    logger = StructuredLogger(
        state_or_region=state_code,
        settings=LoggingSettings(
            json_path=paths["log_path"],
            debug_enabled=True,
            console_output=False,
            issue_registry_path=REPO_ROOT / "config" / "fixed_issues.csv",
            fail_on_unknown_issue_code=True,
        ),
    )
    paths["gdb_path"] = prepare_state_gdb(
        paths["gdb_path"], paths["base"] / "prepared" / f"{state_code}.gdb", logger=logger
    )
    gdb_skip_ranges = find_gdb_skip_ranges(paths["gdb_path"], logger=logger)

    print(f"Building {state_code} parcel preprocessing surface...")
    preprocessing_started = perf_counter()
    parcel_table = build_parcel_table(
        paths["gdb_path"],
        paths["county_path"],
        paths["tribal_path"],
        paths["pad_path"],
        parcel_columns=("FIPS", "PARCELAPN"),
        parcel_skip_ranges=layer_skip_ranges(gdb_skip_ranges, "parcels", "Parcels"),
        point_skip_ranges=layer_skip_ranges(gdb_skip_ranges, "Propertypoints", "PropertyPoints", "propertypoints"),
        logger=logger,
    )

    dataset = finalize_dataset(parcel_table, started=preprocessing_started, logger=logger)
    orchestrator = default_ownership_pipeline_orchestrator()
    orchestrator.logger = logger

    print("Running classifier and name matching...")
    classified = orchestrator.classify_dataset(
        dataset,
        owner1_col="OWN1",
        owner2_col="OWN2",
        max_workers=args.max_classification_workers,
    )
    matched = orchestrator.match_dataset(classified, owner1_col="OWN1", owner2_col="OWN2")
    resolved = orchestrator.resolve_ownership_overrides(matched)

    print(f"Rasterizing {state_code} JOIN_INDEX...")
    rasterize_parcel_join_index(
        parcel_table, paths["landcover_path"], paths["join_index_raster_path"], state_boundary=state_boundary
    )
    assert_join_index_raster_contract(paths["join_index_raster_path"])

    print(f"Cropping prepared landcover input to {state_code} extent...")
    crop_landcover_to_join_index(
        paths["landcover_path"],
        paths["join_index_raster_path"],
        paths["cropped_landcover_path"],
    )

    print("Building final table...")
    distributed = orchestrator.apply_landcover_distributions(
        resolved,
        parcel_raster_path=paths["join_index_raster_path"],
        landcover_raster_path=paths["cropped_landcover_path"],
    )
    final_output = orchestrator.build_final_output_table(distributed)
    assert_final_output_table_contract(final_output)
    final_output.table.to_csv(paths["final_table_path"], index=False)

    print("Building final encoded raster...")
    build_encoded_ownership_landcover_raster(
        resolved,
        join_index_raster_path=paths["join_index_raster_path"],
        landcover_raster_path=paths["cropped_landcover_path"],
        pad_path=paths["pad_path"],
        tribal_path=paths["tribal_path"],
        owncd_raster_path=paths["owncd_raster_path"],
        encoded_raster_path=paths["encoded_raster_path"],
    )
    assert_encoded_ownership_landcover_raster_contract(paths["encoded_raster_path"])

    with rasterio.open(paths["join_index_raster_path"]) as join_src:
        join_shape = (join_src.height, join_src.width)
    with rasterio.open(paths["encoded_raster_path"]) as encoded_src:
        encoded_shape = (encoded_src.height, encoded_src.width)

    print(f"{state_code} smoke complete")
    print(f"Final table rows: {len(final_output.table):,}")
    print(f"JOIN_INDEX raster shape: {join_shape}")
    print(f"Encoded raster shape: {encoded_shape}")
    print(f"Output directory: {paths['base']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
