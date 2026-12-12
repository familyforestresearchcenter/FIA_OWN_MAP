from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
PACKAGES_ROOT = REPO_ROOT / "packages"
for package_name in (
    "ownership_pipeline",
    "ownership_classifier",
    "name_matching",
    "ownership_shared",
):
    sys.path.insert(0, str(PACKAGES_ROOT / package_name / "src"))
sys.path.insert(0, str(PACKAGES_ROOT))  # flat packages (input_parcels) import from the packages root

from input_parcels import read_state_boundaries  # noqa: E402
from ownership_pipeline import (  # noqa: E402
    LoggingSettings,
    StructuredLogger,
    assert_encoded_ownership_landcover_raster_contract,
    discover_state_encoded_rasters,
    stitch_encoded_state_rasters,
    write_state_forest_acres_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stitch unpacked state encoded rasters into one filled mosaic.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=REPO_ROOT / "outputs" / "2025",
        help="Directory containing state folders like outputs\\2025\\AZ\\AZ_Final_Encoded.tif",
    )
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--log-path", type=Path, default=None)
    parser.add_argument("--max-fill-passes", type=int, default=4)
    parser.add_argument(
        "--county-path",
        type=Path,
        default=INPUTS_ROOT / "tl_2020_us_county" / "tl_2020_us_county.shp",
    )
    parser.add_argument(
        "--state-reference-path",
        type=Path,
        default=INPUTS_ROOT / "PADUS4_0Geodatabase" / "tl_2022_us_state.shp",
        help="State reference used only to map county STATEFP identifiers to STUSPS abbreviations.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    log_path = args.log_path or args.output_path.with_name(f"{args.output_path.stem}_log.json")
    logger = StructuredLogger(
        state_or_region="US",
        settings=LoggingSettings(
            json_path=log_path,
            debug_enabled=True,
            console_output=False,
            issue_registry_path=REPO_ROOT / "config" / "fixed_issues.csv",
            fail_on_unknown_issue_code=True,
        ),
    )
    raster_paths = discover_state_encoded_rasters(args.input_dir)
    state_boundaries = read_state_boundaries(args.county_path, args.state_reference_path)
    output_path = stitch_encoded_state_rasters(
        raster_paths,
        output_path=args.output_path,
        logger=logger,
        max_fill_passes=args.max_fill_passes,
        state_boundaries=state_boundaries,
        console_progress=True,
    )
    print("[started] encoded_raster_validation", flush=True)
    assert_encoded_ownership_landcover_raster_contract(output_path)
    print("[completed] encoded_raster_validation", flush=True)
    acres_path = write_state_forest_acres_csv(
        raster_paths,
        state_boundaries,
        output_path.with_name(f"{output_path.stem}_forest_acres_by_state.csv"),
        logger=logger,
    )
    print(f"[completed] forest_acres_by_state | {acres_path}", flush=True)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
