from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
PACKAGES_ROOT = REPO_ROOT / "packages"
for package_name in (
    "ownership_interpolated_enhancement",
    "ownership_pipeline",
    "ownership_classifier",
    "ownership_shared",
):
    sys.path.insert(0, str(PACKAGES_ROOT / package_name / "src"))
sys.path.insert(0, str(PACKAGES_ROOT))  # flat packages (deduplication_grouping) import from the packages root

import geopandas as gpd  # noqa: E402
import rasterio  # noqa: E402

from ownership_interpolated_enhancement import count_state_classes, write_state_counts_csv  # noqa: E402

STITCHED = Path("outputs") / "2025" / "stitched"
UNKNOWN_CLASSES = ("Unknown Forest (Missing Attributes)", "Unknown Forest (No Parcel Coverage)")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write a state-by-class pixel count CSV for a collapsed forest raster.")
    parser.add_argument("--input-path", type=Path, default=STITCHED / "interpolation" / "US_Final_Collapsed_Forest_idw.tif")
    parser.add_argument("--dictionary", type=Path, default=STITCHED / "US_Final_Collapsed_Forest_dictionary.csv")
    parser.add_argument(
        "--states",
        type=Path,
        default=Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS")) / "PADUS4_0Geodatabase" / "tl_2022_us_state.shp",
    )
    parser.add_argument("--output-path", type=Path, default=None, help="Defaults to <input stem>_state_counts.csv beside the input.")
    parser.add_argument("--tile-size", type=int, default=4096)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = _resolve(args.input_path)
    output_path = _resolve(args.output_path) if args.output_path else input_path.with_name(f"{input_path.stem}_state_counts.csv")
    if output_path.exists() and not args.overwrite:
        print(f"[failed] state_class_counts | {output_path.name} exists; use --overwrite", file=sys.stderr)
        return 1
    with _resolve(args.dictionary).open(encoding="utf-8-sig", newline="") as handle:
        groups: dict[str, list[int]] = {}
        for row in csv.DictReader(handle):
            name = "Unknown Forest" if row["Map_Class"] in UNKNOWN_CLASSES else row["Map_Class"]
            groups.setdefault(name, []).append(int(row["Class_Value"]))
    with rasterio.open(input_path) as source:
        states = gpd.read_file(_resolve(args.states)).to_crs(source.crs).sort_values("NAME").reset_index(drop=True)
    print(f"[started] state_class_counts | {input_path.name} | {len(states)} polygons", flush=True)
    counts = count_state_classes(input_path, states, args.tile_size)
    write_state_counts_csv(output_path, states["NAME"], counts, groups)
    print(f"[completed] state_class_counts | {output_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
