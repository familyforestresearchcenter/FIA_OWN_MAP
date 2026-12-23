from __future__ import annotations

import argparse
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

from ownership_interpolated_enhancement import (  # noqa: E402
    ValidationError,
    build_structured_logger,
    make_validation_raster,
    parse_window_text,
)

DEFAULT_INPUT_PATH = Path("outputs") / "2025" / "stitched" / "US_Final_Collapsed_Forest.tif"
DEFAULT_OUTPUT_DIR = Path("outputs") / "2025" / "stitched" / "validation"
DEFAULT_STEM = "US_Final_Collapsed_Forest_validation"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a throwaway validation raster with synthetic held-out gaps (class 11), truth raster, and manifest."
    )
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="Collapsed forest raster.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for <stem>_s<seed>.tif, _truth.tif, _manifest.json, _dictionary.csv, _log.json.",
    )
    parser.add_argument("--seed", type=int, default=1, help="Non-negative seed; also part of the output names.")
    parser.add_argument("--holdout-fraction", type=float, default=0.01, help="Target share of known-forest pixels.")
    parser.add_argument(
        "--window",
        type=parse_window_text,
        default=None,
        help="col_off,row_off,width,height in pixels; outputs are cropped to it. Defaults to the full raster.",
    )
    parser.add_argument(
        "--size-distribution",
        type=Path,
        default=None,
        help="Measured gap size distribution JSON; defaults to the bundled distribution.",
    )
    parser.add_argument("--max-patch-area", type=int, default=200_000, help="Largest patch area in pixels.")
    parser.add_argument("--buffer-px", type=int, default=30, help="Minimum distance to existing unknown/nodata pixels.")
    parser.add_argument("--tile-size", type=int, default=2048, help="Core tile edge in pixels.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing validation outputs.")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = _resolve(args.input_path)
    output_dir = _resolve(args.output_dir)
    stem = f"{DEFAULT_STEM}_s{args.seed}"
    raster_path = output_dir / f"{stem}.tif"
    log_path = output_dir / f"{stem}_log.json"
    size_distribution = _resolve(args.size_distribution) if args.size_distribution else None
    logger = build_structured_logger(log_path)
    print(f"[started] make_validation_raster | {args.input_path} | seed={args.seed}", flush=True)
    try:
        manifest = make_validation_raster(
            input_path,
            raster_path,
            output_dir / f"{stem}_truth.tif",
            output_dir / f"{stem}_manifest.json",
            logger,
            seed=args.seed,
            holdout_fraction=args.holdout_fraction,
            window=args.window,
            size_distribution=size_distribution,
            max_patch_area_px=args.max_patch_area,
            buffer_px=args.buffer_px,
            tile_size=args.tile_size,
            overwrite=args.overwrite,
        )
    except ValidationError as error:
        print(f"[failed] make_validation_raster | {error} | log: {log_path.name}", file=sys.stderr, flush=True)
        return 1
    print(
        f"[completed] make_validation_raster | {raster_path.name} | patches={manifest['patch_count']}"
        f" | held_out_fraction={manifest['achieved_holdout_fraction']:.5f}",
        flush=True,
    )
    print(raster_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
