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
    measure_unknown_gap_sizes,
    parse_window_text,
)

DEFAULT_INPUT_PATH = Path("outputs") / "2025" / "stitched" / "US_Final_Collapsed_Forest.tif"
DEFAULT_OUTPUT_PATH = (
    Path("outputs") / "2025" / "stitched" / "validation" / "US_Final_Collapsed_Forest_gap_size_distribution.json"
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Measure the pixel-weighted size distribution of unknown-forest gaps (classes 7 and 8 merged)."
    )
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="Collapsed forest raster.")
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH, help="Distribution JSON to write.")
    parser.add_argument("--log-path", type=Path, default=None, help="Defaults to <output stem>_log.json.")
    parser.add_argument(
        "--window",
        type=parse_window_text,
        default=None,
        help="col_off,row_off,width,height in pixels; defaults to the full raster.",
    )
    parser.add_argument("--band-rows", type=int, default=512, help="Rows per full-width labelling band.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing distribution file.")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = _resolve(args.input_path)
    output_path = _resolve(args.output_path)
    log_path = _resolve(args.log_path) if args.log_path else output_path.with_name(f"{output_path.stem}_log.json")
    logger = build_structured_logger(log_path)
    print(f"[started] measure_gap_sizes | {args.input_path}", flush=True)
    try:
        distribution = measure_unknown_gap_sizes(
            input_path,
            logger,
            args.window,
            out_path=output_path,
            overwrite=args.overwrite,
            band_rows=args.band_rows,
        )
    except ValidationError as error:
        print(f"[failed] measure_gap_sizes | {error} | log: {log_path.name}", file=sys.stderr, flush=True)
        return 1
    print(
        f"[completed] measure_gap_sizes | {args.output_path} | components={distribution['component_count']}",
        flush=True,
    )
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
