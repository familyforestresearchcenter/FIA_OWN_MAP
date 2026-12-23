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
    CollapseError,
    build_structured_logger,
    collapse_encoded_raster,
)

DEFAULT_INPUT_PATH = Path("outputs") / "2025" / "stitched" / "US_Final_Encoded.tif"
DEFAULT_OUTPUT_PATH = Path("outputs") / "2025" / "stitched" / "US_Final_Collapsed_Forest.tif"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Collapse the stitched encoded raster into the 10-class Collapsed Forest raster."
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help="Stitched encoded raster (relative paths resolve against the repo root).",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Collapsed forest raster to write (relative paths resolve against the repo root).",
    )
    parser.add_argument("--log-path", type=Path, default=None, help="Defaults to <output stem>_log.json.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing output raster and dictionary.")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = _resolve(args.input_path)
    output_path = _resolve(args.output_path)
    log_path = _resolve(args.log_path) if args.log_path else output_path.with_name(f"{output_path.stem}_log.json")
    logger = build_structured_logger(log_path)
    print(f"[started] collapse_forest_raster | {input_path}", flush=True)
    try:
        class_counts = collapse_encoded_raster(input_path, output_path, logger, overwrite=args.overwrite)
    except CollapseError as error:
        print(f"[failed] collapse_forest_raster | {error} | log: {log_path}", file=sys.stderr, flush=True)
        return 1
    print(f"[completed] collapse_forest_raster | {output_path} | classes={len(class_counts)}", flush=True)
    print(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
