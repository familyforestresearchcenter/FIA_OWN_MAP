from __future__ import annotations

import argparse
import json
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
    fill_unknown_forest,
    parse_window_text,
    score_fill,
)

DEFAULT_INPUT_PATH = Path("outputs") / "2025" / "stitched" / "US_Final_Collapsed_Forest.tif"
DEFAULT_OUTPUT_DIR = Path("outputs") / "2025" / "stitched" / "interpolation"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill unknown forest classes (7, 8, 11) by indicator IDW.")
    parser.add_argument("--input-path", type=Path, default=DEFAULT_INPUT_PATH, help="Collapsed or validation raster.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for <stem>_idw.tif and its log.")
    parser.add_argument("--truth", type=Path, default=None, help="Truth raster from the validation stage; prints the score.")
    parser.add_argument("--power", type=float, default=2.0)
    parser.add_argument("--max-distance-px", type=int, default=500)
    parser.add_argument("--tile-size", type=int, default=1024, help="Core tile edge in pixels.")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes; each holds about 1 GB at tile size 4096.")
    parser.add_argument("--window", type=parse_window_text, default=None, help="col_off,row_off,width,height in pixels.")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def _resolve(path: Path) -> Path:
    return path if path.is_absolute() else REPO_ROOT / path


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    input_path = _resolve(args.input_path)
    output_dir = _resolve(args.output_dir)
    output_path = output_dir / f"{input_path.stem}_idw.tif"
    log_path = output_dir / f"{input_path.stem}_idw_log.json"
    logger = build_structured_logger(log_path)
    print(f"[started] interpolate_unknown_forest | {args.input_path}", flush=True)
    try:
        counts = fill_unknown_forest(
            input_path,
            output_path,
            logger,
            power=args.power,
            max_distance_px=args.max_distance_px,
            tile_size=args.tile_size,
            window=args.window,
            overwrite=args.overwrite,
            workers=args.workers,
        )
        score = score_fill(output_path, _resolve(args.truth)) if args.truth else None
    except ValidationError as error:
        print(f"[failed] interpolate_unknown_forest | {error} | log: {log_path.name}", file=sys.stderr, flush=True)
        return 1
    print(f"[completed] interpolate_unknown_forest | {output_path.name} | {json.dumps(counts)}", flush=True)
    if score is not None:
        score_path = output_dir / f"{input_path.stem}_idw_score.json"
        score_path.write_text(
            json.dumps(
                {
                    "input": args.input_path.as_posix(),
                    "truth": args.truth.as_posix(),
                    "power": args.power,
                    "max_distance_px": args.max_distance_px,
                    "window": args.window,
                    **score,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(json.dumps(score))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
