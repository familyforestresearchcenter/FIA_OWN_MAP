from __future__ import annotations

import argparse
from pathlib import Path

from ..helpers.pad_overlay import OUTPUT_PATH, build_pad_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the prepared PAD overlay input from downloaded reference data.")
    parser.add_argument("--year", type=int, default=None, help="Reference year under data\\reference_layers. Defaults to the latest downloaded year.")
    parser.add_argument("--output-path", type=Path, default=OUTPUT_PATH, help="Output shapefile path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(build_pad_overlay(args.year, args.output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
