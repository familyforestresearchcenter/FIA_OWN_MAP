from __future__ import annotations

import argparse
from pathlib import Path

from ..helpers.landcover import build_landcover_asset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the prepared landcover input from downloaded reference data.")
    parser.add_argument("--year", type=int, default=None, help="Reference year under data\\reference_layers. Defaults to the latest downloaded year.")
    parser.add_argument("--output-path", type=Path, default=None, help="Optional output GeoTIFF path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    print(build_landcover_asset(args.year, args.output_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
