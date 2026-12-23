from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from ..helpers.downloader import download_reference_bundle
from ..helpers.logging import default_structured_logger
from ..helpers.resolve import resolve_reference_bundle


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ownership pipeline reference layers.")
    parser.add_argument("--year", type=int, required=True, help="Target annual reference year.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=_default_output_root(),
        help="Root folder that will contain year-bucketed reference layer downloads.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-download files even when the staged file already exists.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Resolve files and write the manifest without downloading data.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    logger = default_structured_logger(
        base_dir=args.output_root,
        debug_enabled=True,
        console_output=False,
    )
    bundle = resolve_reference_bundle(args.year, logger=logger)
    manifest_path = download_reference_bundle(
        bundle,
        args.output_root,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
        logger=logger,
    )

    print(f"Resolved {len(bundle.assets)} reference assets for {args.year}.")
    print(manifest_path)
    return 0


def _default_output_root() -> Path:
    current_file = Path(__file__).resolve()
    for parent in current_file.parents:
        if (parent / "run_state_production.py").exists() and (parent / "packages").is_dir():
            return parent / "data" / "reference_layers"
    return Path.cwd() / "data" / "reference_layers"


if __name__ == "__main__":
    raise SystemExit(main())
