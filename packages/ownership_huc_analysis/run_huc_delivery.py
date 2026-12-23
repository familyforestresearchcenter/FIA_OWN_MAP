from __future__ import annotations

import argparse
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
PACKAGES_ROOT = REPO_ROOT / "packages"
for package_name in ("ownership_huc_analysis", "ownership_pipeline", "ownership_classifier", "ownership_shared"):
    sys.path.insert(0, str(PACKAGES_ROOT / package_name / "src"))
sys.path.insert(0, str(PACKAGES_ROOT))  # flat packages (deduplication_grouping) import from the packages root

from ownership_huc_analysis.delivery import DELIVERY_HUCS, build_delivery_package  # noqa: E402
from ownership_huc_analysis.logging import ISSUE_REGISTRY_PATH, build_huc_logger  # noqa: E402

DFF_ROOT = REPO_ROOT / "outputs" / "DFF"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the per-HUC DFF delivery package (CSV, parcel GeoPackage, README).")
    parser.add_argument("--huc", choices=sorted(DELIVERY_HUCS), help="Single HUC-8; default is all three.")
    parser.add_argument("--dff-dir", type=Path, default=DFF_ROOT, help="Folder holding <HUC8>_<Name> run outputs and huc_inputs.")
    parser.add_argument("--output-dir", type=Path, default=DFF_ROOT / "DFF_Delivery")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing delivery folder.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = build_huc_logger(args.output_dir.parent / "huc_delivery_log.json", ISSUE_REGISTRY_PATH)
    for huc8 in [args.huc] if args.huc else sorted(DELIVERY_HUCS):
        print(f"[started] {huc8}", flush=True)
        run_dir = args.dff_dir / f"{huc8}_{DELIVERY_HUCS[huc8]}"
        metrics = build_delivery_package(
            huc8, args.dff_dir / "huc_inputs" / f"{huc8}.gdb", run_dir / f"{huc8}_Full_Data_Table.csv",
            args.output_dir, logger, overwrite=args.overwrite,
        )
        print(f"[completed] {huc8} | parcels={metrics['parcel_count']} | elapsed_seconds={metrics['elapsed_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
