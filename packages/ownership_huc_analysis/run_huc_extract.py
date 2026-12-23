from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parents[1]
INPUTS_ROOT = Path(os.environ.get("OWNERSHIP_INPUTS_ROOT", REPO_ROOT / "INPUTS"))
PACKAGES_ROOT = REPO_ROOT / "packages"
for package_name in ("ownership_huc_analysis", "ownership_pipeline", "ownership_classifier", "ownership_shared"):
    sys.path.insert(0, str(PACKAGES_ROOT / package_name / "src"))
sys.path.insert(0, str(PACKAGES_ROOT))  # flat packages (deduplication_grouping) import from the packages root

from ownership_huc_analysis.extract import extract_huc_gdb  # noqa: E402
from ownership_huc_analysis.logging import ISSUE_REGISTRY_PATH, build_huc_logger  # noqa: E402

DEFAULT_HUC8S = ("04300108", "06010105", "07070002")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build one state-style GDB per HUC-8 from state parcel GDBs.")
    parser.add_argument("--huc8", nargs="+", default=list(DEFAULT_HUC8S))
    parser.add_argument("--huc-json", type=Path, default=INPUTS_ROOT / "State_GDBs" / "DFF_Sampling" / "USGS_HUC8_NRCS_DFF.json")
    parser.add_argument("--state-gdb-dir", type=Path, default=INPUTS_ROOT / "State_GDBs" / "DFF_Sampling")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "outputs" / "DFF" / "huc_inputs")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    state_gdbs = {path.stem.upper(): path for path in sorted(args.state_gdb_dir.glob("*.gdb"))}
    if not state_gdbs:
        raise FileNotFoundError(f"No state GDBs found in {args.state_gdb_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    logger = build_huc_logger(args.output_dir / "huc_extract_log.json", ISSUE_REGISTRY_PATH)
    for huc8 in args.huc8:
        print(f"[started] {huc8}", flush=True)
        manifest = extract_huc_gdb(huc8, args.huc_json, state_gdbs, args.output_dir, logger)
        print(f"[completed] {huc8} | parcels={manifest['parcel_count']} | elapsed_seconds={manifest['elapsed_seconds']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
