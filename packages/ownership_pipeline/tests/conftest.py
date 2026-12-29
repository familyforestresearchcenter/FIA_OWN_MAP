from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
import pytest


TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
PACKAGES_ROOT = REPO_ROOT.parent

for package_dir in sorted(path for path in PACKAGES_ROOT.iterdir() if path.is_dir() and path.name != "shared"):
    src_dir = package_dir / "src"
    if package_dir.name == "classifier":
        continue  # imported as `classifier.src...` from the packages root, never via its src dir
    if not src_dir.is_dir() and (package_dir / "__init__.py").is_file():
        src_dir = PACKAGES_ROOT  # flat layout: the package folder is itself importable
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


@pytest.fixture
def final_output_source_table():
    """Build a synthetic pre-final-output table; per-row overrides replace the defaults."""

    def build(**overrides) -> pd.DataFrame:
        row_count = len(overrides.get("PRCLDMPID", ["p1"]))
        defaults = {
            "PRCLDMPID": ["p1"],
            "FIPS": ["10001"] * row_count,
            "PARCELAPN": [f"apn-{index}" for index in range(row_count)],
            "JOIN_INDEX": list(range(row_count)),
            "PARCEL_AREA": [1.0] * row_count,
            "Centroid": ["POINT (0 0)"] * row_count,
            "Centroid_X": [-100.0] * row_count,
            "Centroid_Y": [40.0] * row_count,
            "COUNTY_FIPS": ["001"] * row_count,
            "COUNTY_NAME": ["Alpha"] * row_count,
            "IL_Flag": [0] * row_count,
            "GOV_Flag": [0] * row_count,
            "OWN1": ["OWNER ONE"] * row_count,
            "OWN2": [""] * row_count,
            "MCAREOFNAM": [""] * row_count,
            "MHSNUMB": ["1"] * row_count,
            "MPREDIR": [""] * row_count,
            "MSTNAME": ["MAIN"] * row_count,
            "MMODE": ["ST"] * row_count,
            "MUNITPRFX": [""] * row_count,
            "MUNITNUM": [""] * row_count,
            "MCITY": ["ANYTOWN"] * row_count,
            "MSTATE": ["DE"] * row_count,
            "MZIP": ["01234"] * row_count,
            "MZIP4": ["0056"] * row_count,
            "ownership_id": [f"own-{index}" for index in range(row_count)],
            "owncd": [41] * row_count,
            "household_id": [None] * row_count,
            "is_junior": [False] * row_count,
            "classification_source": ["stub"] * row_count,
            "classification_reason": ["stubbed"] * row_count,
            "cleaned_owner": ["OWNER ONE"] * row_count,
        }
        return pd.DataFrame({**defaults, **overrides})

    return build

