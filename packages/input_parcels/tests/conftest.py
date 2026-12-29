from __future__ import annotations

from pathlib import Path
import sys

import pytest


PACKAGES_ROOT = Path(__file__).resolve().parents[2]

for package_dir in sorted(path for path in PACKAGES_ROOT.iterdir() if path.is_dir() and path.name != "shared"):
    src_dir = package_dir / "src"
    if package_dir.name == "classifier":
        continue  # imported as `classifier.src...` from the packages root, never via its src dir
    if not src_dir.is_dir() and (package_dir / "__init__.py").is_file():
        src_dir = PACKAGES_ROOT  # flat layout: the package folder is itself importable
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))


@pytest.fixture
def prep_logger(tmp_path: Path):
    from input_parcels.src.helpers.logging import LoggingSettings, StructuredLogger

    return StructuredLogger(
        state_or_region="AZ",
        settings=LoggingSettings(
            json_path=tmp_path / "input_log.json", debug_enabled=True, console_output=False,
            issue_registry_path=Path(__file__).resolve().parents[3] / "config" / "fixed_issues.csv",
            fail_on_unknown_issue_code=True,
        ),
    )
