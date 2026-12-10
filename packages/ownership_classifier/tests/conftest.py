from __future__ import annotations

from pathlib import Path
import sys


TESTS_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = TESTS_DIR / "fixtures"
REPO_ROOT = TESTS_DIR.parent
PACKAGES_ROOT = REPO_ROOT.parent

for package_dir in sorted(path for path in PACKAGES_ROOT.iterdir() if path.is_dir()):
    src_dir = package_dir / "src"
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
