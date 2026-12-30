from __future__ import annotations

from pathlib import Path
import sys


TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = TESTS_DIR.parent
PACKAGES_ROOT = PACKAGE_ROOT.parent

if str(PACKAGES_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGES_ROOT))  # `shared` and `reporting` are imported from the packages root
