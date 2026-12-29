from __future__ import annotations

from pathlib import Path
import sys


TESTS_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = TESTS_DIR.parent
PACKAGES_ROOT = PACKAGE_ROOT.parent

if str(PACKAGES_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGES_ROOT))  # `shared` is imported from the packages root

for package_dir in sorted(path for path in PACKAGES_ROOT.iterdir() if path.is_dir() and path.name != "shared"):
    src_dir = package_dir / "src"
    if (package_dir / "__init__.py").is_file():
        continue  # restructured packages are imported as `<pkg>.src...` from the packages root
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
