from __future__ import annotations

from pathlib import Path
import sys


PACKAGES_ROOT = Path(__file__).resolve().parents[2]

for package_dir in sorted(path for path in PACKAGES_ROOT.iterdir() if path.is_dir()):
    src_dir = package_dir / "src"
    if not src_dir.is_dir() and (package_dir / "input_parcels").is_dir():
        src_dir = package_dir  # flat layout: importable folder sits at the package root
    if src_dir.is_dir() and str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
