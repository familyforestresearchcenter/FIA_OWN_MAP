from __future__ import annotations

from pathlib import Path
import sys


PACKAGES_ROOT = Path(__file__).resolve().parents[2]

# `shared` is imported as a package from `packages\`; its `src` folder must not be on sys.path.
if str(PACKAGES_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGES_ROOT))
