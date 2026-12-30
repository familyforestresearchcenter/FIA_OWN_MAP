"""Root launcher for the full-state smoke harness."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "packages"))

from pipeline.src.scripts.state_smoke import main

if __name__ == "__main__":
    raise SystemExit(main())
