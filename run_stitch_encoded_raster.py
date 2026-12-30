"""Root launcher for stitching state encoded rasters."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "packages"))

from pipeline.src.scripts.stitch_encoded import main

if __name__ == "__main__":
    raise SystemExit(main())
