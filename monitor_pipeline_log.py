"""Root launcher for the structured pipeline log monitor."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "packages"))

from pipeline.src.scripts.pipeline_monitor import main

if __name__ == "__main__":
    raise SystemExit(main())
