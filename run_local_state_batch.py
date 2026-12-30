"""Root launcher for the local state batch runner."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "packages"))

from pipeline.src.scripts.local_state_batch import main

if __name__ == "__main__":
    raise SystemExit(main())
