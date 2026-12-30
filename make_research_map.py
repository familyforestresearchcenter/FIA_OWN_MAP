"""Root launcher for the research map."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "packages"))

from reporting.src.scripts.research_map import main

if __name__ == "__main__":
    raise SystemExit(main())
