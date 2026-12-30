"""Root launcher for the AWS state relay."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "packages"))

from pipeline.src.scripts.aws_state_relay import main

if __name__ == "__main__":
    raise SystemExit(main())
