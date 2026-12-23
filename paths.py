"""Where the data and generated outputs live: data/ in this repo (git-ignored), or the folder in the O2_DATA environment variable."""
import os
from pathlib import Path

DATA = Path(os.environ.get("O2_DATA", Path(__file__).resolve().parent / "data"))
