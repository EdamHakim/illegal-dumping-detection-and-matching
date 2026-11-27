"""Where the O2 data lives. Code, tests and notebooks live here (Act Phase); data and generated outputs stay in Data/.
Set the environment variable O2_DATA to use another copy of the data."""
import os
from pathlib import Path

DATA = Path(os.environ.get("O2_DATA", "D:/Everything/ESPRIT/4IA/DL project/Data/Module 5/O2"))
