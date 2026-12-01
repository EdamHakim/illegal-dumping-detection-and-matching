from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from paths import DATA

NB = Path(__file__).resolve().parents[1] / "notebooks" / "01_complaints.ipynb"


def test_saved_without_errors():
    nb = nbformat.read(NB, as_version=4)
    code = [c for c in nb.cells if c.cell_type == "code"]
    assert any(c.get("outputs") for c in code), "notebook saved without running"
    assert not any(o.output_type == "error" for c in code for o in c.get("outputs", []))


@pytest.mark.skipif(not DATA.is_dir(), reason="real data not present")
def test_notebook_runs():
    nb = nbformat.read(NB, as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(NB.parent)}}).execute()  # raises on any error cell
