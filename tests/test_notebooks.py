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


@pytest.mark.skipif(not (DATA / "complaints/complaints.jsonl").exists(), reason="real data not present")
def test_notebook_runs():
    nb = nbformat.read(NB, as_version=4)
    NotebookClient(nb, timeout=600, kernel_name="python3",
                   resources={"metadata": {"path": str(NB.parent)}}).execute()  # raises on any error cell


@pytest.mark.parametrize("path", ["notebooks/01_complaints.ipynb", "kaggle/extract_features.ipynb", "kaggle/train.ipynb"])
def test_no_image_outputs(path):
    """Outputs can show MIVIA frames, which we have no license to publish."""
    nb = nbformat.read(NB.parents[1] / path, as_version=4)
    found = [k for c in nb.cells for o in c.get("outputs", []) for k in o.get("data", {}) if k.startswith("image/")]
    assert not found
