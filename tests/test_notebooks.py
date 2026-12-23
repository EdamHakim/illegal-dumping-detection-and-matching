import json
import re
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


ROOT = NB.parents[1]


def media(nb):
    """Pictures or video saved in a notebook: they can show MIVIA frames, which we have no license to publish."""
    saved = json.dumps([[c.get("outputs"), c.get("attachments")] for c in nb.cells])
    return re.findall(r'"(?:image|video)/|data:(?:image|video)/', saved)


@pytest.mark.parametrize("cell", [
    {"outputs": [{"data": {"image/png": "x"}}]},
    {"outputs": [{"data": {"text/html": "<img src='data:image/jpeg;base64,x'>"}}]},
    {"outputs": [{"data": {"video/mp4": "x"}}]},
    {"attachments": {"a.png": {"image/png": "x"}}}])
def test_media_is_found_wherever_it_hides(cell):
    assert media(nbformat.from_dict({"cells": [cell]}))


def test_no_media_in_any_notebook():
    saved = [p for p in ROOT.glob("*/*.ipynb") if p.parent.name != "data" and p.name != "train run.ipynb"]  # that run is git-ignored
    assert len(saved) >= 3
    assert not [p.name for p in saved if media(nbformat.read(p, as_version=4))]
