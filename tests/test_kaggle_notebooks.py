import ast
import os
from pathlib import Path

import nbformat
import numpy as np
import pytest
from huggingface_hub import try_to_load_from_cache
from nbclient import NotebookClient

from paths import DATA

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle"
NBS = ["extract_features.ipynb", "train.ipynb"]
MODELS = {"clip": "openai/clip-vit-base-patch32", "videomae": "MCG-NJU/videomae-base-finetuned-kinetics",
          "mclip": "sentence-transformers/clip-ViT-B-32-multilingual-v1",
          "nllb": "facebook/nllb-200-distilled-600M"}


def cached(name):
    return isinstance(try_to_load_from_cache(MODELS[name], "config.json"), str)


def _nb(name):
    path = KAGGLE / name
    if not path.exists() and name == "train.ipynb":
        pytest.skip("train.ipynb not built yet")
    return nbformat.read(path, as_version=4)


def _code(nb):
    return [c for c in nb.cells if c.cell_type == "code"]


@pytest.mark.parametrize("name", NBS)
def test_saved_without_errors(name):
    assert not any(o.output_type == "error" for c in _code(_nb(name)) for o in c.get("outputs", []))


@pytest.mark.parametrize("name", NBS)
def test_config_cell_first(name):
    code = _code(_nb(name))
    assert 'os.environ.setdefault("O2_DATA"' in code[0].source
    assert "import paths" not in code[0].source and "from complaints" not in code[0].source


@pytest.mark.parametrize("name", NBS)
def test_code_cells_parse(name):
    for c in _code(_nb(name)):
        ast.parse("\n".join(l for l in c.source.splitlines() if not l.lstrip().startswith(("!", "%"))))


@pytest.mark.parametrize("name", NBS)
def test_builder_matches_saved(name):
    from kaggle.build_notebooks import NOTEBOOKS, build
    saved = _nb(name)
    built = build(name, NOTEBOOKS[name]())
    first_code = lambda nb: next(i for i, c in enumerate(nb.cells) if c.cell_type == "code")
    strip = lambda nb: [c.source for i, c in enumerate(nb.cells) if i != first_code(nb)]  # config cell is the user's
    assert strip(saved) == strip(built)


def _run(name, env, tmp_path):
    nb = nbformat.read(KAGGLE / name, as_version=4)
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    try:
        NotebookClient(nb, timeout=3600, kernel_name="python3",
                       resources={"metadata": {"path": str(tmp_path)}}).execute()
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    return nb


@pytest.mark.skipif(not (DATA.is_dir() and cached("clip") and cached("videomae")), reason="data or weights missing")
def test_extract_notebook_smoke(tmp_path):
    encoders = ",".join(e for e, ok in (("mclip", cached("mclip")), ("nllb_clip", cached("nllb"))) if ok)
    _run("extract_features.ipynb", {"O2_DATA": str(DATA), "O2_CODE": str(ROOT), "O2_WORK": str(tmp_path),
                                    "O2_SMOKE": "1", "O2_TEXT_ENCODERS": encoders}, tmp_path)
    for bb in ("clip", "videomae"):
        assert len(list((tmp_path / "features/mivia" / bb).glob("*.npz"))) == 2
    assert (tmp_path / "features/extract_stats.csv").exists() and (tmp_path / "o2-features.zip").exists()
    if "mclip" in encoders:
        with np.load(tmp_path / "features/text/text_mclip.npz") as z:
            assert len(z["keys"]) == 12
