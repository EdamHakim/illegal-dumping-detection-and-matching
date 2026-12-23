import ast
import json
import re
import os
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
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


@pytest.mark.parametrize("name", NBS)
def test_notebook_defines_all_code_itself(name):
    """Every function and class of the project modules is defined in a notebook cell; nothing is imported from them."""
    nb = _nb(name)
    defined = {n.name for c in _code(nb) for n in ast.parse(c.source).body
               if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    for f in ["complaints/labels.py", *(p for d in ("detection", "matching") for p in (ROOT / d).glob("*.py"))]:
        tree = ast.parse((ROOT / f).read_text(encoding="utf-8"))
        missing = {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))} - defined
        assert not missing, (f, missing)
    for c in nb.cells:
        assert not re.search(r"^\s*(from|import)\s+(paths|complaints|detection|matching)\b", c.source, re.M), c.source[:80]
        assert not re.search(r"\b(the|this|our) repo\b|repository|build_notebooks|%%writefile|o2-code|\bgit\b", c.source, re.I), c.source[:80]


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


@pytest.mark.skipif(not ((DATA / "complaints/complaints.jsonl").exists() and cached("clip") and cached("videomae")), reason="data or weights missing")
def test_extract_notebook_smoke(tmp_path):
    encoders = ",".join(e for e, ok in (("mclip", cached("mclip")), ("nllb_clip", cached("nllb"))) if ok)
    _run("extract_features.ipynb", {"O2_DATA": str(DATA), "O2_WORK": str(tmp_path),
                                    "O2_SMOKE": "1", "O2_TEXT_ENCODERS": encoders}, tmp_path)
    for bb in ("clip", "videomae"):
        assert len(list((tmp_path / "features/mivia" / bb).glob("*.npz"))) == 2
    assert (tmp_path / "features/extract_stats.csv").exists() and (tmp_path / "o2-features.zip").exists()
    if "mclip" in encoders:
        with np.load(tmp_path / "features/text/text_mclip.npz") as z:
            assert len(z["keys"]) == 12


def _synthetic_inputs(root):
    """Features and text features for every real clip and complaint key, with signal the notebook can learn."""
    import pandas as pd
    from complaints.labels import load_labels
    from detection.sampling import save_features, step_times, video_meta
    from matching.data import load_complaints
    from matching.text import save_text
    rng = np.random.default_rng(0)
    labels = load_labels()
    dump = {"clip": rng.normal(size=512), "videomae": rng.normal(size=768)}
    clip_dir = {}
    for r in labels.itertuples():
        clip_dir[r.clip_id] = rng.normal(size=512)
        for bb, dim in (("clip", 512), ("videomae", 768)):
            # the real file length, as extraction uses: two annotations overstate it (vid0011, vid0462)
            x = rng.normal(scale=0.5, size=(len(step_times(video_meta(r.video_path)[2])), dim))
            if r.label:
                k = int(r.onset * 2)
                x[k:] += 2 * dump[bb]
                if bb == "clip":
                    x[max(0, k - 4):k + 16] += 2 * clip_dir[r.clip_id]
            save_features(root / "mivia" / bb / f"{r.clip_id}.npz", x)
    comp = load_complaints(DATA / "complaints/complaints.jsonl")
    emb = np.stack([clip_dir[c] + rng.normal(scale=0.5, size=512) if k == "true" else rng.normal(size=512)
                    for c, k in zip(comp.clip_id, comp.kind)])
    for e in ("mclip", "nllb_clip", "nllb33_clip"):
        save_text(root / "text" / f"text_{e}.npz", list(comp.key), emb)
    base = comp.key.str.rsplit("|", n=1).str[0]
    en = dict(zip(base[comp.lang == "en"], comp.text[comp.lang == "en"]))
    tr = pd.DataFrame({"key": comp.key, "lang": comp.lang, "text": comp.text,
                       "english": [en.get(b, t) for b, t in zip(base, comp.text)]})
    for name in ("translations.csv", "translations_nllb33.csv"):
        tr.to_csv(root / "text" / name, index=False)
    pd.DataFrame({"backbone": ["clip", "videomae"], "clip_id": "vid0001", "seconds": 1.0, "frames": 100,
                  "fps_processed": 100.0, "peak_mem_mb": 1.0}).to_csv(root / "extract_stats.csv", index=False)


@pytest.mark.skipif(not (DATA / "complaints/complaints.jsonl").exists(), reason="real data not present")
def test_train_notebook_smoke(tmp_path):
    if not (KAGGLE / "train.ipynb").exists():
        pytest.fail("train.ipynb not built")
    _synthetic_inputs(tmp_path / "features")
    _run("train.ipynb", {"O2_DATA": str(DATA), "O2_FEATURES": str(tmp_path / "features"),
                         "O2_WORK": str(tmp_path / "work"), "O2_SMOKE": "1", "O2_RETRAIN": "1"}, tmp_path)
    det = tmp_path / "work/detection"
    for a in ("clip", "videomae", "fusion_early", "fusion_mid", "fusion_late"):
        assert (det / f"predictions_{a}.csv").exists()
    assert list(pd.read_csv(det / "predictions_fusion_late.csv").columns) == ["clip_id", "split", "score", "is_dump", "onset"]
    assert (det / "folds.csv").exists()
    from detection.train import load_head
    assert load_head(det / "head_fusion_mid.pt", "cpu")[1].split == 512
    assert load_head(det / "head_fusion_early.pt", "cpu")[1].split == 0
    ch = json.loads((tmp_path / "work/matching_choices.json").read_text())
    assert set(ch["encoders"]) == {"mclip", "nllb_clip", "nllb33_clip"}
    assert ch["main_text"] in ch["encoders"]
    assert ch["det"] in ("clip", "videomae", "fusion_early", "fusion_mid", "fusion_late")
    assert all(v["alpha"] in (0.25, 0.5, 1.0) for v in ch["encoders"].values())
    assert all(np.isfinite(t) for v in ch["encoders"].values() for t in v["thresholds"].values())
    main = ch["main_text"]  # the smoke run forces the early arm, so the non-mid path runs end to end
    assert ch["encoders"][main]["fusion"] == "early" and not ch["encoders"][main]["qvh"]
    assert all(v["fusion"] == "mid" for e, v in ch["encoders"].items() if e != main)
    assert (tmp_path / "work/matching" / f"matcher_{main}.pt").exists()
    assert (tmp_path / "work/o2-model-bundle.zip").exists()
    from inference import DumpingPipeline
    with DumpingPipeline.from_bundle(tmp_path / "work/o2-model-bundle.zip", device="cpu") as pipe:
        assert pipe.det_arm == ch["det"] and pipe.text_encoder == main


def test_threshold_cell_uses_top1_rule():
    from kaggle.build_notebooks import TRAIN_CELLS
    src = _cell(TRAIN_CELLS, "def evaluate(")
    assert "top1_table(" in src and "sig(" not in src


def test_train_config_retrains_when_no_previous_detector(tmp_path, monkeypatch):
    from kaggle.build_notebooks import TRAIN_CONFIG
    monkeypatch.delenv("O2_RETRAIN", raising=False)
    monkeypatch.setenv("O2_PREV", str(tmp_path / "missing"))
    monkeypatch.setenv("O2_WORK", str(tmp_path))
    label = tmp_path / "data/MIVIA-IWDD-500/train/labels/vid0001.json"
    label.parent.mkdir(parents=True)
    label.write_text("")
    monkeypatch.setenv("O2_DATA", str(tmp_path / "data"))  # the cell setdefaults it; monkeypatch restores it
    ns = {}
    exec(TRAIN_CONFIG, ns)
    assert ns["RETRAIN_DETECTION"]


def test_qvh_cell_encodes_query_column(tmp_path):
    """Runs the QVHighlights cell with stand-in encoders, which the smoke run skips when no text model is cached."""
    import pandas as pd
    from kaggle.build_notebooks import EXTRACT_CELLS
    from matching.text import load_text, save_text
    ann = tmp_path / "annotations/moment_detr/data"
    ann.mkdir(parents=True)
    for s in ("train", "val"):
        pd.DataFrame({"qid": [1, 2], "query": ["a man dumps a bag", "a red car"]}).to_json(
            ann / f"highlight_{s}_release.jsonl", orient="records", lines=True)
    seen = []
    enc = lambda texts, *a: seen.extend(texts) or np.ones((len(texts), 4))
    ns = {"pd": pd, "DATA": tmp_path, "TEXT": tmp_path, "LIMIT": None, "TEXT_ENCODERS": ["mclip", "nllb_clip"],
          "save_text": save_text, "encode_mclip": enc, "encode_clip_text": enc, "DEVICE": "cpu",
          "need": lambda name: not (tmp_path / name).exists(), "mclip_model": lambda: None,
          "clip_text_model": lambda: (None, None)}
    exec(next(src for kind, src in EXTRACT_CELLS if kind == "code" and "highlight_" in src), ns)
    assert seen[:2] == ["a man dumps a bag", "a red car"]
    assert len(load_text(tmp_path / "text_qvh_mclip.npz")) == 2


def _kaggle_env(tmp_path, monkeypatch):
    """Inputs under tmp_path/input and no path env vars, as on Kaggle."""
    monkeypatch.setenv("O2_INPUT", str(tmp_path / "input"))
    for k in ("O2_DATA", "O2_FEATURES", "O2_PREV"):
        monkeypatch.setenv(k, "")  # recorded first, so monkeypatch restores what the cell sets
        monkeypatch.delenv(k)
    monkeypatch.setenv("O2_WORK", str(tmp_path))


def test_config_stops_and_lists_inputs_when_data_is_missing(tmp_path, monkeypatch):
    """Without the check, load_labels returned an empty table and the run died later on a missing column."""
    from kaggle.build_notebooks import TRAIN_CONFIG
    (tmp_path / "input" / "o2-features" / "mivia").mkdir(parents=True)
    _kaggle_env(tmp_path, monkeypatch)
    with pytest.raises(FileNotFoundError, match=r"o2-data dataset.*o2-features"):
        exec(TRAIN_CONFIG, {})


def test_config_finds_datasets_mounted_as_symlinks(tmp_path, monkeypatch):
    """pathlib's ** never enters a symlinked folder, so a symlinked mount was invisible to the search."""
    from kaggle.build_notebooks import TRAIN_CONFIG
    labels = tmp_path / "mnt" / "o2-data" / "MIVIA-IWDD-500" / "train" / "labels"
    labels.mkdir(parents=True)
    (labels / "vid0001.json").write_text("")
    (tmp_path / "input").mkdir()
    try:
        (tmp_path / "input" / "o2-data").symlink_to(tmp_path / "mnt" / "o2-data", target_is_directory=True)
    except OSError:
        pytest.skip("this user cannot create symlinks")
    _kaggle_env(tmp_path, monkeypatch)
    ns = {}
    exec(TRAIN_CONFIG, ns)
    assert ns["DATA"] == tmp_path / "input" / "o2-data"


def test_config_finds_datasets_wherever_kaggle_mounts_them(tmp_path, monkeypatch):
    from kaggle.build_notebooks import TRAIN_CONFIG
    inp = tmp_path / "input" / "datasets" / "someone"
    for name, marker in (("o2-data", "MIVIA-IWDD-500/train/labels/vid0001.json"),
                         ("o2-features", "extract_stats.csv"), ("o2-detection", "cv_videomae.json")):
        (inp / name / marker).parent.mkdir(parents=True, exist_ok=True)
        (inp / name / marker).write_text("")
    _kaggle_env(tmp_path, monkeypatch)
    ns = {}
    exec(TRAIN_CONFIG, ns)
    assert os.environ["O2_DATA"] == str(inp / "o2-data") and ns["DATA"] == inp / "o2-data"
    assert ns["FEATURES"] == inp / "o2-features" and ns["PREV"] == inp / "o2-detection"


def _cell(cells, marker):
    return next(src for kind, src in cells if kind == "code" and marker in src)


def test_extract_qvh_cell_loads_clip_itself(tmp_path):
    """With the complaint encoders skipped (their files exist), the QVH cell must still load CLIP on its own."""
    import pandas as pd
    from kaggle.build_notebooks import EXTRACT_CELLS
    from matching.text import load_text, save_text
    ann = tmp_path / "annotations/moment_detr/data"
    ann.mkdir(parents=True)
    for i, s in enumerate(("train", "val")):
        pd.DataFrame({"qid": [i], "query": ["a man dumps a bag"]}).to_json(
            ann / f"highlight_{s}_release.jsonl", orient="records", lines=True)
    loads = []
    ns = {"pd": pd, "DATA": tmp_path, "TEXT": tmp_path, "LIMIT": None, "TEXT_ENCODERS": ["nllb_clip"], "DEVICE": "cpu",
          "save_text": save_text, "load_clip": lambda d: loads.append(d) or ("model", "proc"),
          "encode_clip_text": lambda texts, m, p, d: np.ones((len(texts), 4)) if (m, p) == ("model", "proc") else None}
    exec(_cell(EXTRACT_CELLS, "def clip_text_model"), ns)
    exec(_cell(EXTRACT_CELLS, "highlight_"), ns)
    assert loads == ["cpu"] and len(load_text(tmp_path / "text_qvh_clip.npz")) == 2


@pytest.mark.skipif(not ((DATA / "complaints/complaints.jsonl").exists() and cached("clip") and cached("videomae")), reason="data or weights missing")
def test_extract_reuses_previous_features(tmp_path):
    import shutil
    import zipfile
    import pandas as pd
    from complaints.labels import load_labels
    from matching.data import load_complaints
    from matching.text import load_text, save_text
    prev = tmp_path / "prev"
    for bb in ("clip", "videomae"):
        (prev / "mivia" / bb).mkdir(parents=True)
        for c in load_labels().clip_id.head(2):
            shutil.copy(DATA / "features/mivia" / bb / f"{c}.npz", prev / "mivia" / bb / f"{c}.npz")
    keys = list(load_complaints(DATA / "complaints/complaints.jsonl").groupby("lang").head(4).key)
    save_text(prev / "text/text_mclip.npz", keys, np.full((len(keys), 4), 7.0))
    save_text(prev / "text/text_qvh_mclip.npz", ["1"], np.ones((1, 4)))
    pd.DataFrame({"backbone": ["clip", "videomae"], "clip_id": "marker", "seconds": 1.0, "frames": 1,
                  "fps_processed": 1.0, "peak_mem_mb": 1.0}).to_csv(prev / "extract_stats.csv", index=False)
    work = tmp_path / "work"
    _run("extract_features.ipynb", {"O2_DATA": str(DATA), "O2_WORK": str(work), "O2_SMOKE": "1",
                                    "O2_TEXT_ENCODERS": "mclip", "O2_PREV_FEATURES": str(prev)}, tmp_path)
    assert all((v == 7.0).all() for v in load_text(work / "features/text/text_mclip.npz").values())
    assert pd.read_csv(work / "features/extract_stats.csv").clip_id.tolist() == ["marker", "marker"]
    assert "text/text_mclip.npz" in zipfile.ZipFile(work / "o2-features.zip").namelist()


def test_train_selects_detector_by_oof():
    nb = _nb("train.ipynb")
    src = "\n".join(c.source for c in _code(nb))
    assert not re.search(r'^DET = "', src, re.M)
    assert 'max(DET_ARMS, key=lambda a: choice[a]["oof_f1"])' in src
    assert 'fuse_features(feats["clip"], feats["videomae"])' in src
    assert "prev_matches(PREV, a, folds)" in src
    assert 'feats["fusion"]' not in src and '"head_fusion"' not in src


def test_matching_cells_use_arm():
    from kaggle.build_notebooks import TRAIN_CELLS
    src = "\n".join(c for k, c in TRAIN_CELLS if k == "code")
    assert "mcfg(PRE[e])" not in src and "mcfg(PRE[MAIN_TEXT])" not in src
    assert any("ARM[MAIN_TEXT] = WIN" in line for line in src.splitlines())
    assert "OOF[e]" in src and "oofs[(e, PRE[e])])" not in src


def test_curve_examples_hits_are_contest_hits():
    from kaggle.build_notebooks import TRAIN_CELLS
    cell = next(c for k, c in TRAIN_CELLS if k == "code" and "picks = " in c)
    assert "T.onset[c] - 5 <= p.onset[c] <= T.onset[c] + 10" in cell  # flagged but outside the window is a miss


def test_fusion_markdown_discloses_choices():
    from kaggle.build_notebooks import TRAIN_CELLS
    md = " ".join(c for k, c in TRAIN_CELLS if k == "md")
    assert "the same text adapter, plus one transformer layer" in md      # early is adapted too
    assert "Ties go to the simpler arm" in md
    assert "lean slightly towards the winner" in md                        # OOF bootstrap reuses the selection frames
    assert "the fusion stage chosen below" in md                           # Part 2 intro stays true if mid loses


def test_train_exports_matcher_and_bundle():
    from kaggle.build_notebooks import TRAIN_CELLS
    src = "\n".join(c for k, c in TRAIN_CELLS if k == "code")
    assert "save_matcher(" in src
    assert "o2-model-bundle" in src
    assert "manifest.json" in src
