"""Writes the two Kaggle notebooks from the cell lists below. The notebooks stay thin: logic lives in detection/ and
matching/. Run `python kaggle/build_notebooks.py` after editing a cell list; `--force` overwrites a notebook that
already holds outputs (a saved Kaggle run)."""
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent

COMMON_CONFIG = '''\
import os, sys
from pathlib import Path
# Paths: Kaggle defaults; tests override them through environment variables.
os.environ.setdefault("O2_DATA", "/kaggle/input/o2-data")      # MIVIA-IWDD-500/, complaints/, annotations/, features/QVHighlight
CODE = Path(os.environ.get("O2_CODE", "/kaggle/input/o2-code"))  # this repo, uploaded as a zip
sys.path.insert(0, str(CODE))
WORK = Path(os.environ.get("O2_WORK", "/kaggle/working"))
SMOKE = os.environ.get("O2_SMOKE") == "1"                       # tiny local test run
SEED = 0
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
'''

EXTRACT_CELLS = [
    ("md", "# O2 feature extraction\n\nVideos → CLIP and VideoMAE step features; complaint and QVHighlights texts → "
           "text features. Run on a T4 with internet on (Save & Run All). Rerunning resumes where a session stopped."),
    ("code", COMMON_CONFIG + '''\
FEATURES = WORK / "features"
BACKBONES = ["clip", "videomae"]
# add "mclip_xlmr" to compare M-CLIP in CV (needs: pip install multilingual-clip)
TEXT_ENCODERS = [e for e in os.environ.get("O2_TEXT_ENCODERS", "mclip,nllb_clip").split(",") if e]
LIMIT = 2 if SMOKE else None
'''),
    ("md", "## Environment"),
    ("code", '''\
import shutil, time
import numpy as np, pandas as pd, transformers
from paths import DATA
from complaints.labels import load_labels
from detection.backbones import extract_all, extract_video, kinetics_top5, load_clip, load_videomae
from detection.sampling import video_meta
print("torch", torch.__version__, "| transformers", transformers.__version__, "|", DEVICE,
      torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
all_labels = load_labels()
labels = all_labels.head(LIMIT) if LIMIT else all_labels
print(len(labels), "videos")
'''),
    ("md", "## Sanity check: VideoMAE loads with its real attention biases"),
    ("code", '''\
vm, vp = load_videomae(DEVICE)
top = kinetics_top5(vm, vp, all_labels.set_index("clip_id").video_path["vid0001"], DEVICE)
print(top)
assert "garbage collecting" in [k for k, _ in top], "VideoMAE weights look wrong"
'''),
    ("md", "## Video features (one row per 0.5 s step)"),
    ("code", '''\
stats = []
for bb in BACKBONES:
    model, proc = load_clip(DEVICE) if bb == "clip" else (vm, vp)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def fn(path, bb=bb, model=model, proc=proc):
        t = time.time()
        x = extract_video(path, bb, model, proc, DEVICE)
        sec, n = time.time() - t, video_meta(path)[1]
        stats.append({"backbone": bb, "clip_id": Path(path).stem, "seconds": sec, "frames": n,
                      "fps_processed": n / sec,
                      "peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else 0.0})
        return x

    done = extract_all(dict(zip(labels.clip_id, labels.video_path)), FEATURES / "mivia" / bb, fn)
    print(bb, "extracted now:", len(done))
stats_file = WORK / "extract_stats.csv"
st = pd.DataFrame(stats, columns=["backbone", "clip_id", "seconds", "frames", "fps_processed", "peak_mem_mb"])
if stats_file.exists():
    st = pd.concat([pd.read_csv(stats_file), st], ignore_index=True)
st.to_csv(stats_file, index=False)
shutil.copy(stats_file, FEATURES / "extract_stats.csv")
st.groupby("backbone")[["fps_processed", "peak_mem_mb"]].agg(["mean", "max"])
'''),
    ("md", "## Complaint texts"),
    ("code", '''\
from matching.data import load_complaints
from matching.text import MCLIP_REPO, NLLB_REPO, encode_clip_text, encode_mclip, load_text, save_text, translate
comp = load_complaints(DATA / "complaints" / "complaints.jsonl")
if LIMIT:
    comp = comp.groupby("lang").head(4)
TEXT = FEATURES / "text"
TEXT.mkdir(parents=True, exist_ok=True)
if "mclip" in TEXT_ENCODERS:
    from sentence_transformers import SentenceTransformer
    st_model = SentenceTransformer(MCLIP_REPO, device=DEVICE)
    save_text(TEXT / "text_mclip.npz", list(comp.key), encode_mclip(list(comp.text), st_model))
if "mclip_xlmr" in TEXT_ENCODERS:
    from multilingual_clip import pt_multilingual_clip
    xl = pt_multilingual_clip.MultilingualCLIP.from_pretrained("M-CLIP/XLM-Roberta-Large-Vit-B-32").eval()
    xt = transformers.AutoTokenizer.from_pretrained("M-CLIP/XLM-Roberta-Large-Vit-B-32")
    with torch.no_grad():
        e = np.concatenate([xl.forward(list(comp.text[i:i + 32]), xt).numpy() for i in range(0, len(comp), 32)])
    save_text(TEXT / "text_mclip_xlmr.npz", list(comp.key), e / np.linalg.norm(e, axis=1, keepdims=True))
if "nllb_clip" in TEXT_ENCODERS:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(NLLB_REPO)
    nllb = AutoModelForSeq2SeqLM.from_pretrained(NLLB_REPO).to(DEVICE).eval()
    english = pd.Series(comp.text.to_numpy(), index=comp.key.to_numpy())
    for lang in ("fr", "aeb"):
        m = (comp.lang == lang).to_numpy()
        english.loc[comp.key[m].to_numpy()] = translate(list(comp.text[m]), lang, nllb, tok)
    tr = pd.DataFrame({"key": comp.key, "lang": comp.lang, "text": comp.text,
                       "english": english.loc[comp.key].to_numpy()})
    tr.to_csv(TEXT / "translations.csv", index=False)
    cm, cp = load_clip(DEVICE)
    save_text(TEXT / "text_nllb_clip.npz", list(comp.key), encode_clip_text(list(tr.english), cm, cp, DEVICE))
    display(tr[tr.lang == "aeb"].head(5))
'''),
    ("md", "## QVHighlights queries (for optional matcher pretraining)"),
    ("code", '''\
ann = DATA / "annotations" / "moment_detr" / "data"
qvh = pd.concat([pd.read_json(ann / f"highlight_{s}_release.jsonl", lines=True) for s in ("train", "val")])
if LIMIT:
    qvh = qvh.head(5)
qkeys = qvh.qid.astype(str).tolist()
if "mclip" in TEXT_ENCODERS:
    save_text(TEXT / "text_qvh_mclip.npz", qkeys, encode_mclip(list(qvh.query), st_model))
if "nllb_clip" in TEXT_ENCODERS:
    save_text(TEXT / "text_qvh_clip.npz", qkeys, encode_clip_text(list(qvh.query), cm, cp, DEVICE))
print(len(qkeys), "queries")
'''),
    ("md", "## Output check and archive\n\nDownload `o2-features.zip`, unzip it into `DATA/features/`, and upload "
           "it as the Kaggle dataset `o2-features`."),
    ("code", '''\
for bb in BACKBONES:
    n = len([p for p in (FEATURES / "mivia" / bb).glob("*.npz") if not p.name.endswith(".tmp.npz")])
    print(bb, n, "feature files")
    assert n == len(labels)
for e in TEXT_ENCODERS:
    assert len(load_text(TEXT / f"text_{e}.npz")) == len(comp), e
print(len(comp), "complaint texts per encoder")
shutil.make_archive(str(WORK / "o2-features"), "zip", FEATURES)
'''),
]

TRAIN_CELLS = None  # Task 11

NOTEBOOKS = {"extract_features.ipynb": lambda: EXTRACT_CELLS, "train.ipynb": lambda: TRAIN_CELLS}


def build(name, cells):
    nb = nbformat.v4.new_notebook()
    nb.cells = [nbformat.v4.new_markdown_cell(s) if kind == "md" else nbformat.v4.new_code_cell(s)
                for kind, s in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    return nb


def main(force=False):
    for name, cells in NOTEBOOKS.items():
        if cells() is None:
            continue
        path = HERE / name
        if path.exists() and not force:
            old = nbformat.read(path, as_version=4)
            if any(c.get("outputs") for c in old.cells if c.cell_type == "code"):
                print(f"skip {path}: it holds a saved run (use --force)")
                continue
        nbformat.write(build(name, cells()), path)
        print(path)


if __name__ == "__main__":
    main(force="--force" in sys.argv)
