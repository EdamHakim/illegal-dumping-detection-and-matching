"""Writes the two Kaggle notebooks from the cell lists below. Logic lives in detection/ and matching/ (tested there);
each notebook defines that code itself in plain cells and imports nothing from the project. Run
`python kaggle/build_notebooks.py` after editing a cell list or a module; `--force` overwrites a notebook that already
holds outputs (a saved Kaggle run)."""
import ast
import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent

COMMON_CONFIG = '''\
import os, sys
from pathlib import Path
# Paths: Kaggle defaults; tests override them through environment variables.
INPUT = Path(os.environ.get("O2_INPUT", "/kaggle/input"))
def find_input(env, marker, name):
    """The env var if set, else the attached dataset holding `marker` (Kaggle's mount paths change between versions;
    os.walk also enters inputs mounted as symlinks, which pathlib's ** skips)."""
    if os.environ.get(env):
        return Path(os.environ[env])
    hit = next((root for root, dirs, files in os.walk(INPUT, followlinks=True) if marker in dirs + files), None)
    return Path(hit) if hit else INPUT / name
os.environ.setdefault("O2_DATA", str(find_input("O2_DATA", "MIVIA-IWDD-500", "o2-data")))  # MIVIA-IWDD-500/, complaints/, annotations/, features/QVHighlight
DATA = Path(os.environ["O2_DATA"])
if not any((DATA / "MIVIA-IWDD-500").glob("*/labels/*.json")):  # else load_labels returns an empty table
    raise FileNotFoundError(f"no MIVIA-IWDD-500/*/labels/*.json under {DATA}: attach the o2-data dataset or set "
                            f"O2_DATA. {INPUT} holds {sorted(str(p.relative_to(INPUT)) for p in INPUT.glob('*/*'))}")
print("data:", DATA)
WORK = Path(os.environ.get("O2_WORK", "/kaggle/working"))
SMOKE = os.environ.get("O2_SMOKE") == "1"                       # tiny local test run
SEED = 0
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
'''

EXTRACT_CELLS = [
    ("md", "# O2 feature extraction\n\n"
           "This notebook turns the raw inputs into the fixed-size features that `train.ipynb` learns from. Nothing is "
           "trained here: every model is a frozen, pretrained network downloaded from Hugging Face.\n\n"
           "**What it produces** in `/kaggle/working/features/`, zipped as `o2-features.zip`:\n\n"
           "| Output | Content |\n|---|---|\n"
           "| `mivia/clip/<clip>.npz` | one 512-number CLIP image vector per 0.5 s step of each of the 500 MIVIA videos |\n"
           "| `mivia/videomae/<clip>.npz` | one 768-number VideoMAE vector per 0.5 s step (16 frames around the step) |\n"
           "| `text/text_mclip.npz` | a multilingual CLIP vector for every complaint (en, fr, Derja) |\n"
           "| `text/text_nllb_clip.npz`, `text/translations.csv` | complaints translated to English with NLLB-600M, "
           "then CLIP text vectors |\n"
           "| `text/text_nllb33_clip.npz`, `text/translations_nllb33.csv` | the same with the larger NLLB-3.3B "
           "translator |\n"
           "| `text/text_qvh_*.npz` | QVHighlights query vectors, for optional matcher pretraining |\n"
           "| `extract_stats.csv` | speed and peak GPU memory per video |\n\n"
           "**How to run:** attach the `o2-data` dataset, choose a GPU (T4), turn Internet on (the weights download "
           "from Hugging Face), then *Save & Run All*. The first cell holds the settings: remove an entry from "
           "`TEXT_ENCODERS` to skip that encoder. If the `o2-features` dataset is attached too, its files are copied "
           "in first and only what is missing is computed (for example only the NLLB-3.3B texts); upload the new "
           "zip as a new version of `o2-features`. Videos already done are skipped, so re-running a cell after an "
           "error continues where it stopped."),
    ("code", COMMON_CONFIG + '''\
FEATURES = WORK / "features"
BACKBONES = ["clip", "videomae"]
# add "mclip_xlmr" to compare M-CLIP in CV (needs: pip install multilingual-clip)
TEXT_ENCODERS = [e for e in os.environ.get("O2_TEXT_ENCODERS", "mclip,nllb_clip,nllb33_clip").split(",") if e]
PREV_FEATURES = find_input("O2_PREV_FEATURES", "extract_stats.csv", "o2-features")  # optional: reuse its files
LIMIT = 2 if SMOKE else None
'''),
    ("md", "## Environment and labels\n\nPrints the library versions and the GPU, then loads the MIVIA labels for "
           "all 500 videos: clip id, train or test split, dumping or not, onset time and video path."),
    ("code", '''\
import shutil, time
import numpy as np, pandas as pd, transformers
print("torch", torch.__version__, "| transformers", transformers.__version__, "|", DEVICE,
      torch.cuda.get_device_name(0) if DEVICE == "cuda" else "")
all_labels = load_labels()
labels = all_labels.head(LIMIT) if LIMIT else all_labels
print(len(labels), "videos")
if PREV_FEATURES.exists():
    shutil.copytree(PREV_FEATURES, FEATURES, dirs_exist_ok=True)
    print("reused", sum(1 for f in FEATURES.rglob("*") if f.is_file()), "files from", PREV_FEATURES)
'''),
    ("md", "## Sanity check: VideoMAE weights\n\nVideoMAE's checkpoint stores its attention biases under names that "
           "some `transformers` versions do not recognise. If they were dropped, the features would be wrong with no "
           "error at all. So the first video is classified with VideoMAE's own Kinetics head: *garbage collecting* "
           "must be in the top 5, which only happens when the weights loaded correctly."),
    ("code", '''\
vm, vp = load_videomae(DEVICE)
top = kinetics_top5(vm, vp, all_labels.set_index("clip_id").video_path["vid0001"], DEVICE)
print(top)
assert "garbage collecting" in [k for k, _ in top], "VideoMAE weights look wrong"
'''),
    ("md", "## Video features\n\nEach video is cut into 0.5 s steps, and each step gets one row:\n"
           "- **CLIP ViT-B/32** embeds the single frame at that time (512 numbers): what is in the scene;\n"
           "- **VideoMAE** embeds 16 frames spaced 4 apart and centred on that time (768 numbers): what is moving.\n\n"
           "Frames are shrunk to a short side of 256 pixels while decoding, so the 4K videos fit in memory; both "
           "models resize to 224 anyway. Each video is saved as soon as it is done. The table at the end shows the "
           "processing speed (video frames per second) and the peak GPU memory of each backbone. This is the long "
           "part of the notebook."),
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
if not stats_file.exists() and (FEATURES / "extract_stats.csv").exists():
    shutil.copy(FEATURES / "extract_stats.csv", stats_file)  # keep the reused speed table
st = pd.DataFrame(stats, columns=["backbone", "clip_id", "seconds", "frames", "fps_processed", "peak_mem_mb"])
if stats_file.exists():
    st = pd.concat([pd.read_csv(stats_file), st], ignore_index=True)
st.to_csv(stats_file, index=False)
shutil.copy(stats_file, FEATURES / "extract_stats.csv")
st.groupby("backbone")[["fps_processed", "peak_mem_mb"]].agg(["mean", "max"])
'''),
    ("md", "## Complaint texts\n\nEvery complaint (true descriptions and near-misses, in English, French and "
           "Tunisian Derja) becomes one vector, in three ways, so `train.ipynb` can compare them:\n"
           "- **mclip**: a multilingual CLIP text encoder reads each language directly;\n"
           "- **nllb_clip**: NLLB-600M (distilled) translates French and Derja to English first, then the CLIP text "
           "encoder reads the English. The translations are saved in `translations.csv`;\n"
           "- **nllb33_clip**: the same with NLLB-3.3B, the largest NLLB model, saved in `translations_nllb33.csv`. "
           "If it cannot load on this machine, the distilled 1.3B model is used instead and the cell says so.\n\n"
           "The first Derja translations are shown below so you can judge their quality. An encoder whose file "
           "already exists is skipped.\n\n"
           "Both kinds of vector live in the same space as the CLIP image vectors above, which is what lets a "
           "complaint be compared with a video."),
    ("code", '''\
def need(name):
    return not (TEXT / name).exists()
def clip_text_model():
    global cm, cp
    if "cm" not in globals():
        cm, cp = load_clip(DEVICE)
    return cm, cp
def mclip_model():
    global st_model
    if "st_model" not in globals():
        from sentence_transformers import SentenceTransformer
        st_model = SentenceTransformer(MCLIP_REPO, device=DEVICE)
    return st_model
'''),
    ("code", '''\
TEXT = FEATURES / "text"
TEXT.mkdir(parents=True, exist_ok=True)
comp = load_complaints(DATA / "complaints" / "complaints.jsonl")
if LIMIT:
    comp = comp.groupby("lang").head(4)
if "mclip" in TEXT_ENCODERS and need("text_mclip.npz"):
    save_text(TEXT / "text_mclip.npz", list(comp.key), encode_mclip(list(comp.text), mclip_model()))
if "mclip_xlmr" in TEXT_ENCODERS and need("text_mclip_xlmr.npz"):
    from multilingual_clip import pt_multilingual_clip
    xl = pt_multilingual_clip.MultilingualCLIP.from_pretrained(MCLIP_XLMR_REPO).eval()
    xt = transformers.AutoTokenizer.from_pretrained(MCLIP_XLMR_REPO)
    with torch.no_grad():
        e = np.concatenate([xl.forward(list(comp.text[i:i + 32]), xt).numpy() for i in range(0, len(comp), 32)])
    save_text(TEXT / "text_mclip_xlmr.npz", list(comp.key), e / np.linalg.norm(e, axis=1, keepdims=True))
TRANSLATIONS = {"nllb_clip": "translations.csv", "nllb33_clip": "translations_nllb33.csv"}
FALLBACK = {"nllb33_clip": "facebook/nllb-200-distilled-1.3B"}  # pre-declared, if the 3.3B model cannot load
repos_file = TEXT / "text_repos.json"
used_repos = json.loads(repos_file.read_text()) if repos_file.exists() else {}
for e, repo in NLLB_ENCODERS.items():
    if e not in TEXT_ENCODERS or not need(f"text_{e}.npz"):
        continue
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    dtype = torch.float16 if DEVICE == "cuda" else torch.float32
    try:
        nllb = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=dtype).to(DEVICE).eval()
    except (OSError, RuntimeError) as err:
        if e not in FALLBACK:
            raise
        print(repo, "could not load:", err, "- using", FALLBACK[e])
        repo = FALLBACK[e]
        nllb = AutoModelForSeq2SeqLM.from_pretrained(repo, dtype=dtype).to(DEVICE).eval()
    tok = AutoTokenizer.from_pretrained(repo)
    tr = english_texts(comp, lambda texts, lang: translate(texts, lang, nllb, tok))
    del nllb
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    tr.to_csv(TEXT / TRANSLATIONS[e], index=False)
    save_text(TEXT / f"text_{e}.npz", list(comp.key), encode_clip_text(list(tr.english), *clip_text_model(), DEVICE))
    used_repos[e] = repo
    repos_file.write_text(json.dumps(used_repos, indent=2))
    print(e, "translated with", repo)
    display(tr[tr.lang == "aeb"].head(5))
'''),
    ("md", "## QVHighlights queries\n\nQVHighlights is a public set of YouTube videos with English sentences that "
           "describe moments in them. `train.ipynb` can pretrain the matcher on it before fitting it to MIVIA, and "
           "keeps that only if cross-validation says it helps. Only the sentences are encoded here; the matching "
           "video features come precomputed in `o2-data`."),
    ("code", '''\
ann = DATA / "annotations" / "moment_detr" / "data"
qvh = pd.concat([pd.read_json(ann / f"highlight_{s}_release.jsonl", lines=True) for s in ("train", "val")])
if LIMIT:
    qvh = qvh.head(5)
qkeys = qvh.qid.astype(str).tolist()
if "mclip" in TEXT_ENCODERS and need("text_qvh_mclip.npz"):
    save_text(TEXT / "text_qvh_mclip.npz", qkeys, encode_mclip(list(qvh["query"]), mclip_model()))
if {"nllb_clip", "nllb33_clip"} & set(TEXT_ENCODERS) and need("text_qvh_clip.npz"):  # both read English with CLIP
    save_text(TEXT / "text_qvh_clip.npz", qkeys, encode_clip_text(list(qvh["query"]), *clip_text_model(), DEVICE))
print(len(qkeys), "queries")
'''),
    ("md", "## Output check and archive\n\nChecks that every video has a feature file for each backbone and every "
           "complaint has a vector for each text encoder, then zips the whole `features/` folder into "
           "`o2-features.zip`.\n\n**Next:** download `o2-features.zip` from this notebook's output and upload it as the "
           "private Kaggle dataset `o2-features` (a new version if it already exists); `train.ipynb` reads from "
           "it. Keep an unzipped copy in "
           "your local data folder under `features/`."),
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

TRAIN_CONFIG = COMMON_CONFIG + '''\
FEATURES = find_input("O2_FEATURES", "extract_stats.csv", "o2-features")  # output of extract_features.ipynb
PREV = find_input("O2_PREV", "cv_videomae.json", "o2-detection")         # a previous run's detection/ folder
RETRAIN_DETECTION = os.environ.get("O2_RETRAIN") == "1" or not PREV.exists()  # False reuses PREV
print("features:", FEATURES, "| previous run:", PREV if PREV.exists() else "none")
SCENE_THR = 0.90          # set by eye from the closest-pairs sheet below
DET_ARMS = ["clip", "videomae", "fusion_early", "fusion_mid", "fusion_late"]  # two backbones, three ways to fuse them
TRAINED = DET_ARMS[:4]    # fusion_late trains nothing: it averages the clip and videomae heads
SEEDS = [0, 1, 2]         # refits of the final models, settings frozen at the first seed
POS_LENS = [2.0, 4.0, 6.0]
HEAD_EPOCHS = 40
TEXT_ENCODERS = ["mclip", "nllb_clip", "nllb33_clip"]   # add "mclip_xlmr" if it was extracted
QVH_PRETRAIN = [False, True]
MATCH_EPOCHS, QVH_EPOCHS = 60, 10
ALPHAS = (0.25, 0.5, 1.0)   # strengths of the matcher's learned correction (0 = zero-shot)
FOLDS, BOOT = 5, 2000
LEAK = ["vid0359", "vid0395"]
if SMOKE:
    POS_LENS, HEAD_EPOCHS, QVH_PRETRAIN, MATCH_EPOCHS, FOLDS, BOOT, SEEDS = [4.0], 2, [False], 2, 2, 50, [0, 1]
'''

TRAIN_CELLS = [
    ("md", "# O2 detection and complaint matching\n\nPart 1 detects dumping acts and their onset in every MIVIA "
           "video. Part 2 matches citizen complaints (en, fr, Derja) to detected acts. Every choice is made by "
           "5-fold scene-grouped cross-validation on the 400 training videos, never on test scores, although "
           "test scores from earlier runs were seen during development.\n\n"
           "**Outputs:** `detection/` (heads, predictions, CV choices, folds, score curves), `matching/` (trained "
           "matcher checkpoints), `matching_choices.json`, and `o2-model-bundle.zip` (the winning detector and "
           "matcher packaged for inference)."),
    ("code", TRAIN_CONFIG),
    ("md", "# Part 1: detection\n\n`vid0340` and `vid0358` stay in detection training (the official split is "
           "kept), although the complaint dataset dropped them: they show the same events as test `vid0359` and "
           "`vid0395`. Test results are also shown without those two test videos."),
    ("code", '''\
import json, shutil
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image
from sklearn.metrics import balanced_accuracy_score
labels = load_labels()
real = np.array([video_meta(p)[2] for p in labels.video_path])  # a few annotations overstate the file's length
off = np.abs(real - labels.duration.to_numpy()) > 1
print("annotation duration differs from the video file for", list(labels.clip_id[off]), "- using the file's")
labels["duration"] = real
train, test = labels[labels.split == "train"], labels[labels.split == "test"]
feats = {bb: {c: load_features(FEATURES / "mivia" / bb, c) for c in labels.clip_id} for bb in ("clip", "videomae")}
for bb in ("clip", "videomae"):
    bad = [c for c, d in zip(labels.clip_id, labels.duration) if abs(len(feats[bb][c]) - len(step_times(d))) > 1]
    assert not bad, (bb, bad[:5])
feats["fusion_early"] = feats["fusion_mid"] = fuse_features(feats["clip"], feats["videomae"])  # mid splits at 512 in its head
OUT = WORK / "detection"
OUT.mkdir(parents=True, exist_ok=True)
print(len(train), "train /", len(test), "test videos")
'''),
    ("md", "## Scenes and folds\n\nClips of one camera or event must not sit in different folds, or "
           "cross-validation would test on scenes it trained on. Scenes are clusters of CLIP video embeddings; "
           "check the closest pairs below and set `SCENE_THR` so that pairs from one scene are above it. If one "
           "scene grows bigger than a fold, the cell stops and asks for a higher `SCENE_THR`."),
    ("code", '''\
emb = {c: video_embedding(feats["clip"][c]) for c in labels.clip_id}
temb = {c: emb[c] for c in train.clip_id}
pairs = closest_pairs(temb, top=40)
png = pair_sheet(pairs, dict(zip(labels.clip_id, labels.video_path)), OUT / "closest_pairs.png", n=4 if SMOKE else 20)
display(pairs.head(20).round(3))
display(Image(str(png)))
groups = scene_groups(temb, SCENE_THR)
pd.Series(groups, name="group").rename_axis("clip_id").to_csv(OUT / "scene_groups.csv")
sizes = pd.Series(groups).value_counts()
print(len(sizes), "scenes over", len(groups), "train clips; largest:", sizes.head(5).tolist())
print("train/test near-duplicates at SCENE_THR (vid0340/vid0358 ~ vid0359/vid0395 are known):")
display(cross_split_pairs(emb, labels, SCENE_THR).round(3))
folds = make_folds(train, groups, k=FOLDS)
folds.rename_axis("clip_id").to_csv(OUT / "folds.csv")  # a previous run's heads are reused only with these folds
display(pd.crosstab(folds, train.set_index("clip_id").loc[folds.index, "event_type"]))
'''),
    ("md", "## Train the detection heads\n\nA small temporal head reads the step features and scores each 0.5 s "
           "step. Five arms: `clip` and `videomae` alone, and three stages at which the two are fused. "
           "`fusion_early` puts the CLIP (512) and VideoMAE (768) features of each step side by side (1280) into "
           "the same head. `fusion_mid` gives each backbone its own normalisation, projection to 64 and "
           "convolution, then joins the two streams for the shared convolutions and attention. The convolutions "
           "pad by repeating a clip's first and last steps: MIVIA clips stop a few seconds after the act, and with "
           "zero padding the heads learned to score a clip's end as dumping (cutting a normal clip short raised "
           "its score at the new end). Gradients are clipped at norm 1: without it, a fit could collapse late in "
           "training to 0.5 at every step. `fusion_late` "
           "trains nothing new: it averages the `clip` and `videomae` heads' step probabilities 50/50 and tunes "
           "its own threshold and shift on the averaged out-of-fold curves. A late-fusion win cannot separate "
           "\"two views\" from \"two models averaged\": no two-seed CLIP ensemble was run. Every arm gets the same "
           "`POS_LENS` grid and `HEAD_EPOCHS`; `params` gives each head's size (late counts both of its heads). "
           "A head saved by a previous run is reused only if that run used exactly these folds and the same "
           "`HEAD_VERSION` (the head's code and training). "
           "Cross-validation picks the target length around the onset (`POS_LENS`), the score threshold "
           "`tau` and the onset shift (the onset is the first step above `tau` plus the shift, capped at the "
           "video's last step). Among the `tau` and shift settings within 0.01 out-of-fold F1 of the best, the "
           "one with the lowest onset error D is kept: F1 alone drifts to late shifts, since the contest window "
           "forgives detections up to 10 s late. Then one head is fitted on all 400 training videos. The matcher "
           "in Part 2 searches the acts of the arm with the best out-of-fold F1 (`DET`), so the test split plays no "
           "part in that choice."),
    ("code", '''\
test_curves, oof_curves, choice, heads = {}, {}, {}, {}
for a in TRAINED:
    # shortcut: a reused arm keeps the onset rule and tau/shift of the run that made it; set RETRAIN_DETECTION
    # after changing decide or tune_tau_shift
    if not RETRAIN_DETECTION and prev_matches(PREV, a, folds):
        for f in (f"head_{a}.pt", f"cv_{a}.json", f"predictions_{a}.csv", f"oof_curves_{a}.npz", f"test_curves_{a}.npz"):
            shutil.copy(PREV / f, OUT / f)
        model, cfg, tau, shift = load_head(OUT / f"head_{a}.pt", DEVICE)
        print(f"{a}: reused from the previous run (same folds)")
    else:
        best = None
        for pl in POS_LENS:
            cfg = HeadConfig(epochs=HEAD_EPOCHS, pos_len=pl, split=512 if a == "fusion_mid" else 0)
            oof = cross_validate(feats[a], train, folds, cfg, DEVICE, SEED)
            tau, shift, f1 = tune_tau_shift(oof, train)
            print(f"{a}: pos_len {pl}  OOF F1 {f1:.3f}  tau {tau}  shift {shift}")
            if best is None or f1 > best[0]:
                best = (f1, pl, cfg, oof, tau, shift)
        f1, pl, cfg, oof, tau, shift = best
        model = fit_head(feats[a], train, cfg, DEVICE, SEED)
        save_head(OUT / f"head_{a}.pt", model, cfg, tau, shift, feats[a][train.clip_id.iloc[0]].shape[1])
        (OUT / f"cv_{a}.json").write_text(json.dumps({"pos_len": pl, "oof_f1": f1, "tau": tau, "shift": shift}))
        tc = predict_curves(model, feats[a], list(test.clip_id), DEVICE)
        np.savez(OUT / f"oof_curves_{a}.npz", **oof)
        np.savez(OUT / f"test_curves_{a}.npz", **tc)
        pd.concat([predictions_table(oof, labels, tau, shift), predictions_table(tc, labels, tau, shift)]
                  ).to_csv(OUT / f"predictions_{a}.csv", index=False)
    oof_curves[a] = dict(np.load(OUT / f"oof_curves_{a}.npz"))
    test_curves[a] = dict(np.load(OUT / f"test_curves_{a}.npz"))
    choice[a] = {**json.loads((OUT / f"cv_{a}.json").read_text()), "params": trainable_params(model)}
    heads[a] = (model, cfg, tau, shift)
# late fusion: average the clip and videomae heads' curves, then tune tau and shift on the averaged OOF curves
oof_curves["fusion_late"] = average_curves(oof_curves["clip"], oof_curves["videomae"])
test_curves["fusion_late"] = average_curves(test_curves["clip"], test_curves["videomae"])
tau, shift, f1 = tune_tau_shift(oof_curves["fusion_late"], train)
late = {"pos_len": [choice["clip"]["pos_len"], choice["videomae"]["pos_len"]], "oof_f1": f1, "tau": tau,
        "shift": shift, "weights": [0.5, 0.5]}
(OUT / "cv_fusion_late.json").write_text(json.dumps(late))
np.savez(OUT / "test_curves_fusion_late.npz", **test_curves["fusion_late"])
pd.concat([predictions_table(oof_curves["fusion_late"], labels, tau, shift),
           predictions_table(test_curves["fusion_late"], labels, tau, shift)]
          ).to_csv(OUT / "predictions_fusion_late.csv", index=False)
choice["fusion_late"] = {**late, "params": choice["clip"]["params"] + choice["videomae"]["params"]}
display(pd.DataFrame(choice).T)
DET = max(DET_ARMS, key=lambda a: choice[a]["oof_f1"])
print("Detector the matcher searches (best OOF F1):", DET)
preds = {a: pd.read_csv(OUT / f"predictions_{a}.csv").set_index("clip_id") for a in DET_ARMS}
'''),
    ("md", "## Test results (contest protocol)\n\nA detection p counts if g − Δt ≤ p ≤ g + 10 s, where g is the "
           "true onset; a detection outside that window is both a false positive and a miss. D is the mean onset "
           "error of the hits. F1_corr is F1 corrected for chance against the random reference (0 = chance). "
           "`always_median` and `random` are the baselines to beat."),
    ("code", '''\
T = test.set_index("clip_id")
def contest_frame(p, L):
    return pd.DataFrame({"label": L.label, "onset": L.onset, "is_dump": p.loc[L.index, "is_dump"].astype(bool),
                         "pred_onset": p.loc[L.index, "onset"]})
models = {f"head_{a}": contest_frame(preds[a], T) for a in DET_ARMS}
models["always_median"] = median_reference(T[["label", "onset", "duration"]], float(train.onset.median()))
def results(keep):
    rows = []
    for dt in (5.0, 3.0):
        rnd = random_reference(T.loc[keep].reset_index(), dt, seed=SEED)
        for name, df in list(models.items()) + [("random", None)]:
            m = rnd if df is None else score_detections(df.loc[keep], dt)
            ba = 0.5 if df is None else balanced_accuracy_score(df.loc[keep].label, df.loc[keep].is_dump)
            rows.append({"dt": dt, "model": name, **{k: m[k] for k in ("precision", "recall", "f1", "D", "D_norm")},
                         "F1_corr": chance_corrected(m["f1"], rnd["f1"]), "bal_acc": ba})
    return pd.DataFrame(rows).round(3)
print("All 100 test videos"); display(results(T.index))
print("Without the leaked", LEAK); display(results(T.index.difference(LEAK)))
rows = []
for col, groups_ in (("event_type", {"static": ["static dumping", "normal"], "dynamic": ["dynamic dumping", "normal"]}),
                     ("time_of_day", {"day": ["day"], "night": ["night"]})):
    for name, vals in groups_.items():
        keep = T.index[T[col].isin(vals)]
        for a in DET_ARMS:
            m = score_detections(models[f"head_{a}"].loc[keep], 5.0)
            rows.append({"subset": name, "model": a, "videos": len(keep), "f1": m["f1"], "recall": m["recall"], "D": m["D"]})
print("Breakdown at dt = 5 s (static/dynamic subsets include all normal videos)")
display(pd.DataFrame(rows).round(3))
print("Extraction speed and peak GPU memory (Kaggle GPU)")
display(pd.read_csv(FEATURES / "extract_stats.csv").groupby("backbone")[["fps_processed", "peak_mem_mb"]].agg(["mean", "max"]).round(1))
'''),
    ("md", "## Is the difference real?\n\nPaired bootstrap over the 100 test videos (F1 at Δt = 5 s). A model "
           "*beats* another only if the whole 95 % interval of the difference is above 0. With 100 videos the "
           "intervals are wide, so the same pairs are also compared on the 400 train videos' out-of-fold "
           "predictions. Those are the predictions `tau`, the shift and the target length were chosen on, which "
           "flatters every model a little, and not equally: `fusion_late` combines two heads whose target lengths "
           "were each tuned on their own curves, and `DET` is the best of five on this same set. The out-of-fold "
           "comparison therefore leans slightly towards arms with more selection steps.\n\n10 pairs are compared "
           "on each split: each fusion arm against each single backbone (6), the fusion arms against each other "
           "(3), and videomae against clip. Each interval is reported on its own, without multiple-comparison "
           "correction, so a single interval just above 0 is weak evidence."),
    ("code", '''\
Tr = T.reset_index()
def f1_stat(df):
    arr = df.reset_index(drop=True)
    return lambda i: score_detections(arr.iloc[i], 5.0)["f1"]
stats = {name: f1_stat(df) for name, df in models.items()}
stats["random"] = lambda i: random_reference(Tr.iloc[i], 5.0, n_draws=100, seed=SEED)["f1"]
def compare(pairs, stats, n):
    rows = []
    for a, b in pairs:
        d, lo, hi = bootstrap_diff(stats[a], stats[b], n, n=BOOT, seed=SEED)
        rows.append({"model": a, "vs": b, "F1 diff": d, "95% lo": lo, "95% hi": hi,
                     "verdict": "beats" if lo > 0 else "worse" if hi < 0 else "not distinguishable"})
    return pd.DataFrame(rows).round(3)
FUSED = ["fusion_early", "fusion_mid", "fusion_late"]
HEADS = ([(f"head_{f}", f"head_{b}") for f in FUSED for b in ("clip", "videomae")]
         + [(f"head_{f}", f"head_{g}") for i, f in enumerate(FUSED) for g in FUSED[i + 1:]]
         + [("head_videomae", "head_clip")])
print("Test, 100 videos")
display(compare(HEADS + [(f"head_{a}", ref) for a in DET_ARMS for ref in ("always_median", "random")], stats, len(Tr)))
Ltr = train.set_index("clip_id")
oof_stats = {f"head_{a}": f1_stat(contest_frame(preds[a], Ltr)) for a in DET_ARMS}
print("Out-of-fold, 400 train videos")
display(compare(HEADS, oof_stats, len(Ltr)))
'''),
    ("md", "## Seed spread\n\nEach head is refitted with every seed in `SEEDS`, keeping the target length, `tau` "
           "and shift chosen at the first seed; `fusion_late` at each seed averages that seed's clip and videomae "
           "heads, with its own `tau` and shift. The spread of test F1 (Δt = 5 s) shows how much of a gap between "
           "backbones the random seed alone could make."),
    ("code", '''\
def test_f1(tc, tau, shift):
    return score_detections(contest_frame(predictions_table(tc, labels, tau, shift).set_index("clip_id"), T), 5.0)["f1"]
rows, seed_tc = [], {}
for a in TRAINED:
    model, cfg, tau, shift = heads[a]
    for s in SEEDS:
        m = model if s == SEEDS[0] else fit_head(feats[a], train, cfg, DEVICE, s)
        seed_tc[(a, s)] = predict_curves(m, feats[a], list(test.clip_id), DEVICE)
        rows.append({"model": a, "seed": s, "f1": test_f1(seed_tc[(a, s)], tau, shift)})
for s in SEEDS:
    tc = average_curves(seed_tc[("clip", s)], seed_tc[("videomae", s)])
    rows.append({"model": "fusion_late", "seed": s, "f1": test_f1(tc, choice["fusion_late"]["tau"], choice["fusion_late"]["shift"])})
seed_f1 = pd.DataFrame(rows)
display(seed_f1.groupby("model").f1.agg(["mean", "std", "min", "max"]).round(3))
'''),
    ("md", "## Example score curves\n\nThe chosen detector's score over time for two hits (predicted onset inside "
           "the contest window at Δt = 5 s), two dumping videos it did not flag and two false alarms. Green: true "
           "onset; red dashes: predicted onset; dotted: threshold."),
    ("code", '''\
p, tau = preds[DET], choice[DET]["tau"]
hit = lambda c: T.onset[c] - 5 <= p.onset[c] <= T.onset[c] + 10  # contest window at dt = 5 s
picks = ([(c, "hit") for c in T.index if T.label[c] and p.is_dump[c] and hit(c)][:2]
         + [(c, "missed") for c in T.index if T.label[c] and not p.is_dump[c]][:2]
         + [(c, "false alarm") for c in T.index if not T.label[c] and p.is_dump[c]][:2])
fig, axes = plt.subplots(1, max(1, len(picks)), figsize=(3.2 * max(1, len(picks)), 2.6), squeeze=False)
for ax, (c, kind) in zip(axes[0], picks):
    curve = test_curves[DET][c]
    ax.plot(np.arange(len(curve)) * 0.5, curve)
    ax.axhline(tau, ls=":", c="grey")
    if T.label[c]:
        ax.axvline(T.onset[c], c="g", label="true onset")
    if p.is_dump[c]:
        ax.axvline(p.onset[c], c="r", ls="--", label="predicted")
    ax.set_title(f"{c} ({kind})", fontsize=8); ax.set_ylim(0, 1); ax.set_xlabel("s")
plt.tight_layout(); plt.show()
'''),
    ("md", "# Part 2: complaint matching\n\nAn act is the CLIP steps from onset − 2 s to onset + 8 s. The matcher "
           "scores a complaint against an act by CLIP cosine similarity plus a trained correction: a small text "
           "adapter and an attention over the act's steps (the default; the fusion stage chosen below can replace it "
           "for the main text encoder). Both start as \"no change\", so before training the matcher *is* zero-shot. It is trained on the 198 train dumping clips with complaints, on the same "
           "scene-grouped folds.\n\nThree text encoders are compared: `mclip` (multilingual CLIP, reads every "
           "language directly), `nllb_clip` and `nllb33_clip` (translate to English with NLLB-600M or NLLB-3.3B, "
           "then CLIP's own text encoder)."),
    ("code", '''\
comp = load_complaints(DATA / "complaints" / "complaints.jsonl")
ctrain, ctest = comp[comp.split == "train"], comp[comp.split == "test"]
cfeats, onsets = feats["clip"], dict(zip(labels.clip_id, labels.onset))
texts = {e: load_text(FEATURES / "text" / f"text_{e}.npz") for e in TEXT_ENCODERS}
QVH_TEXT = {"mclip": "text_qvh_mclip", "nllb_clip": "text_qvh_clip", "nllb33_clip": "text_qvh_clip"}
TEST_CLIPS = sorted(set(ctest.clip_id))
assert not set(TEST_CLIPS) & set(ctrain.clip_id)
mfolds = folds[folds.index.isin(ctrain.clip_id)]
nmk = near_miss_keys(comp)
LANGS = ["en", "fr", "aeb"]
def mcfg(pre, arm="mid"):
    return MatchConfig(epochs=MATCH_EPOCHS, pool=4, pretrain_epochs=QVH_EPOCHS if pre else 0, fusion=arm)  # 2 s acts in both arms, like QVH
def acts_for(clips, ons, cfg):
    return [pool_steps(a, cfg.pool) if cfg.pool > 1 else a for a in (act_window(cfeats[c], ons[c]) for c in clips)]
print(len(mfolds), "train clips with complaints;", len(TEST_CLIPS), "test clips")
'''),
    ("md", "## Translation quality (train complaints)\n\nThe fr and Derja complaints were written by translating "
           "English originals, so each translator's English can be compared with the original it came from. chrF "
           "(0-100, character n-gram F-score) measures how close they are; higher is better."),
    ("code", '''\
chrf_rows = {}
for e, name in (("nllb_clip", "translations.csv"), ("nllb33_clip", "translations_nllb33.csv")):
    f = FEATURES / "text" / name
    if e in TEXT_ENCODERS and f.exists():
        tr = pd.read_csv(f)
        chrf_rows[e] = chrf_table(tr[tr.key.isin(ctrain.key)])
display(pd.DataFrame(chrf_rows).round(1))
'''),
    ("md", "## Cross-validation: text encoder and QVHighlights pretraining\n\nRecall@1 per language: how often the "
           "right clip ranks first among the held-out fold's clips. Zero-shot is plain cosine similarity with no "
           "training, the reference to beat. `alpha` is how much of the learned correction is used (each fold model is "
           "trained once and scored at every `alpha`); the best mean R@1 is kept. QVHighlights pretraining is kept "
           "only where it raises R@1. The encoder with the best mean out-of-fold R@1 becomes `MAIN_TEXT`, the one "
           "the bootstrap and the demo use; the test split plays no part in that choice."),
    ("code", '''\
def r1_by_lang(d, col="score"):
    t = d[d.kind == "true"]
    top = t.loc[t.groupby("query")[col].idxmax()]
    return (top.candidate == top.clip_id).groupby(top.lang).mean()
pretrained, oofs, cv, ALPHA_OF, qvh_init = {}, {}, {}, {}, {}
if True in QVH_PRETRAIN:
    qvh = qvh_pairs(DATA / "annotations/moment_detr/data/highlight_train_release.jsonl", DATA / "features/QVHighlight/clip")
for e in TEXT_ENCODERS:
    for pre in QVH_PRETRAIN:
        if pre and e not in QVH_TEXT:
            continue
        cfg = mcfg(pre)
        if pre:
            if QVH_TEXT[e] not in qvh_init:  # nllb_clip and nllb33_clip read the same QVH text: pretrain once
                qvh_init[QVH_TEXT[e]] = pretrain_qvh(qvh, load_text(FEATURES / "text" / f"{QVH_TEXT[e]}.npz"), cfg, DEVICE, SEED)
            pretrained[e] = qvh_init[QVH_TEXT[e]]
        oof = cross_validate_matcher(cfeats, onsets, texts[e], ctrain, mfolds, cfg, DEVICE, SEED,
                                     (lambda e=e: pretrained[e]) if pre else None, alphas=ALPHAS)
        arm = "qvh" if pre else "mivia only"
        for a in ALPHAS:
            cv[(e, f"{arm} alpha={a}")] = r1_by_lang(oof[oof.alpha == a])
        ALPHA_OF[(e, pre)] = max(ALPHAS, key=lambda a: cv[(e, f"{arm} alpha={a}")].mean())
        oofs[(e, pre)] = oof[oof.alpha == ALPHA_OF[(e, pre)]]
        cv[(e, arm)] = cv[(e, f"{arm} alpha={ALPHA_OF[(e, pre)]}")]
    zs = []
    for k in sorted(mfolds.unique()):
        fc = list(mfolds.index[mfolds == k])
        q = ctrain[ctrain.clip_id.isin(fc) & (ctrain.kind == "true")]
        s = zero_shot_scores(np.stack([texts[e][x] for x in q.key]), [act_window(cfeats[c], onsets[c]) for c in fc])
        zs += [(r.key, r.clip_id, r.lang, r.kind, c, float(s[i, j])) for i, r in enumerate(q.itertuples()) for j, c in enumerate(fc)]
    cv[(e, "zero-shot")] = r1_by_lang(pd.DataFrame(zs, columns=["query", "clip_id", "lang", "kind", "candidate", "score"]))
print("Out-of-fold Recall@1 by language (chance ≈ 1 / clips per fold)")
display(pd.DataFrame(cv).T.round(3))
PRE = {e: max((p for p in QVH_PRETRAIN if (e, p) in oofs), key=lambda p: cv[(e, "qvh" if p else "mivia only")].mean())
       for e in TEXT_ENCODERS}
ALPHA = {e: ALPHA_OF[(e, PRE[e])] for e in TEXT_ENCODERS}
print("QVHighlights pretraining kept:", PRE)
print("Correction strength alpha kept:", ALPHA)
MAIN_TEXT = max(TEXT_ENCODERS, key=lambda e: cv[(e, "qvh" if PRE[e] else "mivia only")].mean())
print("Main text encoder (best mean OOF R@1):", MAIN_TEXT)
'''),
    ("md", "## Where text and video meet\n\nThe matcher above is one of three stages at which the complaint and "
           "the act can be fused. They are compared here on `MAIN_TEXT` at equal conditions: no QVHighlights "
           "pretraining, the same `MatchConfig` (epochs, learning rate, batch, losses, pooling), each arm at its own "
           "best `alpha`. All three start exactly at zero-shot CLIP (scale × cosine between the complaint and the "
           "act's mean step) and learn a correction that starts at zero, so a difference measures the fusion stage, "
           "not the starting point.\n\n"
           "- **late** (two towers): the text adapter only; text and video meet at the final cosine.\n"
           "- **mid** (the matcher above): the text adapter plus text-guided attention over the act's steps. Its "
           "out-of-fold run is the \"mivia only\" one above, reused.\n"
           "- **early** (joint transformer): the same text adapter, plus one transformer layer (width 128, 4 heads) that "
           "reads the complaint token and "
           "the act's steps together; a read-out on the complaint token adds the correction.\n\n"
           "The arm with the best mean out-of-fold R@1 is deployed for `MAIN_TEXT`. Ties go to the simpler arm "
           "(late, then mid). If mid wins, QVHighlights "
           "pretraining stays where the cross-validation above kept it; if late or early wins, that arm is deployed "
           "without it. The other encoders keep mid. The choices are sequential (encoder, then fusion stage, then "
           "the search score and thresholds below). Two caveats: `MAIN_TEXT` was chosen with the mid arm, which "
           "flatters mid a little on that encoder; and the joint transformer may be undertrained at the shared "
           "budget (it starts at zero-shot, so the worst case is staying near zero-shot)."),
    ("code", '''\
FUSIONS = ["late", "mid", "early"]
fus_oof, FUS_ALPHA = {"mid": oofs[(MAIN_TEXT, False)]}, {"mid": ALPHA_OF[(MAIN_TEXT, False)]}
for arm in ("late", "early"):
    oof = cross_validate_matcher(cfeats, onsets, texts[MAIN_TEXT], ctrain, mfolds, mcfg(False, arm), DEVICE, SEED,
                                 alphas=ALPHAS)
    FUS_ALPHA[arm] = max(ALPHAS, key=lambda a: r1_by_lang(oof[oof.alpha == a]).mean())
    fus_oof[arm] = oof[oof.alpha == FUS_ALPHA[arm]]
dim = len(next(iter(texts[MAIN_TEXT].values())))
fus = pd.DataFrame({a: r1_by_lang(fus_oof[a]) for a in FUSIONS}).T
fus["mean"] = fus.mean(1)
fus["alpha"] = pd.Series(FUS_ALPHA)
fus["params"] = pd.Series({a: trainable_params(_new(dim, mcfg(False, a), "cpu", None)) for a in FUSIONS})
print("Out-of-fold Recall@1 by fusion stage,", MAIN_TEXT, "without QVHighlights")
display(fus.round(3))
WIN = max(FUSIONS, key=lambda a: r1_by_lang(fus_oof[a]).mean())
if SMOKE:
    WIN = "early"  # the small local run exercises a non-default winner end to end
    print("smoke run: winner forced to", WIN)
ARM = {e: "mid" for e in TEXT_ENCODERS}
ARM[MAIN_TEXT] = WIN
OOF = {e: oofs[(e, PRE[e])] for e in TEXT_ENCODERS}
if WIN != "mid":
    PRE[MAIN_TEXT], ALPHA[MAIN_TEXT], OOF[MAIN_TEXT] = False, FUS_ALPHA[WIN], fus_oof[WIN]
print("Fusion stage deployed for", MAIN_TEXT, "(best mean OOF R@1):", WIN)
'''),
    ("md", "## Search score and per-language yes/no thresholds\n\nThe search score is the matcher's raw score "
           "(scale × cosine; a sigmoid of it saturates near 1 and leaves no room for a threshold), optionally plus "
           "log(detection probability); cross-validation keeps the better one. The yes/no answer is about the "
           "*top-ranked* clip, as in a real search: per language, the threshold on the top score separates queries "
           "whose top clip is right from the rest (wrong top clip, or a near-miss complaint that should get \"no\")."),
    ("code", '''\
det_oof = preds[DET]["score"]
def with_p(d, use_det):
    return d.assign(p=combine_det(d.score, d.candidate.map(det_oof)) if use_det else d.score.to_numpy())
def evaluate(d):
    t = top1_table(d, "p")
    thr = {l: tune_threshold(g.top[g.correct], g.top[~g.correct]) for l, g in t.groupby("lang")}
    yes = t.top >= t.lang.map(thr)
    return r1_by_lang(d, "p").mean(), balanced_accuracy_score(t.correct, yes), thr
USE_DET, THR, rows = {}, {}, []
for e in TEXT_ENCODERS:
    res = {u: evaluate(with_p(OOF[e], u)) for u in (False, True)}
    for u, (r1, ba, _) in res.items():
        rows.append({"encoder": e, "score": "match + log detection" if u else "match", "OOF R@1": r1, "top-1 yes/no bal. acc": ba})
    USE_DET[e] = res[True][0] + res[True][1] > res[False][0] + res[False][1]
    THR[e] = res[USE_DET[e]][2]
display(pd.DataFrame(rows).round(3))
print("Kept:", {e: "match + log detection" if u else "match" for e, u in USE_DET.items()})
display(pd.DataFrame(THR).round(3))
'''),
    ("md", "## Final matchers and test ranking\n\nEach matcher is refitted on all 198 train clips with the choices "
           "above, which are saved to `matching_choices.json` before any test score is computed. Then each test "
           "complaint ranks the 50 test clips at their true onsets. The second table applies the top-1 yes/no rule "
           "to every test complaint, near-misses included: \"yes\" is right when the top clip is the true one, "
           "\"no\" is right otherwise."),
    ("code", '''\
final = {e: fit_matcher(cfeats, onsets, texts[e], ctrain, list(mfolds.index), mcfg(PRE[e], ARM[e]), DEVICE, SEED,
                        pretrained.get(e) if PRE[e] else None) for e in TEXT_ENCODERS}
for e in TEXT_ENCODERS:
    final[e].alpha = ALPHA[e]
CHOICES = {"main_text": MAIN_TEXT, "det": DET,
           "encoders": {e: {"qvh": bool(PRE[e]), "fusion": ARM[e], "alpha": ALPHA[e], "use_det": bool(USE_DET[e]),
                            "thresholds": THR[e]}
                        for e in TEXT_ENCODERS}}
(WORK / "matching_choices.json").write_text(json.dumps(CHOICES, indent=1))  # fixed before any test cell runs
MATCH_OUT = WORK / "matching"
MATCH_OUT.mkdir(parents=True, exist_ok=True)
for e in TEXT_ENCODERS:
    edim = len(next(iter(texts[e].values())))
    save_matcher(MATCH_OUT / f"matcher_{e}.pt", final[e], mcfg(PRE[e], ARM[e]), edim, e, USE_DET[e], THR[e])
aq = ctest.reset_index(drop=True)            # true and near-miss complaints
is_true = (aq.kind == "true").to_numpy()
tq = aq[is_true].reset_index(drop=True)
true_idx = tq.clip_id.map({c: i for i, c in enumerate(TEST_CLIPS)}).to_numpy()
det_test = preds[DET]["score"]
def test_scores(model, e):
    s = score(model, np.stack([texts[e][k] for k in aq.key]), acts_for(TEST_CLIPS, onsets, mcfg(PRE[e], ARM[e])), DEVICE)
    return combine_det(s, det_test.loc[TEST_CLIPS].to_numpy()[None]) if USE_DET[e] else s
scores, yn_rows = {}, []
for e in TEXT_ENCODERS:
    s = test_scores(final[e], e)
    scores[e] = s[is_true]
    scores[f"{e} zero-shot"] = zero_shot_scores(np.stack([texts[e][k] for k in tq.key]),
                                                [act_window(cfeats[c], onsets[c]) for c in TEST_CLIPS])
    long = pd.DataFrame({"query": np.repeat(aq.key.to_numpy(), len(TEST_CLIPS)), "lang": np.repeat(aq.lang.to_numpy(), len(TEST_CLIPS)),
                         "kind": np.repeat(aq.kind.to_numpy(), len(TEST_CLIPS)), "clip_id": np.repeat(aq.clip_id.to_numpy(), len(TEST_CLIPS)),
                         "candidate": np.tile(TEST_CLIPS, len(aq)), "score": s.ravel()})
    for l, t in top1_table(long).groupby("lang"):
        yes = t.top >= THR[e][l]
        yn_rows.append({"model": e, "lang": l, "queries": len(t), "top clip right": t.correct.mean(),
                        "yes when right": yes[t.correct].mean(), "no otherwise": (~yes[~t.correct]).mean(),
                        "bal. acc": balanced_accuracy_score(t.correct, yes)})
rank_rows = [{"model": name, "lang": l, **ranking_metrics(s[(tq.lang == l).to_numpy()], true_idx[(tq.lang == l).to_numpy()])}
             for name, s in scores.items() for l in LANGS]
print(f"Ranking {len(TEST_CLIPS)} test clips at their true onsets; chance R@1 = {1 / len(TEST_CLIPS):.3f}")
display(pd.DataFrame(rank_rows).pivot(index="model", columns="lang").round(3))
print("Top-1 yes/no on all test complaints (true and near-miss)")
display(pd.DataFrame(yn_rows).round(3))
'''),
    ("md", "## Near-miss complaints\n\nEach near-miss describes the right clip with one detail wrong. Pairwise "
           "accuracy: how often the true complaint outscores its near-misses (0.5 = chance)."),
    ("code", '''\
def nm_scores(model, e, l, cfg):
    q = tq[tq.lang == l]
    tr_, nr_ = [], []
    for r in q.itertuples():
        ks = [r.key] + nmk[(r.clip_id, l)][:2]
        s = score(model, np.stack([texts[e][k] for k in ks]), acts_for([r.clip_id], onsets, cfg), DEVICE)[:, 0]
        tr_.append(s[0]); nr_.append(s[1:3])
    return q.clip_id.to_numpy(), np.array(tr_), np.array(nr_)
NM, nm_rows = {}, []
for e in TEXT_ENCODERS:
    for l in LANGS:
        NM[(e, l)] = nm_scores(final[e], e, l, mcfg(PRE[e], ARM[e]))
        nm_rows.append({"model": e, "lang": l, "pairwise acc": pairwise_acc(*NM[(e, l)][1:])})
display(pd.DataFrame(nm_rows).round(3))
'''),
    ("md", "## Fusion stages on the test clips\n\nThe three text–video arms are refitted on all 198 train clips "
           "for `MAIN_TEXT`, without QVHighlights, each at its own `alpha`. Scores are the raw matcher scores with "
           "no detector term, so only the fusion stage differs. The paired bootstrap of R@1 runs per language over "
           "the 50 test clips and over the train clips' out-of-fold scores: 3 pairs per language, each interval on "
           "its own, without multiple-comparison correction. Out-of-fold R@1 ranks among a fold's ~40 clips and "
           "test R@1 among 50, so the values are not comparable across the two; the paired differences are. The "
           "out-of-fold frames also picked each arm's `alpha` and the winner, so the out-of-fold differences lean "
           "slightly towards the winner; the test rows are the unbiased ones. The seed spread refits every arm with "
           "each seed in `SEEDS`."),
    ("code", '''\
tkeys, tacts = np.stack([texts[MAIN_TEXT][k] for k in tq.key]), acts_for(TEST_CLIPS, onsets, mcfg(False))
fus_models, test_hits, rows = {}, {}, []
for a in FUSIONS:
    for s_ in SEEDS:
        m = fit_matcher(cfeats, onsets, texts[MAIN_TEXT], ctrain, list(mfolds.index), mcfg(False, a), DEVICE, s_)
        m.alpha = FUS_ALPHA[a]
        hit = (per_query_ranks(score(m, tkeys, tacts, DEVICE), true_idx) == 1).astype(float)
        if s_ == SEEDS[0]:
            fus_models[a] = m
            test_hits[a] = pd.Series(hit).groupby([tq.clip_id.to_numpy(), tq.lang.to_numpy()]).mean()
        rows += [{"arm": a, "seed": s_, "lang": l, "R@1": hit[(tq.lang == l).to_numpy()].mean()} for l in LANGS]
tab = [{"arm": a, "lang": l, "test R@1": test_hits[a].xs(l, level=1).mean(),
        "pairwise acc": pairwise_acc(*nm_scores(fus_models[a], MAIN_TEXT, l, mcfg(False, a))[1:])}
       for a in FUSIONS for l in LANGS]
display(pd.DataFrame(tab).pivot(index="arm", columns="lang").round(3))
def oof_hits(d):  # per (clip, lang): mean top-1 hit over that clip's true queries
    t = d[d.kind == "true"]
    top = t.loc[t.groupby("query").score.idxmax()]
    return (top.candidate == top.clip_id).astype(float).groupby([top.clip_id, top.lang]).mean()
def fusion_boot(hits, tag):
    out = []
    for l in LANGS:
        clips = hits["mid"].xs(l, level=1).index
        st = {a: (lambda h: lambda i: h[i].mean())(hits[a].xs(l, level=1).loc[clips].to_numpy()) for a in FUSIONS}
        for a, b in (("mid", "late"), ("mid", "early"), ("early", "late")):
            d, lo, hi = bootstrap_diff(st[a], st[b], len(clips), BOOT, SEED)
            out.append({"set": tag, "lang": l, "pair": f"{a} - {b}", "R@1 diff": d, "95% lo": lo, "95% hi": hi,
                        "verdict": "beats" if lo > 0 else "worse" if hi < 0 else "not distinguishable"})
    return out
display(pd.DataFrame(fusion_boot(test_hits, f"test, {len(TEST_CLIPS)} clips")
                     + fusion_boot({a: oof_hits(fus_oof[a]) for a in FUSIONS}, f"out-of-fold, {len(mfolds)} clips")).round(3))
print("Seed spread of test R@1")
display(pd.DataFrame(rows).groupby(["arm", "lang"])["R@1"].agg(["mean", "std", "min", "max"]).unstack("lang").round(3))
'''),
    ("md", "## End to end: search the detector's acts on all 100 test videos\n\nFalse detections on normal videos "
           "are candidates too; missed acts cannot be found. A query succeeds when the top act is the right video "
           "and its onset is in the contest window (Δt = 5 s)."),
    ("code", '''\
dp = preds[DET]
dt_ = dp[(dp.split == "test") & dp.is_dump.astype(bool)]
cand = pd.DataFrame({"clip_id": dt_.index, "onset": dt_.onset.to_numpy(), "det_prob": dt_.score.to_numpy()})
gt = pd.DataFrame({"query": tq.key, "clip_id": tq.clip_id, "onset": tq.clip_id.map(onsets)})
e2e = {}
for e in TEXT_ENCODERS:
    acts = acts_for(list(cand.clip_id), dict(zip(cand.clip_id, cand.onset)), mcfg(PRE[e], ARM[e]))
    tops = []
    for r in tq.itertuples():
        tb, _ = search(texts[e][r.key], r.lang, final[e], cand, acts, THR[e], DEVICE, USE_DET[e])
        tops.append({"query": r.key, "clip_id": tb.clip_id.iloc[0] if len(tb) else np.nan,
                     "onset": tb.onset.iloc[0] if len(tb) else np.nan})
    e2e[e] = end_to_end_hits(pd.DataFrame(tops), gt)
print(len(cand), "detected acts on test videos")
display(pd.DataFrame({e: pd.Series(h).groupby(tq.lang.to_numpy()).mean() for e, h in e2e.items()}).round(3))
'''),
    ("md", "## Bootstrap over test clips\n\n95 % intervals for the main claims, with and without the two leaked "
           "test videos. `ok` is True when the whole interval is on the right side (above chance, or above 0 for a "
           "difference). When `MAIN_TEXT` does not use the mid fusion stage, its rows against the other encoders "
           "compare different architectures; the equal-conditions comparison is the fusion-stage section above."),
    ("code", '''\
ranks = {name: pd.Series(per_query_ranks(s, true_idx) == 1, index=tq.key) for name, s in scores.items()}
key_of = {(r.clip_id, r.lang): r.key for r in tq.itertuples()}
def r1_stat(name, l, clips):
    h = np.array([ranks[name][key_of[(c, l)]] for c in clips], float)
    return lambda i: h[i].mean()
def pw_stat(e, l, clips):
    ids, tr_, nr_ = NM[(e, l)]
    pos = {c: i for i, c in enumerate(ids)}
    v = np.array([np.mean(tr_[pos[c]] > nr_[pos[c]]) for c in clips])
    return lambda i: v[i].mean()
def boot_rows(clips, tag):
    rows, n, other = [], len(clips), [e for e in TEXT_ENCODERS if e != MAIN_TEXT]
    for l in LANGS:
        v, lo, hi = bootstrap_ci(r1_stat(MAIN_TEXT, l, clips), n, BOOT, SEED)
        rows.append({"set": tag, "lang": l, "test": f"{MAIN_TEXT} R@1 vs chance {1 / len(TEST_CLIPS):.2f}", "value": v, "lo": lo, "hi": hi, "ok": lo > 1 / len(TEST_CLIPS)})
        for b in [f"{MAIN_TEXT} zero-shot"] + other:
            v, lo, hi = bootstrap_diff(r1_stat(MAIN_TEXT, l, clips), r1_stat(b, l, clips), n, BOOT, SEED)
            rows.append({"set": tag, "lang": l, "test": f"R@1 {MAIN_TEXT} - {b}", "value": v, "lo": lo, "hi": hi, "ok": lo > 0})
        v, lo, hi = bootstrap_ci(pw_stat(MAIN_TEXT, l, clips), n, BOOT, SEED)
        rows.append({"set": tag, "lang": l, "test": "near-miss pairwise acc vs 0.5", "value": v, "lo": lo, "hi": hi, "ok": lo > 0.5})
    for l in ("fr", "aeb"):
        v, lo, hi = bootstrap_diff(r1_stat(MAIN_TEXT, l, clips), r1_stat(MAIN_TEXT, "en", clips), n, BOOT, SEED)
        rows.append({"set": tag, "lang": l, "test": f"R@1 {l} - en", "value": v, "lo": lo, "hi": hi, "ok": lo > 0})
    return rows
boot = pd.DataFrame(boot_rows(TEST_CLIPS, "all") + boot_rows([c for c in TEST_CLIPS if c not in LEAK], "without leak"))
display(boot.round(3))
'''),
    ("md", "## Search demo: one Derja complaint\n\nThe complaint's embedding comes from `extract_features.ipynb` "
           "(the same text encoder); `search` ranks the detector's acts on all test videos."),
    ("code", '''\
r = tq[tq.lang == "aeb"].iloc[0]
print(r.text)
acts = acts_for(list(cand.clip_id), dict(zip(cand.clip_id, cand.onset)), mcfg(PRE[MAIN_TEXT], ARM[MAIN_TEXT]))
tb, yes = search(texts[MAIN_TEXT][r.key], "aeb", final[MAIN_TEXT], cand, acts, THR[MAIN_TEXT], DEVICE, USE_DET[MAIN_TEXT])
print("true camera:", r.clip_id, "| true onset:", onsets[r.clip_id], "s")
display(tb.head(5).round(3))
print("answer:", "yes" if yes else "no, flag for a site visit")
'''),
    ("md", "## Seed spread (matching)\n\nEach final matcher is refitted with every seed in `SEEDS`, keeping the "
           "choices above. Where QVHighlights pretraining was kept, every seed starts from the same pretrained "
           "weights (pretrained once, at the first seed), so the spread measures the MIVIA fit only."),
    ("code", '''\
rows = []
for e in TEXT_ENCODERS:
    for s_ in SEEDS:
        m = final[e]
        if s_ != SEEDS[0]:
            m = fit_matcher(cfeats, onsets, texts[e], ctrain, list(mfolds.index), mcfg(PRE[e], ARM[e]), DEVICE, s_,
                            pretrained.get(e) if PRE[e] else None)
            m.alpha = ALPHA[e]
        sc = test_scores(m, e)[is_true]
        for l in LANGS:
            k = (tq.lang == l).to_numpy()
            rows.append({"model": e, "seed": s_, "lang": l, "R@1": ranking_metrics(sc[k], true_idx[k])["R@1"]})
display(pd.DataFrame(rows).groupby(["model", "lang"])["R@1"].agg(["mean", "std", "min", "max"]).unstack("lang").round(3))
'''),
    ("md", "## Export model bundle\n\nPackages the winning detector head(s), the winning matcher checkpoint, "
           "`matching_choices.json`, and a `manifest.json` describing the frozen Hugging Face backbones into "
           "`o2-model-bundle.zip` for standalone PyTorch inference."),
    ("code", '''\
EXPORT = WORK / "export"
if EXPORT.exists():
    shutil.rmtree(EXPORT)
EXPORT.mkdir(parents=True)
det_files = (["head_clip.pt", "head_videomae.pt", "cv_fusion_late.json"]
             if DET == "fusion_late" else [f"head_{DET}.pt", f"cv_{DET}.json"])
for f in det_files:
    shutil.copy(OUT / f, EXPORT / f)
shutil.copy(MATCH_OUT / f"matcher_{MAIN_TEXT}.pt", EXPORT / f"matcher_{MAIN_TEXT}.pt")
shutil.copy(WORK / "matching_choices.json", EXPORT / "matching_choices.json")
TEXT_REPOS = {**NLLB_ENCODERS, "mclip": MCLIP_REPO, "mclip_xlmr": MCLIP_XLMR_REPO}
repos_file = FEATURES / "text" / "text_repos.json"
if repos_file.exists():
    TEXT_REPOS.update(json.loads(repos_file.read_text()))
manifest = {
    "version": 1,
    "detector": {
        "arm": DET,
        "heads": ["head_clip.pt", "head_videomae.pt"] if DET == "fusion_late" else [f"head_{DET}.pt"],
        **({"fusion_late": json.loads((OUT / "cv_fusion_late.json").read_text())} if DET == "fusion_late" else {}),
    },
    "matcher": {
        "encoder": MAIN_TEXT,
        "file": f"matcher_{MAIN_TEXT}.pt",
        "text_repo": TEXT_REPOS.get(MAIN_TEXT, ""),
    },
    "backbones": {"clip": CLIP_REPO, "videomae": VIDEOMAE_REPO},
}
(EXPORT / "manifest.json").write_text(json.dumps(manifest, indent=2))
shutil.make_archive(str(WORK / "o2-model-bundle"), "zip", EXPORT)
print("exported bundle:", WORK / "o2-model-bundle.zip", "| files:", sorted(p.name for p in EXPORT.iterdir()))
'''),
    ("md", "## Checks\n\nNo test clip was used in training, folds cover exactly the training videos, and every "
           "output has the expected size."),
    ("code", '''\
assert set(folds.index) == set(train.clip_id) and not set(folds.index) & set(test.clip_id)
assert not set(TEST_CLIPS) & set(mfolds.index)
assert set(pd.read_csv(OUT / "scene_groups.csv").clip_id) == set(train.clip_id)
for a in DET_ARMS:  # every arm, fusion_late included, can serve as DET downstream
    assert len(pd.read_csv(OUT / f"predictions_{a}.csv")) == len(labels)
    assert set(test_curves[a]) == set(test.clip_id) and "tau" in choice[a]
assert set(pd.DataFrame(rank_rows).lang) == set(LANGS) and set(pd.DataFrame(nm_rows).lang) == set(LANGS)
assert json.loads((WORK / "matching_choices.json").read_text()) == json.loads(json.dumps(CHOICES))
assert all((MATCH_OUT / f"matcher_{e}.pt").exists() for e in TEXT_ENCODERS)
assert (EXPORT / "manifest.json").exists() and (WORK / "o2-model-bundle.zip").exists()
assert all(set(THR[e]) == set(LANGS) for e in TEXT_ENCODERS) and MAIN_TEXT in TEXT_ENCODERS
assert ARM[MAIN_TEXT] in FUSIONS and all(ARM[e] == "mid" for e in TEXT_ENCODERS if e != MAIN_TEXT)
print("all checks passed")
'''),
]

ROOT = HERE.parent
# Dependency order: each module only uses names defined in the ones before it (and DATA from the config cell).
CODE_FILES = ["complaints/labels.py", "detection/sampling.py", "detection/metrics.py", "detection/targets.py",
              "detection/head.py", "detection/backbones.py", "detection/scenes.py", "detection/train.py",
              "matching/data.py", "matching/model.py", "matching/text.py", "matching/metrics.py", "matching/train.py"]
PROJECT = {"paths", "complaints", "detection", "matching"}


def module_cell(f):
    """A module's source without its imports of other project modules: in the notebook they share one namespace."""
    text = (ROOT / f).read_text(encoding="utf-8")
    drop = {i for n in ast.parse(text).body if isinstance(n, ast.ImportFrom) and n.module.split(".")[0] in PROJECT
            for i in range(n.lineno - 1, n.end_lineno)}
    return "".join(l for i, l in enumerate(text.splitlines(keepends=True)) if i not in drop)


def code_cells():
    return [("md", "## Functions\n\nEverything the rest of the notebook calls: labels, frame sampling, backbones, "
                   "detection metrics, scenes and the temporal head, then the complaint matcher."),
            *(("code", module_cell(f)) for f in CODE_FILES)]


def with_code(cells):
    i = next(i for i, (kind, _) in enumerate(cells) if kind == "code") + 1  # right after the config cell
    return cells[:i] + code_cells() + cells[i:]


NOTEBOOKS = {"extract_features.ipynb": lambda: with_code(EXTRACT_CELLS), "train.ipynb": lambda: with_code(TRAIN_CELLS)}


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
