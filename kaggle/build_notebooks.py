"""Writes the two Kaggle notebooks from the cell lists below. Logic lives in detection/ and matching/; each notebook
carries a copy of those modules as %%writefile cells, so Kaggle needs no code dataset. Run
`python kaggle/build_notebooks.py` after editing a cell list or a module; `--force` overwrites a notebook that already
holds outputs (a saved Kaggle run)."""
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
    """The env var if set, else the attached dataset holding `marker` (Kaggle's mount paths change between versions)."""
    if os.environ.get(env):
        return Path(os.environ[env])
    hit = next(INPUT.glob(f"**/{marker}"), None)
    return hit.parent if hit else INPUT / name
os.environ.setdefault("O2_DATA", str(find_input("O2_DATA", "MIVIA-IWDD-500", "o2-data")))  # MIVIA-IWDD-500/, complaints/, annotations/, features/QVHighlight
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

TRAIN_CONFIG = COMMON_CONFIG + '''\
FEATURES = find_input("O2_FEATURES", "extract_stats.csv", "o2-features")  # output of extract_features.ipynb
PREV = find_input("O2_PREV", "cv_videomae.json", "o2-detection")         # a previous run's detection/ folder
RETRAIN_DETECTION = os.environ.get("O2_RETRAIN") == "1" or not PREV.exists()  # False reuses PREV
SCENE_THR = 0.90          # set by eye from the closest-pairs sheet below
BACKBONES = ["clip", "videomae"]
DET = "videomae"          # the detector whose acts the matcher searches
POS_LENS = [2.0, 4.0, 6.0]
HEAD_EPOCHS = 40
TEXT_ENCODERS = ["mclip", "nllb_clip"]   # add "mclip_xlmr" if it was extracted
MAIN_TEXT = "mclip"
QVH_PRETRAIN = [False, True]
MATCH_EPOCHS, QVH_EPOCHS = 60, 10
FOLDS, BOOT = 5, 2000
LEAK = ["vid0359", "vid0395"]
if SMOKE:
    POS_LENS, HEAD_EPOCHS, QVH_PRETRAIN, MATCH_EPOCHS, FOLDS, BOOT = [4.0], 2, [False], 2, 2, 50
'''

TRAIN_CELLS = [
    ("md", "# O2 detection and complaint matching\n\nPart 1 detects dumping acts and their onset in every MIVIA "
           "video. Part 2 matches citizen complaints (en, fr, Derja) to detected acts. Every choice is made by "
           "5-fold scene-grouped cross-validation on the 400 training videos; the test split is scored once."),
    ("code", TRAIN_CONFIG),
    ("md", "# Part 1: detection\n\n`vid0340` and `vid0358` stay in detection training (the official split is "
           "kept), although the complaint dataset dropped them: they show the same events as test `vid0359` and "
           "`vid0395`. Test results are also shown without those two test videos."),
    ("code", '''\
import json, shutil
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import Image
from sklearn.metrics import balanced_accuracy_score
from paths import DATA
from complaints.labels import load_labels
from detection.metrics import bootstrap_ci, bootstrap_diff, chance_corrected, median_reference, random_reference, score_detections
from detection.sampling import load_features, step_times
from detection.scenes import closest_pairs, cross_split_pairs, make_folds, pair_sheet, scene_groups, video_embedding
from detection.train import HeadConfig, cross_validate, fit_head, load_head, predict_curves, predictions_table, save_head, tune_tau_shift
labels = load_labels()
train, test = labels[labels.split == "train"], labels[labels.split == "test"]
feats = {bb: {c: load_features(FEATURES / "mivia" / bb, c) for c in labels.clip_id} for bb in BACKBONES}
for bb in BACKBONES:
    bad = [c for c, d in zip(labels.clip_id, labels.duration) if abs(len(feats[bb][c]) - len(step_times(d))) > 1]
    assert not bad, (bb, bad[:5])
OUT = WORK / "detection"
OUT.mkdir(parents=True, exist_ok=True)
print(len(train), "train /", len(test), "test videos")
'''),
    ("md", "## Scenes and folds\n\nClips of one camera or event must not sit in different folds. Scenes are "
           "clusters of CLIP video embeddings; check the closest pairs below and set `SCENE_THR` so that pairs "
           "from one scene are above it."),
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
folds = make_folds(train, groups, k=FOLDS, seed=SEED)
display(pd.crosstab(folds, train.set_index("clip_id").loc[folds.index, "event_type"]))
'''),
    ("md", "## Train the heads (cross-validated choices, then one fit on all 400)"),
    ("code", '''\
test_curves, choice = {}, {}
for bb in BACKBONES:
    if RETRAIN_DETECTION:
        best = None
        for pl in POS_LENS:
            cfg = HeadConfig(epochs=HEAD_EPOCHS, pos_len=pl)
            oof = cross_validate(feats[bb], train, folds, cfg, DEVICE, SEED)
            tau, shift, f1 = tune_tau_shift(oof, train)
            print(f"{bb}: pos_len {pl}  OOF F1 {f1:.3f}  tau {tau}  shift {shift}")
            if best is None or f1 > best[0]:
                best = (f1, pl, cfg, oof, tau, shift)
        f1, pl, cfg, oof, tau, shift = best
        model = fit_head(feats[bb], train, cfg, DEVICE, SEED)
        save_head(OUT / f"head_{bb}.pt", model, cfg, tau, shift, feats[bb][train.clip_id.iloc[0]].shape[1])
        (OUT / f"cv_{bb}.json").write_text(json.dumps({"pos_len": pl, "oof_f1": f1, "tau": tau, "shift": shift}))
        tc = predict_curves(model, feats[bb], list(test.clip_id), DEVICE)
        pd.concat([predictions_table(oof, labels, tau, shift), predictions_table(tc, labels, tau, shift)]
                  ).to_csv(OUT / f"predictions_{bb}.csv", index=False)
    else:
        for f in (f"head_{bb}.pt", f"cv_{bb}.json", f"predictions_{bb}.csv"):
            shutil.copy(PREV / f, OUT / f)
        model, cfg, tau, shift = load_head(OUT / f"head_{bb}.pt", DEVICE)
        tc = predict_curves(model, feats[bb], list(test.clip_id), DEVICE)
    test_curves[bb], choice[bb] = tc, json.loads((OUT / f"cv_{bb}.json").read_text())
display(pd.DataFrame(choice).T)
preds = {bb: pd.read_csv(OUT / f"predictions_{bb}.csv").set_index("clip_id") for bb in BACKBONES}
'''),
    ("md", "## Test results (contest protocol)\n\nA detection p counts if g − Δt ≤ p ≤ g + 10 s. F1_corr is F1 "
           "corrected for chance against the random reference (0 = chance)."),
    ("code", '''\
T = test.set_index("clip_id")
def contest_frame(p):
    return pd.DataFrame({"label": T.label, "onset": T.onset, "is_dump": p.loc[T.index, "is_dump"].astype(bool),
                         "pred_onset": p.loc[T.index, "onset"]})
models = {f"head_{bb}": contest_frame(preds[bb]) for bb in BACKBONES}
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
        for bb in BACKBONES:
            m = score_detections(models[f"head_{bb}"].loc[keep], 5.0)
            rows.append({"subset": name, "model": bb, "videos": len(keep), "f1": m["f1"], "recall": m["recall"], "D": m["D"]})
print("Breakdown at dt = 5 s (static/dynamic subsets include all normal videos)")
display(pd.DataFrame(rows).round(3))
print("Extraction speed and peak GPU memory (Kaggle GPU)")
display(pd.read_csv(FEATURES / "extract_stats.csv").groupby("backbone")[["fps_processed", "peak_mem_mb"]].agg(["mean", "max"]).round(1))
'''),
    ("md", "## Is the difference real? Paired bootstrap over test videos (F1 at Δt = 5 s)"),
    ("code", '''\
Tr = T.reset_index()
def f1_stat(df):
    arr = df.reset_index(drop=True)
    return lambda i: score_detections(arr.iloc[i], 5.0)["f1"]
stats = {name: f1_stat(df) for name, df in models.items()}
stats["random"] = lambda i: random_reference(Tr.iloc[i], 5.0, n_draws=100, seed=SEED)["f1"]
rows = []
for a, b in [("head_videomae", "head_clip"), ("head_videomae", "always_median"), ("head_videomae", "random"),
             ("head_clip", "always_median"), ("head_clip", "random")]:
    d, lo, hi = bootstrap_diff(stats[a], stats[b], len(Tr), n=BOOT, seed=SEED)
    rows.append({"model": a, "vs": b, "F1 diff": d, "95% lo": lo, "95% hi": hi,
                 "verdict": "beats" if lo > 0 else "worse" if hi < 0 else "not distinguishable"})
display(pd.DataFrame(rows).round(3))
'''),
    ("md", "## Example score curves (main model)"),
    ("code", '''\
p, tau = preds[DET], choice[DET]["tau"]
picks = ([(c, "hit") for c in T.index if T.label[c] and p.is_dump[c]][:2]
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
    ("md", "# Part 2: complaint matching\n\nAn act is the CLIP steps from onset − 2 s to onset + 8 s. The fusion "
           "model is trained on the 198 train dumping clips with complaints, on the same scene-grouped folds."),
    ("code", '''\
from matching.data import act_window, load_complaints, near_miss_keys, pool_steps, qvh_pairs
from matching.metrics import end_to_end_hits, pairwise_acc, per_query_ranks, ranking_metrics, tune_threshold
from matching.model import zero_shot_scores
from matching.text import load_text
from matching.train import MatchConfig, cross_validate_matcher, fit_matcher, pretrain_qvh, score, search
comp = load_complaints(DATA / "complaints" / "complaints.jsonl")
ctrain, ctest = comp[comp.split == "train"], comp[comp.split == "test"]
cfeats, onsets = feats["clip"], dict(zip(labels.clip_id, labels.onset))
texts = {e: load_text(FEATURES / "text" / f"text_{e}.npz") for e in TEXT_ENCODERS}
QVH_TEXT = {"mclip": "text_qvh_mclip", "nllb_clip": "text_qvh_clip"}
TEST_CLIPS = sorted(set(ctest.clip_id))
assert not set(TEST_CLIPS) & set(ctrain.clip_id)
mfolds = folds[folds.index.isin(ctrain.clip_id)]
nmk = near_miss_keys(comp)
LANGS = ["en", "fr", "aeb"]
def sig(x):
    return 1 / (1 + np.exp(-np.asarray(x)))
def mcfg(pre):
    return MatchConfig(epochs=MATCH_EPOCHS, pool=4, pretrain_epochs=QVH_EPOCHS if pre else 0)  # 2 s acts in both arms, like QVH
def acts_for(clips, ons, cfg):
    return [pool_steps(a, cfg.pool) if cfg.pool > 1 else a for a in (act_window(cfeats[c], ons[c]) for c in clips)]
print(len(mfolds), "train clips with complaints;", len(TEST_CLIPS), "test clips")
'''),
    ("md", "## Cross-validation: encoder, QVHighlights pretraining, zero-shot reference"),
    ("code", '''\
def r1_by_lang(d, col="score"):
    t = d[d.kind == "true"]
    top = t.loc[t.groupby("query")[col].idxmax()]
    return (top.candidate == top.clip_id).groupby(top.lang).mean()
pretrained, oofs, cv = {}, {}, {}
if True in QVH_PRETRAIN:
    qvh = qvh_pairs(DATA / "annotations/moment_detr/data/highlight_train_release.jsonl", DATA / "features/QVHighlight/clip")
for e in TEXT_ENCODERS:
    for pre in QVH_PRETRAIN:
        if pre and e not in QVH_TEXT:
            continue
        cfg = mcfg(pre)
        if pre:
            pretrained[e] = pretrain_qvh(qvh, load_text(FEATURES / "text" / f"{QVH_TEXT[e]}.npz"), cfg, DEVICE, SEED)
        oofs[(e, pre)] = cross_validate_matcher(cfeats, onsets, texts[e], ctrain, mfolds, cfg, DEVICE, SEED,
                                                (lambda e=e: pretrained[e]) if pre else None)
        cv[(e, "qvh" if pre else "mivia only")] = r1_by_lang(oofs[(e, pre)])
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
print("QVHighlights pretraining kept:", PRE)
'''),
    ("md", "## Search score and per-language yes/no thresholds\n\nSearch score = match probability, or match × "
           "detection probability; cross-validation keeps the better one. Near-miss complaints should get \"no\"."),
    ("code", '''\
det_oof = preds[DET]["score"]
def with_p(d, use_det):
    p = sig(d.score)
    return d.assign(p=p * d.candidate.map(det_oof).to_numpy() if use_det else p)
def evaluate(d):
    own = d[d.candidate == d.clip_id]
    thr = {l: tune_threshold(g[g.kind == "true"].p.to_numpy(), g[g.kind != "true"].p.to_numpy()) for l, g in own.groupby("lang")}
    yes = own.p >= own.lang.map(thr)
    return r1_by_lang(d, "p").mean(), balanced_accuracy_score(own.kind == "true", yes), thr
USE_DET, THR, rows = {}, {}, []
for e in TEXT_ENCODERS:
    res = {u: evaluate(with_p(oofs[(e, PRE[e])], u)) for u in (False, True)}
    for u, (r1, ba, _) in res.items():
        rows.append({"encoder": e, "score": "match x detection" if u else "match", "OOF R@1": r1, "near-miss bal. acc": ba})
    USE_DET[e] = res[True][0] + res[True][1] > res[False][0] + res[False][1]
    THR[e] = res[USE_DET[e]][2]
display(pd.DataFrame(rows).round(3))
print("Kept:", {e: "match x detection" if u else "match" for e, u in USE_DET.items()})
display(pd.DataFrame(THR).round(3))
'''),
    ("md", "## Final matchers (all 198 train clips), then the test scores"),
    ("code", '''\
final = {e: fit_matcher(cfeats, onsets, texts[e], ctrain, list(mfolds.index), mcfg(PRE[e]), DEVICE, SEED,
                        pretrained.get(e) if PRE[e] else None) for e in TEXT_ENCODERS}
CHOICES = {e: {"qvh": bool(PRE[e]), "use_det": bool(USE_DET[e]), "thresholds": THR[e]} for e in TEXT_ENCODERS}
(WORK / "matching_choices.json").write_text(json.dumps(CHOICES, indent=1))  # fixed before any test cell runs
tq = ctest[ctest.kind == "true"].reset_index(drop=True)
true_idx = tq.clip_id.map({c: i for i, c in enumerate(TEST_CLIPS)}).to_numpy()
det_test = preds[DET]["score"]
scores = {}
for e in TEXT_ENCODERS:
    tx = np.stack([texts[e][k] for k in tq.key])
    p = sig(score(final[e], tx, acts_for(TEST_CLIPS, onsets, mcfg(PRE[e])), DEVICE))
    scores[e] = p * det_test.loc[TEST_CLIPS].to_numpy()[None] if USE_DET[e] else p
    scores[f"{e} zero-shot"] = zero_shot_scores(tx, [act_window(cfeats[c], onsets[c]) for c in TEST_CLIPS])
rank_rows = [{"model": name, "lang": l, **ranking_metrics(s[(tq.lang == l).to_numpy()], true_idx[(tq.lang == l).to_numpy()])}
             for name, s in scores.items() for l in LANGS]
print(f"Ranking {len(TEST_CLIPS)} test clips at their true onsets; chance R@1 = {1 / len(TEST_CLIPS):.3f}")
display(pd.DataFrame(rank_rows).pivot(index="model", columns="lang").round(3))
'''),
    ("md", "## Near-miss complaints (one detail wrong)"),
    ("code", '''\
NM, nm_rows = {}, []
for e in TEXT_ENCODERS:
    for l in LANGS:
        q = tq[tq.lang == l]
        tr_, nr_ = [], []
        for r in q.itertuples():
            ks = [r.key] + nmk[(r.clip_id, l)][:2]
            s = sig(score(final[e], np.stack([texts[e][k] for k in ks]), acts_for([r.clip_id], onsets, mcfg(PRE[e])), DEVICE)[:, 0])
            s = s * det_test[r.clip_id] if USE_DET[e] else s
            tr_.append(s[0]); nr_.append(s[1:3])
        tr_, nr_ = np.array(tr_), np.array(nr_)
        NM[(e, l)] = (q.clip_id.to_numpy(), tr_, nr_)
        nm_rows.append({"model": e, "lang": l, "pairwise acc": pairwise_acc(tr_, nr_),
                        "yes on true": np.mean(tr_ >= THR[e][l]), "no on near-miss": np.mean(nr_ < THR[e][l])})
display(pd.DataFrame(nm_rows).round(3))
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
    acts = acts_for(list(cand.clip_id), dict(zip(cand.clip_id, cand.onset)), mcfg(PRE[e]))
    tops = []
    for r in tq.itertuples():
        tb, _ = search(texts[e][r.key], r.lang, final[e], cand, acts, THR[e], DEVICE, USE_DET[e])
        tops.append({"query": r.key, "clip_id": tb.clip_id.iloc[0] if len(tb) else np.nan,
                     "onset": tb.onset.iloc[0] if len(tb) else np.nan})
    e2e[e] = end_to_end_hits(pd.DataFrame(tops), gt)
print(len(cand), "detected acts on test videos")
display(pd.DataFrame({e: pd.Series(h).groupby(tq.lang.to_numpy()).mean() for e, h in e2e.items()}).round(3))
'''),
    ("md", "## Bootstrap over test clips (95 % intervals)"),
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
acts = acts_for(list(cand.clip_id), dict(zip(cand.clip_id, cand.onset)), mcfg(PRE[MAIN_TEXT]))
tb, yes = search(texts[MAIN_TEXT][r.key], "aeb", final[MAIN_TEXT], cand, acts, THR[MAIN_TEXT], DEVICE, USE_DET[MAIN_TEXT])
print("true camera:", r.clip_id, "| true onset:", onsets[r.clip_id], "s")
display(tb.head(5).round(3))
print("answer:", "yes" if yes else "no, flag for a site visit")
'''),
    ("md", "## Checks"),
    ("code", '''\
assert set(folds.index) == set(train.clip_id) and not set(folds.index) & set(test.clip_id)
assert not set(TEST_CLIPS) & set(mfolds.index)
assert set(pd.read_csv(OUT / "scene_groups.csv").clip_id) == set(train.clip_id)
for bb in BACKBONES:
    assert len(pd.read_csv(OUT / f"predictions_{bb}.csv")) == len(labels)
assert set(pd.DataFrame(rank_rows).lang) == set(LANGS) and set(pd.DataFrame(nm_rows).lang) == set(LANGS)
assert json.loads((WORK / "matching_choices.json").read_text()) == json.loads(json.dumps(CHOICES))
assert all(set(THR[e]) == set(LANGS) for e in TEXT_ENCODERS)
print("all checks passed")
'''),
]

ROOT = HERE.parent
CODE_FILES = ["paths.py", "complaints/__init__.py", "complaints/labels.py",
              *(p.relative_to(ROOT).as_posix() for d in ("detection", "matching") for p in sorted((ROOT / d).glob("*.py")))]


def code_cells():
    """The modules the notebooks import, written into WORK/o2_code by %%writefile cells (read fresh at build time)."""
    return [("md", "## Code\n\nThese cells write the project's modules into the working folder. They are copied from "
                   "the repo by `kaggle/build_notebooks.py`: edit the repo and rebuild, not these cells."),
            ("code", '''\
CODE_DIR = (WORK / "o2_code").as_posix()
for d in ("complaints", "detection", "matching"):
    Path(CODE_DIR, d).mkdir(parents=True, exist_ok=True)
    Path(CODE_DIR, d, "__init__.py").touch()  # empty files: %%writefile refuses an empty cell
'''),
            *(("code", f'%%writefile "{{CODE_DIR}}/{f}"\n' + text) for f in CODE_FILES
              if (text := (ROOT / f).read_text(encoding="utf-8"))),
            ("code", "import importlib\nsys.path.insert(0, CODE_DIR)\nimportlib.invalidate_caches()\n")]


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
