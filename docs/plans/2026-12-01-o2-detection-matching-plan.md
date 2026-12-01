# O2 detection and complaint matching: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A dumping detector (score, yes/no, onset per MIVIA video) and a complaint matcher (ranked acts, yes/no, camera and onset per complaint), trained and reported in two Kaggle notebooks the user runs by hand.

**Architecture:** Two tested packages, `detection/` and `matching/`, hold all logic as plain functions and small torch modules. `kaggle/build_notebooks.py` writes two thin notebooks that call them: `extract_features.ipynb` (videos and texts → `.npz` features) and `train.ipynb` (part 1 detection, part 2 matching, report, `## Checks`). Paths come from environment variables set in each notebook's first cell, so the same notebook runs on Kaggle and, in smoke mode, under pytest.

**Tech Stack:** Python, PyTorch, transformers (5.x locally, 4.x or 5.x on Kaggle), sentence-transformers, OpenCV, scikit-learn, pandas, nbformat/nbclient, pytest.

**Spec:** `docs/plans/2026-12-01-o2-detection-matching-design.md`

## Global Constraints

- Nothing is tuned on the test split: every threshold, window, epoch count and backbone choice comes from the 5-fold scene-grouped cross-validation on the 400 training videos. The test split is scored once per final model.
- Labels come only from `complaints.labels.load_labels()` (it applies `labels_fixes.json`). `label` is a bool, `event_type` is one of `normal`, `static dumping`, `dynamic dumping`.
- Time steps are 0.5 s on the video's own timeline: step k is at t = k × 0.5 s.
- Feature files: `<features>/mivia/<backbone>/<clip_id>.npz`, key `features`, shape (steps, dim), float16. Backbones: `clip` (512-d, `openai/clip-vit-base-patch32` projected image embedding, one frame per step) and `videomae` (768-d, `MCG-NJU/videomae-base-finetuned-kinetics`, 16 frames every 4th frame centred on the step, 224×224, mean of the last hidden layer's tokens).
- VideoMAE loads with the `q_bias`/`v_bias` remap and `strict=True`; a missing or unexpected weight is an error.
- Contest scoring: TP if g − Δt ≤ p ≤ g + 10 s; Δt = 5 s headline, 3 s also reported. A dumping video detected outside the window counts as FP and FN. D = mean |p − g| over TPs, D_norm = max(0, 1 − D/10). F1_corr = (F1 − F1_noskill)/(1 − F1_noskill).
- Test results are also reported without the leaked test clips `vid0359` and `vid0395`. `vid0340` and `vid0358` stay in detection training.
- Every test comparison gets a paired 95 % bootstrap interval over test videos (detection) or test clips (matching); "beats" means the interval of the difference is above 0.
- Matching numbers are always shown per language (`en`, `fr`, `aeb`); never only averaged.
- Text features: `<features>/text/text_<encoder>.npz` with arrays `keys` (str) and `emb` (N, 512) float16. Encoders: `mclip` (`sentence-transformers/clip-ViT-B-32-multilingual-v1`), `nllb_clip` (NLLB `facebook/nllb-200-distilled-600M` to English, then the `openai/clip-vit-base-patch32` text tower), optional `mclip_xlmr` (`M-CLIP/XLM-Roberta-Large-Vit-B-32`). NLLB codes: `fr` → `fra_Latn`, `aeb` → `aeb_Arab`, target `eng_Latn`; `en` is not translated.
- Text key: `f"{clip_id}|{kind}|{phrasing}|{lang}"`, with `phrasing` written as an int and 0 for near-misses (their `phrasing` is NaN).
- Outputs (features, models, predictions) live under `DATA/`, never in the repo. Predictions: `DATA/detection/predictions_<backbone>.csv` with `clip_id, split, score, is_dump, onset` for all 500 videos (train rows are out-of-fold).
- Model sizes: detection head and fusion model each under 1 M parameters.
- Commits follow Conventional Commits (`type(scope): imperative lowercase description`, ≤ 72 chars, no final period). No co-author or tool attribution lines.

## Review Focus

1. **Kaggle has transformers 4.x.** There `VideoMAESelfAttention` owns `q_bias`/`v_bias` parameters, so remapping them would break the strict load. Expected: the remap runs only when the model's own state dict has no `q_bias` keys, and the load is strict either way. The test is in Task 3.
2. **A video decodes fewer frames than `CAP_PROP_FRAME_COUNT` says.** Expected: `read_frames` returns the last decoded frame for indices past the real end, never a short list or a crash. The test is in Task 2.
3. **The onset is at or past the end of the video, or the video is short** (the shortest is 2.9 s). Expected: `step_targets` still returns arrays of length `n_steps`, `act_window` always returns at least one step, and `decide` never returns a negative onset. The tests are in Tasks 5, 6 and 7.
4. **A Kaggle session ends mid-extraction** (12 h limit). Expected: rerunning skips clips that already have a complete `.npz`, and never keeps a half-written file. The test is in Task 3.
5. **One language's scores sit on a different scale, or a CV fold has no negatives for a language.** Expected: `tune_threshold` returns a finite threshold when one side is empty or all scores tie. The test is in Task 9.

---

## File map

| File | Responsibility |
|---|---|
| `detection/metrics.py` | Contest scoring, references, bootstrap |
| `detection/sampling.py` | Step times, frame indices, frame decoding, feature `.npz` I/O |
| `detection/backbones.py` | Model loading (with the VideoMAE remap), per-video extraction, resumable extraction loop |
| `detection/scenes.py` | Video embeddings, closest pairs, scene groups, folds, pair contact sheet |
| `detection/targets.py` | Step targets from one onset |
| `detection/head.py` | `TemporalHead` and its loss |
| `detection/train.py` | Fit, predict, decide, tune, cross-validate, predictions table, save/load |
| `matching/data.py` | Act windows, step pooling, complaint and QVHighlights pairs |
| `matching/text.py` | Text keys, text encoding, NLLB translation |
| `matching/model.py` | `FusionScorer`, losses, zero-shot scores |
| `matching/metrics.py` | Ranking metrics, pairwise accuracy, thresholds, end-to-end hits |
| `matching/train.py` | Fit, QVH pretraining, scoring, cross-validation, `search` |
| `kaggle/build_notebooks.py` | Writes both notebooks from cell lists |
| `kaggle/extract_features.ipynb`, `kaggle/train.ipynb` | Generated; the user runs them on Kaggle and saves them back with outputs |
| `tests/test_det_*.py`, `tests/test_match_*.py`, `tests/test_kaggle_notebooks.py` | Tests |

Kaggle inputs the user uploads (named in the notebooks' config cell):
- `o2-data`: the folder layout of `DATA` with `MIVIA-IWDD-500/` (videos, labels, `labels_fixes.json`), `complaints/complaints.jsonl`, `annotations/moment_detr/data/highlight_{train,val}_release.jsonl` and `features/QVHighlight/clip/`.
- `o2-code`: a zip of this repo.
- `o2-features`: the output zip of `extract_features.ipynb` (attached to `train.ipynb` only).

---

### Task 1: Contest scoring and references

**Files:**
- Create: `detection/__init__.py` (empty), `detection/metrics.py`
- Test: `tests/test_det_metrics.py`
- Commit as well: `docs/plans/2026-12-01-o2-detection-matching-design.md`, `docs/plans/2026-12-01-o2-detection-matching-plan.md`

**Interfaces:**
- Produces:
  - `score_detections(df: pd.DataFrame, dt: float = 5.0, after: float = 10.0) -> dict`, computed with numpy arrays (no row loops), since bootstrap closures call it thousands of times. `df` has columns `label` (bool), `onset` (float, NaN for normal), `is_dump` (bool), `pred_onset` (float). Returns keys `tp, fp, fn, precision, recall, f1, D, D_norm`. With no TP: `D` is NaN and `D_norm` is 0.0. Precision, recall and F1 are 0.0 when undefined.
  - `chance_corrected(f1: float, f1_noskill: float) -> float`
  - `random_reference(labels: pd.DataFrame, dt: float = 5.0, n_draws: int = 1000, seed: int = 0) -> dict`. `labels` needs `label, onset, duration`. Each draw: `is_dump` by coin flip and `pred_onset` uniform in [0, duration]. Returns the mean of each `score_detections` key over the draws (`D` by `nanmean`). Inside bootstrap closures the notebook passes `n_draws=100`.
  - `median_reference(labels: pd.DataFrame, median_onset: float) -> pd.DataFrame`: `labels` plus `is_dump=True` and `pred_onset=min(median_onset, duration)`.
  - `bootstrap_ci(stat: Callable[[np.ndarray], float], n_units: int, n: int = 2000, seed: int = 0) -> tuple[float, float, float]`: (value on all units, 2.5 % quantile, 97.5 % quantile). `stat` receives an index array resampled with replacement.
  - `bootstrap_diff(stat_a, stat_b, n_units, n=2000, seed=0) -> tuple[float, float, float]`: `bootstrap_ci` of `stat_a(idx) - stat_b(idx)`, with the same indices for both (paired).
- Balanced accuracy uses `sklearn.metrics.balanced_accuracy_score` directly; no wrapper.

- [ ] **Step 1: Commit the approved design and this plan**

```bash
git add docs/plans/2026-12-01-o2-detection-matching-design.md docs/plans/2026-12-01-o2-detection-matching-plan.md
git commit -m "docs(plans): add detection and matching design and plan"
```

- [ ] **Step 2: Write the failing tests**

Use the five hand-worked videos: A dumping g=10 p=12; B dumping g=10 p=6; C dumping g=20 no detection; D normal p=3; E normal no detection.

```python
def test_contest_dt5():
    m = score_detections(FIVE, dt=5)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 1, 1)
    assert m["precision"] == m["recall"] == m["f1"] == pytest.approx(2 / 3)
    assert m["D"] == pytest.approx(3.0) and m["D_norm"] == pytest.approx(0.7)

def test_contest_dt3_outside_window_is_fp_and_fn():
    m = score_detections(FIVE, dt=3)
    assert (m["tp"], m["fp"], m["fn"]) == (1, 2, 2)
    assert m["f1"] == pytest.approx(1 / 3)
    assert m["D"] == pytest.approx(2.0) and m["D_norm"] == pytest.approx(0.8)

@pytest.mark.parametrize("p,tp", [(5.0, 1), (4.5, 0), (20.0, 1), (20.5, 0)])
def test_window_edges(p, tp):  # one dumping video, g = 10, dt = 5
    assert score_detections(one(g=10, p=p), dt=5)["tp"] == tp

def test_no_tp():
    m = score_detections(one(g=10, p=None), dt=5)
    assert m["f1"] == 0.0 and np.isnan(m["D"]) and m["D_norm"] == 0.0

@pytest.mark.parametrize("f1,ns,want", [(0.5, 0.5, 0.0), (1.0, 0.4, 1.0), (0.4, 0.5, -0.2)])
def test_chance_corrected(f1, ns, want):
    assert chance_corrected(f1, ns) == pytest.approx(want)

def test_random_reference_reproducible_and_weak():
    a, b = random_reference(TOY200, seed=1), random_reference(TOY200, seed=1)
    assert a == b and 0.0 < a["f1"] < 0.5

def test_median_reference_clips_to_duration():
    out = median_reference(pd.DataFrame({"label": [True], "onset": [1.0], "duration": [3.0]}), 8.0)
    assert out.is_dump.all() and out.pred_onset.iloc[0] == 3.0

def test_bootstrap_identical_is_zero():
    s = lambda i: float(np.mean(X[i]))
    assert bootstrap_diff(s, s, len(X)) == (0.0, 0.0, 0.0)

def test_bootstrap_clear_gap_above_zero():
    d, lo, hi = bootstrap_diff(lambda i: 1.0 + 0 * len(i), lambda i: float(np.mean(X[i])), len(X))
    assert lo > 0
```

`FIVE`, `one(g, p)`, `TOY200` (100 dumping with onset 5 s in 20 s videos, 100 normal) and `X = np.random.default_rng(0).random(50)` are module-level helpers in the test file.

- [ ] **Step 3: Run tests to verify they fail**

Run: `python -m pytest tests/test_det_metrics.py -q`
Expected: FAIL with `ModuleNotFoundError: No module named 'detection.metrics'`

- [ ] **Step 4: Implement the functions listed under Interfaces in `detection/metrics.py`**

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_det_metrics.py -q`
Expected: all pass

- [ ] **Step 6: Commit**

```bash
git add detection/__init__.py detection/metrics.py tests/test_det_metrics.py
git commit -m "feat(detection): add contest scoring, references and bootstrap"
```

---

### Task 2: Step times, frame sampling and feature files

**Files:**
- Create: `detection/sampling.py`
- Test: `tests/test_det_sampling.py`

**Interfaces:**
- Produces:
  - `STEP = 0.5`
  - `step_times(duration: float, step: float = STEP) -> np.ndarray`: `k * step` for k in `range(max(1, ceil(duration / step)))`.
  - `clip_frame_indices(t: float, fps: float, n_frames: int, n: int = 16, stride: int = 4) -> np.ndarray[int]`: centre `round(t * fps)`, indices `centre + (arange(n) - n // 2) * stride`, clipped to `[0, n_frames - 1]`.
  - `video_meta(path) -> tuple[float, int, float]`: (fps, frame count, duration) from OpenCV.
  - `read_frames(path, indices) -> list[np.ndarray]`: RGB uint8 frames in the order of `indices` (repeats allowed), decoded sequentially once up to `max(indices)`. An index past the last decodable frame gets the last decoded frame. A file that does not open or decodes no frame raises `ValueError` naming the clip (`Path(path).stem`).
  - `save_features(path, feats: np.ndarray) -> None`: `np.savez_compressed(path, features=feats.astype(np.float16))`, creating parent folders.
  - `load_features(feat_dir, clip_id) -> np.ndarray`: float32 array from `<feat_dir>/<clip_id>.npz`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("d,n", [(2.0, 4), (2.1, 5), (0.2, 1), (2.9, 6)])
def test_step_times(d, n):
    t = step_times(d)
    assert len(t) == n and t[0] == 0.0 and np.allclose(np.diff(t), 0.5)

def test_clip_indices_centred():
    i = clip_frame_indices(5.0, 20, 400)
    assert len(i) == 16 and i[0] == 68 and i[-1] == 128 and i[8] == 100

@pytest.mark.parametrize("t", [0.0, 19.9])
def test_clip_indices_clipped(t):
    i = clip_frame_indices(t, 20, 400)
    assert i.min() >= 0 and i.max() <= 399 and (np.diff(i) >= 0).all()

@needs_data
def test_read_frames_repeats_and_order():
    f = read_frames(VID1, [5, 0, 0])
    assert len(f) == 3 and f[0].ndim == 3 and np.array_equal(f[1], f[2])

@needs_data
def test_read_frames_past_end_gives_last_frame():
    fps, n, _ = video_meta(VID1)
    f = read_frames(VID1, [n - 1, n + 50])
    assert np.array_equal(f[0], f[1])

def test_unreadable_raises_with_clip_name(tmp_path):
    bad = tmp_path / "vid9999.mp4"; bad.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="vid9999"):
        read_frames(bad, [0])

def test_features_roundtrip(tmp_path):
    x = np.random.rand(7, 512).astype(np.float32)
    save_features(tmp_path / "a" / "vid0001.npz", x)
    y = load_features(tmp_path / "a", "vid0001")
    assert y.dtype == np.float32 and y.shape == (7, 512) and np.allclose(x, y, atol=1e-3)
```

`VID1 = DATA / "MIVIA-IWDD-500/train/videos/vid0001.mp4"`; `needs_data = pytest.mark.skipif(not VID1.exists(), reason="real data not present")`. Note: if `vid0001`'s real decoded count equals `n`, index `n - 1` is the last frame and the test still holds.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_det_sampling.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the functions listed under Interfaces in `detection/sampling.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_det_sampling.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add detection/sampling.py tests/test_det_sampling.py
git commit -m "feat(detection): add step sampling, frame reading and feature files"
```

---

### Task 3: Backbones and resumable extraction

**Files:**
- Create: `detection/backbones.py`
- Test: `tests/test_det_backbones.py`

**Interfaces:**
- Consumes: `step_times`, `clip_frame_indices`, `video_meta`, `read_frames`, `save_features` (Task 2).
- Produces:
  - `CLIP_REPO = "openai/clip-vit-base-patch32"`, `VIDEOMAE_REPO = "MCG-NJU/videomae-base-finetuned-kinetics"`, `DIMS = {"clip": 512, "videomae": 768}`
  - `remap_videomae_state(sd: dict, target_keys: set[str]) -> dict`: if any key in `target_keys` ends with `q_bias`, return `sd` unchanged. Otherwise, for each `<b>q_bias` key: set `<b>query.bias` = q_bias, `<b>value.bias` = `<b>v_bias`, `<b>key.bias` = zeros like q_bias, and drop the `q_bias`/`v_bias` keys. All other keys pass through.
  - `load_videomae(device: str, repo: str = VIDEOMAE_REPO) -> tuple[model, processor]`: `VideoMAEForVideoClassification.from_pretrained`, then the raw `model.safetensors` (via `hf_hub_download`), `remap_videomae_state(raw, set(model.state_dict()))`, `load_state_dict(..., strict=True)`, eval mode. Weights always come from the Hub (Kaggle internet on).
  - `load_clip(device: str, repo: str = CLIP_REPO) -> tuple[model, processor]`
  - `extract_video(path, backbone: str, model, processor, device: str, batch: int = 16) -> np.ndarray`: (len(step_times(duration)), DIMS[backbone]) float32, using `video_meta`. CLIP: frame `round(t * fps)` (clipped) per step, `get_image_features` (take `.pooler_output` when transformers 5 returns an output object). VideoMAE: `clip_frame_indices` per step, `output_hidden_states=True`, `hidden_states[-1].mean(1)`. Both backbones decode the video once: gather the frame indices of all steps, make one `read_frames` call, then batch.
  - `extract_all(clip_paths: dict[str, Path], out_dir: Path, fn: Callable[[Path], np.ndarray]) -> list[str]`: for each clip without a complete `<out_dir>/<clip_id>.npz` (complete = `np.load` opens it and it has key `features`), call `fn`, write via `save_features` to `<clip_id>.tmp.npz` then `os.replace` to the final name. Return the clip ids written. A `.tmp.npz` left by an interrupted run is ignored and overwritten. An error from `fn` is not swallowed.
  - `kinetics_top5(model, processor, path, device) -> list[tuple[str, float]]`: 16 frames spread over the whole video, top-5 labels and probabilities (the notebook's sanity check).

- [ ] **Step 1: Write the failing tests**

```python
def fake_sd(prefix="videomae.encoder.layer.0.attention.attention."):
    return {prefix + "q_bias": torch.ones(4), prefix + "v_bias": 2 * torch.ones(4),
            prefix + "query.weight": torch.zeros(4, 4)}

def test_remap_5x_layout():
    p = "videomae.encoder.layer.0.attention.attention."
    out = remap_videomae_state(fake_sd(), {p + "query.bias", p + "key.bias", p + "value.bias", p + "query.weight"})
    assert set(out) == {p + "query.bias", p + "key.bias", p + "value.bias", p + "query.weight"}
    assert out[p + "query.bias"].eq(1).all() and out[p + "value.bias"].eq(2).all() and out[p + "key.bias"].eq(0).all()

def test_remap_noop_when_model_owns_q_bias():  # transformers 4.x layout
    p = "videomae.encoder.layer.0.attention.attention."
    sd = fake_sd()
    assert remap_videomae_state(sd, {p + "q_bias", p + "v_bias", p + "query.weight"}) is sd

def test_extract_all_skips_done_and_replaces_tmp(tmp_path):
    save_features(tmp_path / "vid0002.npz", np.zeros((2, 3)))
    (tmp_path / "vid0003.tmp.npz").write_bytes(b"half")
    calls = []
    fn = lambda p: calls.append(p.stem) or np.ones((2, 3))
    done = extract_all({c: Path(c + ".mp4") for c in ["vid0002", "vid0003"]}, tmp_path, fn)
    assert done == ["vid0003"] and calls == ["vid0003"]
    assert (tmp_path / "vid0003.npz").exists() and not (tmp_path / "vid0003.tmp.npz").exists()

@needs_weights
def test_videomae_strict_load_and_sane_on_real_clip():
    m, proc = load_videomae("cuda" if torch.cuda.is_available() else "cpu")
    assert "garbage collecting" in [k for k, _ in kinetics_top5(m, proc, VID1, m.device)]

@needs_weights
def test_both_backbones_same_steps_on_real_clip():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    _, _, dur = video_meta(VID1)
    a = extract_video(VID1, "clip", *load_clip(dev), dev)
    b = extract_video(VID1, "videomae", *load_videomae(dev), dev)
    assert a.shape == (len(step_times(dur)), 512) and b.shape == (len(step_times(dur)), 768)
    assert np.isfinite(a).all() and np.isfinite(b).all()
```

Also add, without real weights:

```python
@needs_data
@pytest.mark.parametrize("backbone", ["clip", "videomae"])
def test_extract_video_decodes_once(backbone, monkeypatch):
    calls = []
    real = backbones.read_frames
    monkeypatch.setattr(backbones, "read_frames", lambda p, i: calls.append(1) or real(p, i))
    extract_video(VID1, backbone, *tiny_stub(backbone), "cpu")  # stub model/processor returning zeros of DIMS[backbone]
    assert len(calls) == 1
```

`needs_weights` skips unless both repos are in the HF cache (`huggingface_hub.try_to_load_from_cache(repo, "config.json")` is a str for both) and `VID1` exists.

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_det_backbones.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the functions listed under Interfaces in `detection/backbones.py`**

- [ ] **Step 4: Run tests to verify they pass, including the two real-weight tests on the RTX 4050**

Run: `python -m pytest tests/test_det_backbones.py -q -rs`
Expected: all pass, 0 skipped (the weights are cached from the load check; if skipped, say so in the report)

- [ ] **Step 5: Commit**

```bash
git add detection/backbones.py tests/test_det_backbones.py
git commit -m "feat(detection): add clip and videomae extraction with strict remap"
```

---

### Task 4: Scene groups and folds

**Files:**
- Create: `detection/scenes.py`
- Test: `tests/test_det_scenes.py`

**Interfaces:**
- Consumes: `read_frames`, `video_meta` (Task 2).
- Produces:
  - `video_embedding(feats: np.ndarray) -> np.ndarray`: mean of the L2-normalised step vectors, L2-normalised.
  - `closest_pairs(emb: dict[str, np.ndarray], top: int = 40) -> pd.DataFrame`: columns `a, b, cos`, one row per unordered pair, sorted by `cos` descending, first `top` rows.
  - `scene_groups(emb: dict[str, np.ndarray], thr: float) -> dict[str, int]`: union-find over pairs with `cos >= thr`; group ids 0..G−1; a clip alone is its own group.
  - `make_folds(labels: pd.DataFrame, groups: dict[str, int], k: int = 5, seed: int = 0) -> pd.Series`: index `clip_id`, value fold 0..k−1; `StratifiedGroupKFold(k, shuffle=True, random_state=seed)` with y = `label` × `event_type` as a string.
  - `cross_split_pairs(emb, labels: pd.DataFrame, thr: float) -> pd.DataFrame`: pairs with one train and one test clip and `cos >= thr`, columns `train, test, cos`.
  - `pair_sheet(pairs: pd.DataFrame, video_paths: dict[str, Path], out_png: Path, n: int = 20) -> Path`: each row shows the middle frame of `a` and `b` with the cosine; matplotlib, saved to `out_png`.

- [ ] **Step 1: Write the failing tests**

```python
def blobs():  # 3 tight scenes of 4 clips each + 2 singletons, 512-d
    ...

def test_scene_groups_recover_blobs():
    g = scene_groups(blobs(), thr=0.95)
    assert len(set(g.values())) == 5 and g["s0_0"] == g["s0_3"] != g["s1_0"]

def test_closest_pairs_sorted_unique():
    p = closest_pairs(blobs(), top=10)
    assert len(p) == 10 and p.cos.is_monotonic_decreasing and not (p.a == p.b).any()

def test_folds_keep_groups_and_both_labels():
    labels, groups = toy_train(80)  # 80 clips, 20 groups of 4, half dumping, event types mixed
    f = make_folds(labels, groups, k=5)
    assert set(f) == set(range(5))
    for gid in set(groups.values()):
        assert f[[c for c, x in groups.items() if x == gid]].nunique() == 1
    for k in range(5):
        assert labels.set_index("clip_id").loc[f[f == k].index, "label"].nunique() == 2

def test_folds_deterministic():
    labels, groups = toy_train(80)
    assert make_folds(labels, groups).equals(make_folds(labels, groups))

def test_cross_split_pairs_only_train_test():
    ...  # two near-identical vectors, one train and one test, plus a near-identical train-train pair
    assert list(out.itertuples(index=False, name=None)) == [("vid0001", "vid0401", pytest.approx(1.0, abs=1e-3))]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_det_scenes.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the functions listed under Interfaces in `detection/scenes.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_det_scenes.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add detection/scenes.py tests/test_det_scenes.py
git commit -m "feat(detection): add scene grouping and grouped folds"
```

---

### Task 5: Step targets and temporal head

**Files:**
- Create: `detection/targets.py`, `detection/head.py`
- Test: `tests/test_det_head.py`

**Interfaces:**
- Produces:
  - `step_targets(n_steps: int, onset: float, label: bool, pos_len: float = 4.0, pre_margin: float = 1.0, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]`: (target float32, mask bool), both length `n_steps`. Normal: all 0, all masked in. Dumping, with t = k × step: t < onset − pre_margin → 0; onset ≤ t ≤ onset + pos_len → 1; anything else masked out.
  - `TemporalHead(in_dim: int, hidden: int = 128, n_conv: int = 3, kernel: int = 5, heads: int = 4, dropout: float = 0.2)`: `forward(x: [B, T, D], pad: [B, T] bool, True = padding) -> [B, T]` logits. Input LayerNorm and Linear to `hidden`; `n_conv` residual Conv1d blocks with padded steps zeroed before every conv; one `nn.TransformerEncoderLayer(batch_first=True)` with `src_key_padding_mask=pad`; Linear to 1.
  - `head_loss(logits, target, mask, pad, video_label, video_weight: float = 0.5) -> Tensor`: BCE-with-logits mean over steps where `mask & ~pad`, plus `video_weight` × BCE on the max logit over non-padded steps against `video_label` (float [B]).

- [ ] **Step 1: Write the failing tests**

```python
def test_targets_hand_worked():  # 10 s video, onset 4 s
    y, m = step_targets(20, 4.0, True)
    assert m[:6].all() and (y[:6] == 0).all()          # t = 0..2.5
    assert not m[6:8].any()                            # t = 3, 3.5 ignored
    assert m[8:17].all() and (y[8:17] == 1).all()      # t = 4..8
    assert not m[17:].any()

def test_targets_normal_all_zero():
    y, m = step_targets(7, float("nan"), False)
    assert m.all() and (y == 0).all()

@pytest.mark.parametrize("n,onset", [(20, 12.0), (6, 2.0), (1, 0.0)])
def test_targets_onset_at_or_past_end(n, onset):
    y, m = step_targets(n, onset, True)
    assert len(y) == len(m) == n and y.dtype == np.float32

def test_head_small():
    assert sum(p.numel() for p in TemporalHead(768).parameters()) < 1_000_000

def test_head_padding_invariant():
    torch.manual_seed(0); h = TemporalHead(32).eval()
    x = torch.randn(1, 10, 32)
    padded = torch.cat([x, 100 * torch.randn(1, 6, 32)], 1)
    pad = torch.zeros(1, 16, dtype=torch.bool); pad[0, 10:] = True
    a = h(x, torch.zeros(1, 10, dtype=torch.bool))
    b = h(padded, pad)[:, :10]
    assert torch.allclose(a, b, atol=1e-5)

def test_loss_ignores_masked_out_steps():
    target = torch.tensor([[0., 1., 0., 0.]]); mask = torch.tensor([[True, True, False, False]])
    pad = torch.zeros(1, 4, dtype=torch.bool); lab = torch.tensor([1.])
    l1 = head_loss(torch.tensor([[-3., 3., -1., -2.]]), target, mask, pad, lab)
    l2 = head_loss(torch.tensor([[-3., 3., 0.5, -9.]]), target, mask, pad, lab)
    assert torch.isclose(l1, l2)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_det_head.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `step_targets` in `detection/targets.py` and `TemporalHead`, `head_loss` in `detection/head.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_det_head.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add detection/targets.py detection/head.py tests/test_det_head.py
git commit -m "feat(detection): add step targets and temporal head"
```

---

### Task 6: Training, decision and cross-validation

**Files:**
- Create: `detection/train.py`
- Test: `tests/test_det_train.py`

**Interfaces:**
- Consumes: `score_detections` (Task 1), `STEP` (Task 2), `step_targets`, `TemporalHead`, `head_loss` (Task 5), folds from `make_folds` (Task 4).
- Produces:
  - `@dataclass HeadConfig`: `hidden=128, epochs=40, lr=1e-3, weight_decay=1e-2, batch=16, pos_len=4.0, video_weight=0.5, dropout=0.2`.
  - `fit_head(feats: dict[str, np.ndarray], labels: pd.DataFrame, cfg: HeadConfig, device: str, seed: int = 0) -> TemporalHead`: trains on the clips in `labels` (AdamW, padded batches).
  - `predict_curves(model, feats: dict, clip_ids: list[str], device: str) -> dict[str, np.ndarray]`: sigmoid probability per step.
  - `decide(curve: np.ndarray, tau: float, shift: float, step: float = STEP) -> tuple[bool, float]`: `max >= tau`; onset = first index with `curve >= tau` × step + shift, floored at 0.0; onset NaN when not dumping.
  - `predictions_table(curves: dict, labels: pd.DataFrame, tau: float, shift: float) -> pd.DataFrame`: columns `clip_id, split, score, is_dump, onset` (score = curve max), the predictions-file layout.
  - `tune_tau_shift(curves: dict, labels: pd.DataFrame, dt: float = 5.0, taus=np.round(np.arange(0.05, 0.96, 0.05), 2), shifts=np.arange(-3.0, 3.01, 0.5)) -> tuple[float, float, float]`: (tau, shift, F1) maximising F1 by `score_detections`; ties go to the smallest |shift| then the larger tau.
  - `cross_validate(feats, labels, folds: pd.Series, cfg, device, seed=0) -> dict[str, np.ndarray]`: out-of-fold curves for every clip in `folds`.
  - `save_head(path, model, cfg, tau, shift, in_dim)` / `load_head(path, device) -> tuple[TemporalHead, HeadConfig, float, float]`: one `torch.save` dict.

- [ ] **Step 1: Write the failing tests**

```python
def test_decide():
    c = np.array([0.1, 0.2, 0.7, 0.9, 0.3])
    assert decide(c, 0.5, 0.0) == (True, 1.0)
    assert decide(c, 0.5, -2.0) == (True, 0.0)            # floored at 0
    ok, on = decide(c, 0.95, 0.0)
    assert not ok and np.isnan(on)

def test_tune_finds_known_shift():
    # every dumping curve rises 1 s before its onset; normal curves stay at 0.1
    tau, shift, f1 = tune_tau_shift(early_curves(), early_labels(), dt=3)
    assert f1 == 1.0 and 0.1 < tau <= 0.9 and shift == 0.0  # 1 s early is inside dt = 3 already

def test_predictions_table_layout():
    t = predictions_table({"vid0001": np.array([0.2, 0.8])}, lab("vid0001"), 0.5, 0.0)
    assert list(t.columns) == ["clip_id", "split", "score", "is_dump", "onset"]
    assert t.iloc[0].score == pytest.approx(0.8) and t.iloc[0].onset == 0.5

def test_cv_learns_separable_synthetic():
    feats, labels, folds = synthetic(n=60, dim=16, seed=0)  # dumping steps from the onset on carry a fixed direction
    oof = cross_validate(feats, labels, folds, HeadConfig(hidden=32, epochs=30), "cpu")
    assert set(oof) == set(labels.clip_id)
    tau, shift, f1 = tune_tau_shift(oof, labels)
    assert f1 > 0.8

def test_save_load_roundtrip(tmp_path):
    m = TemporalHead(16, hidden=32)
    save_head(tmp_path / "h.pt", m, HeadConfig(hidden=32), 0.4, -0.5, 16)
    m2, cfg, tau, shift = load_head(tmp_path / "h.pt", "cpu")
    assert (tau, shift, cfg.hidden) == (0.4, -0.5, 32)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_det_train.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the functions listed under Interfaces in `detection/train.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_det_train.py -q`
Expected: all pass in under a minute on CPU

- [ ] **Step 5: Commit**

```bash
git add detection/train.py tests/test_det_train.py
git commit -m "feat(detection): add head training, decision and cross-validation"
```

---

### Task 7: Act windows and training pairs

**Files:**
- Create: `matching/__init__.py` (empty), `matching/data.py`
- Test: `tests/test_match_data.py`

**Interfaces:**
- Consumes: `STEP` (Task 2).
- Produces:
  - `act_window(feats: np.ndarray, onset: float, step: float = STEP, before: float = 2.0, after: float = 8.0) -> np.ndarray`: rows whose time k × step is in [onset − before, onset + after), clipped to the video. If that is empty (onset far past the end), return the last row as shape (1, D).
  - `pool_steps(x: np.ndarray, factor: int = 4) -> np.ndarray`: mean over consecutive groups of `factor` rows; the last partial group is kept.
  - `load_complaints(path) -> pd.DataFrame`: the jsonl plus a `key` column built with `text_key`.
  - `text_key(clip_id: str, kind: str, phrasing, lang: str) -> str`: `f"{clip_id}|{kind}|{int(phrasing) if phrasing == phrasing else 0}|{lang}"`.
  - `near_miss_keys(complaints: pd.DataFrame) -> dict[tuple[str, str], list[str]]`: (clip_id, lang) → the keys of that clip's two near-misses in that language.
  - `qvh_pairs(ann_path, feat_dir) -> list[tuple[str, np.ndarray]]`: per annotation line, (`str(qid)`, rows of `<feat_dir>/<vid>.npz` covering the first `relevant_windows` entry at 2 s per row, at least one row). Lines whose feature file is missing are skipped.

- [ ] **Step 1: Write the failing tests**

```python
def test_act_window_middle():
    x = np.arange(40)[:, None].astype(float)          # 20 s video
    w = act_window(x, 5.0)
    assert w[0, 0] == 6 and w[-1, 0] == 25 and len(w) == 20   # t = 3 .. 12.5

def test_act_window_at_start():
    assert len(act_window(np.zeros((40, 3)), 0.0)) == 16

@pytest.mark.parametrize("n,onset", [(6, 30.0), (6, 2.9), (1, 0.0)])
def test_act_window_never_empty(n, onset):
    assert len(act_window(np.zeros((n, 3)), onset)) >= 1

def test_pool_steps():
    x = np.arange(10, dtype=float)[:, None]
    assert pool_steps(x, 4)[:, 0].tolist() == [1.5, 5.5, 8.5]

def test_text_key():
    assert text_key("vid0001", "true", 2.0, "aeb") == "vid0001|true|2|aeb"
    assert text_key("vid0001", "near_miss_1", float("nan"), "fr") == "vid0001|near_miss_1|0|fr"

def test_near_miss_keys(complaints_toy):
    k = near_miss_keys(complaints_toy)
    assert sorted(k[("vid0001", "en")]) == ["vid0001|near_miss_1|0|en", "vid0001|near_miss_2|0|en"]

@needs_data
def test_real_complaint_keys_unique():
    c = load_complaints(DATA / "complaints/complaints.jsonl")
    assert len(c) == 4014 and c.key.is_unique

def test_qvh_pairs(tmp_path):
    ...  # one annotation line with relevant_windows [[4, 10]] and a 20-row feature file
    assert pairs[0][0] == "7" and pairs[0][1].shape[0] == 3   # rows 2, 3, 4
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_match_data.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement the functions listed under Interfaces in `matching/data.py`**

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_match_data.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add matching/__init__.py matching/data.py tests/test_match_data.py
git commit -m "feat(matching): add act windows, text keys and training pairs"
```

---

### Task 8: Text encoding and the fusion model

**Files:**
- Create: `matching/text.py`, `matching/model.py`
- Test: `tests/test_match_model.py`

**Interfaces:**
- Consumes: `text_key` (Task 7).
- Produces:
  - `matching/text.py`:
    - `NLLB_REPO = "facebook/nllb-200-distilled-600M"`, `NLLB_CODES = {"fr": "fra_Latn", "aeb": "aeb_Arab"}`, `MCLIP_REPO = "sentence-transformers/clip-ViT-B-32-multilingual-v1"`
    - `translate(texts: list[str], lang: str, model, tokenizer, batch: int = 16) -> list[str]`: `lang == "en"` returns `texts` unchanged; otherwise sets `tokenizer.src_lang = NLLB_CODES[lang]` and generates with `forced_bos_token_id` for `eng_Latn`.
    - `encode_clip_text(texts: list[str], model, processor, device, batch: int = 64) -> np.ndarray`: CLIP text tower, projected 512-d, L2-normalised (take `.pooler_output` when an output object comes back).
    - `encode_mclip(texts: list[str], st_model, batch: int = 64) -> np.ndarray`: `st_model.encode(..., normalize_embeddings=True)`.
    - `save_text(path, keys: list[str], emb: np.ndarray)` / `load_text(path) -> dict[str, np.ndarray]` (float32).
  - `matching/model.py`:
    - `FusionScorer(dim: int = 512, hidden: int = 256, heads: int = 4, dropout: float = 0.1)`: `forward(text: [Q, D], acts: [A, T, D], pad: [A, T] bool) -> [Q, A]` match logits for every text × act pair. Text projected to a query, one `nn.MultiheadAttention` over the act's steps (key padding mask), then an MLP on `[attended, text, attended * text]` → 1. Nothing depends on the step length, so 0.5 s and 2 s acts both work.
    - `contrastive_loss(scores: [Q, A], target: [Q] long) -> Tensor`: cross-entropy text → act plus act → text over the square part (Q == A, diagonal pairs), averaged.
    - `margin_loss(true: [N], near: [N, 2], margin: float = 1.0) -> Tensor`: `relu(margin - (true[:, None] - near)).mean()`.
    - `zero_shot_scores(text: np.ndarray[Q, D], acts: list[np.ndarray]) -> np.ndarray[Q, A]`: cosine of each text with each act's mean step vector.
    - `pad_acts(acts: list[np.ndarray]) -> tuple[Tensor, Tensor]`: (acts [A, Tmax, D], pad [A, Tmax]).

- [ ] **Step 1: Write the failing tests**

```python
def test_translate_passes_english_through():
    assert translate(["a tyre"], "en", None, None) == ["a tyre"]

def test_text_roundtrip(tmp_path):
    save_text(tmp_path / "t.npz", ["a|true|1|en", "b|true|1|fr"], np.eye(2, 512))
    d = load_text(tmp_path / "t.npz")
    assert d["b|true|1|fr"][1] == 1.0 and d["a|true|1|en"].dtype == np.float32

def test_fusion_small_and_shaped():
    m = FusionScorer()
    assert sum(p.numel() for p in m.parameters()) < 1_000_000
    acts, pad = pad_acts([np.random.rand(n, 512) for n in (3, 20, 1, 7, 5)])
    assert m(torch.randn(3, 512), acts, pad).shape == (3, 5)

def test_fusion_pairs_independent_and_padding_invariant():
    torch.manual_seed(0); m = FusionScorer(dim=16, hidden=32).eval()
    a = [np.random.rand(4, 16).astype(np.float32), np.random.rand(9, 16).astype(np.float32)]
    t = torch.randn(2, 16)
    full = m(t, *pad_acts(a))
    alone = m(t[:1], *pad_acts(a[:1]))
    assert torch.allclose(full[0, 0], alone[0, 0], atol=1e-5)

def test_margin_loss():
    assert margin_loss(torch.tensor([3.0]), torch.tensor([[0.0, 2.5]])).item() == pytest.approx(0.25)

def test_contrastive_prefers_diagonal():
    good = contrastive_loss(10 * torch.eye(4), torch.arange(4))
    bad = contrastive_loss(10 * (1 - torch.eye(4)), torch.arange(4))
    assert good < 0.01 < bad

def test_zero_shot():
    s = zero_shot_scores(np.eye(2, 4), [np.tile(np.eye(1, 4), (3, 1)), np.tile(np.eye(1, 4, 1), (2, 1))])
    assert np.allclose(s, np.eye(2))
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_match_model.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `matching/text.py` and `matching/model.py` as listed under Interfaces**

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_match_model.py -q`
Expected: all pass

- [ ] **Step 5: Commit**

```bash
git add matching/text.py matching/model.py tests/test_match_model.py
git commit -m "feat(matching): add text encoders and fusion scorer"
```

---

### Task 9: Matching metrics, training, cross-validation and search

**Files:**
- Create: `matching/metrics.py`, `matching/train.py`
- Test: `tests/test_match_train.py`

**Interfaces:**
- Consumes: `bootstrap_ci`, `bootstrap_diff` (Task 1), `STEP` (Task 2), `act_window`, `pool_steps`, `near_miss_keys` (Task 7), `FusionScorer`, `pad_acts`, `contrastive_loss`, `margin_loss` (Task 8).
- Produces:
  - `matching/metrics.py`:
    - `ranking_metrics(scores: np.ndarray[Q, C], true_idx: np.ndarray[Q]) -> dict`: `R@1`, `R@5`, `MRR` (rank 1 = best; ties count against the true candidate).
    - `per_query_ranks(scores, true_idx) -> np.ndarray[Q]` (1-based; used for bootstrap closures).
    - `pairwise_acc(true: np.ndarray[N], near: np.ndarray[N, 2]) -> float`: share of the 2N comparisons with true > near.
    - `tune_threshold(pos: np.ndarray, neg: np.ndarray) -> float`: the cut maximising balanced accuracy of "yes" for `pos` and "no" for `neg`, over midpoints of the sorted unique scores. With one side empty or all scores equal: the midpoint between the two sides' means, or the single mean, or 0.5 if both are empty. Always finite.
    - `end_to_end_hits(top: pd.DataFrame, gt: pd.DataFrame, dt: float = 5.0) -> np.ndarray[bool]`: `top` has `query, clip_id, onset` (one row per query, `clip_id` NaN when there is no candidate); `gt` has `query, clip_id, onset`. Hit = same clip and g − dt ≤ onset ≤ g + 10.
  - `matching/train.py`:
    - `@dataclass MatchConfig`: `hidden=256, epochs=60, lr=5e-4, weight_decay=1e-2, batch=32, margin=1.0, nm_weight=1.0, jitter=3.0, pool=1, pretrain_epochs=0`.
    - `fit_matcher(feats: dict[str, np.ndarray], onsets: dict[str, float], texts: dict[str, np.ndarray], complaints: pd.DataFrame, clip_ids: list[str], cfg: MatchConfig, device: str, seed: int = 0, init: FusionScorer | None = None) -> FusionScorer`. Each epoch: shuffle `clip_ids`; per batch take one random true text per clip (any phrasing, any language), cut the act at `onset + uniform(-cfg.jitter, cfg.jitter)`, `pool_steps` by `cfg.pool` when > 1; loss = `contrastive_loss` + `cfg.nm_weight` × `margin_loss` against the clip's two near-misses in the same language.
    - `pretrain_qvh(pairs: list[tuple[str, np.ndarray]], texts: dict[str, np.ndarray], cfg: MatchConfig, device, seed=0) -> FusionScorer`: `cfg.pretrain_epochs` epochs of `contrastive_loss` only.
    - `score(model, text: np.ndarray[Q, D], acts: list[np.ndarray], device) -> np.ndarray[Q, A]` (logits).
    - `cross_validate_matcher(feats, onsets, texts, complaints, folds: pd.Series, cfg, device, seed=0, init_fn=None) -> pd.DataFrame`: for each fold, fit on the other folds' train dumping clips that have complaints (so not `vid0340`, `vid0358`) and score that fold's true and near-miss texts against that fold's acts at ground-truth onsets. Rows: `query, clip_id, lang, kind, candidate, score`. `init_fn()` returns a fresh pretrained model per fold, or None.
    - `search(text_emb: np.ndarray[D], lang: str, model, candidates: pd.DataFrame, acts: list[np.ndarray], thresholds: dict[str, float], device, use_det: bool = True) -> tuple[pd.DataFrame, bool]`: `candidates` has `clip_id, onset, det_prob`, aligned with `acts`. Score = sigmoid(logit) × `det_prob` when `use_det`, else sigmoid(logit). Returns the table `clip_id, onset, score` sorted by score descending, and `yes = top score >= thresholds[lang]`. With no candidates: an empty table and `False`. The notebook wraps it with the encoder to get `search(complaint_text, lang)`.

- [ ] **Step 1: Write the failing tests**

```python
def test_ranking_hand_worked():
    s = np.array([[0.9, 0.1, 0.5], [0.2, 0.3, 0.8], [0.5, 0.5, 0.1]])
    m = ranking_metrics(s, np.array([0, 0, 1]))   # ranks 1, 3, 2 (tie counts against)
    assert m["R@1"] == pytest.approx(1 / 3) and m["MRR"] == pytest.approx((1 + 1 / 3 + 1 / 2) / 3)

def test_pairwise_acc():
    assert pairwise_acc(np.array([1.0, 0.0]), np.array([[0.5, 2.0], [-1.0, -2.0]])) == 0.75

@pytest.mark.parametrize("pos,neg", [([], [0.1]), ([0.3], []), ([], []), ([0.5, 0.5], [0.5])])
def test_threshold_always_finite(pos, neg):
    assert np.isfinite(tune_threshold(np.array(pos), np.array(neg)))

def test_threshold_separates():
    t = tune_threshold(np.array([0.8, 0.9]), np.array([0.1, 0.2]))
    assert 0.2 < t < 0.8

def test_end_to_end_hits():
    top = pd.DataFrame({"query": [0, 1, 2], "clip_id": ["v1", "v2", np.nan], "onset": [12.0, 5.0, np.nan]})
    gt = pd.DataFrame({"query": [0, 1, 2], "clip_id": ["v1", "v1", "v3"], "onset": [10.0, 5.0, 5.0]})
    assert end_to_end_hits(top, gt).tolist() == [True, False, False]

def test_matcher_learns_synthetic():
    feats, onsets, texts, comp, folds = synthetic_match(n_clips=20, seed=0)  # true text = act direction + noise; near-misses = other directions
    oof = cross_validate_matcher(feats, onsets, texts, comp, folds, MatchConfig(hidden=32, epochs=40, batch=8), "cpu")
    true = oof[oof.kind == "true"]
    r1 = np.mean([g.loc[g.score.idxmax(), "candidate"] == q[1] for q, g in true.groupby(["query", "clip_id"])])
    assert r1 > 0.5

def test_search_sorted_and_threshold():
    m = FusionScorer(dim=8, hidden=16).eval()
    cand = pd.DataFrame({"clip_id": ["a", "b"], "onset": [3.0, 7.0], "det_prob": [1.0, 0.0]})
    table, yes = search(np.ones(8), "aeb", m, cand, [np.ones((4, 8)), np.ones((4, 8))], {"aeb": 0.0}, "cpu")
    assert table.clip_id.tolist() == ["a", "b"] and table.score.iloc[1] == 0.0 and yes
    empty, yes2 = search(np.ones(8), "aeb", m, cand.iloc[:0], [], {"aeb": 0.0}, "cpu")
    assert empty.empty and not yes2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_match_train.py -q`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Implement `matching/metrics.py` and `matching/train.py` as listed under Interfaces**

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_match_train.py -q`
Expected: all pass in under a minute on CPU

- [ ] **Step 5: Commit**

```bash
git add matching/metrics.py matching/train.py tests/test_match_train.py
git commit -m "feat(matching): add matcher training, metrics and search"
```

---

### Task 10: Notebook builder and the extraction notebook

**Files:**
- Create: `kaggle/build_notebooks.py`, `kaggle/extract_features.ipynb` (generated)
- Test: `tests/test_kaggle_notebooks.py`

**Interfaces:**
- Consumes: Task 2 and 3 (`video_meta`, `extract_video`, `extract_all`, `load_clip`, `load_videomae`, `kinetics_top5`), Task 7 (`load_complaints`), Task 8 (`translate`, `encode_clip_text`, `encode_mclip`, `save_text`), `complaints.labels.load_labels`.
- Produces:
  - `kaggle/build_notebooks.py`: `build(name: str, cells: list[tuple[str, str]]) -> nbformat.NotebookNode` (`("md" | "code", source)`), `EXTRACT_CELLS`, `TRAIN_CELLS` (Task 11), and `main()` writing both notebooks without outputs. Running it again over a notebook that has outputs refuses unless `--force`, so the user's saved Kaggle run is never wiped by accident.
  - The first code cell of each notebook (the config cell) sets, with these environment-variable overrides so tests can run it:
    - `O2_DATA` (default `/kaggle/input/o2-data`), set in `os.environ` **before** importing `paths` or `complaints`.
    - `CODE` (`O2_CODE`, default `/kaggle/input/o2-code`), added to `sys.path`.
    - `WORK` (`O2_WORK`, default `/kaggle/working`), `FEATURES = WORK / "features"` in the extraction notebook.
    - `SMOKE = os.environ.get("O2_SMOKE") == "1"`, `DEVICE`, `SEED = 0`.
  - Extraction notebook config adds: `BACKBONES = ["clip", "videomae"]`, `TEXT_ENCODERS = ["mclip", "nllb_clip"]` (add `"mclip_xlmr"` to compare it in CV; it needs `pip install multilingual-clip`), `LIMIT = None` (SMOKE: 2 videos, 12 texts, 5 QVH queries).
  - Extraction notebook sections, each a markdown header plus code:
    1. Environment: torch, transformers versions, GPU name.
    2. Sanity: `kinetics_top5` on `vid0001` printed, and `assert "garbage collecting" in` its labels.
    3. Video features: `extract_all` per backbone into `FEATURES/mivia/<backbone>/`, timing each clip; writes `WORK/extract_stats.csv` (`backbone, clip_id, seconds, frames, fps_processed, peak_mem_mb`; peak memory from `torch.cuda.max_memory_allocated` after `reset_peak_memory_stats` per backbone). Rerunning resumes.
    4. Complaint texts: `text_mclip.npz` from the original texts; NLLB translations of `fr` and `aeb` saved to `FEATURES/text/translations.csv` (`key, lang, text, english`); `text_nllb_clip.npz` from the English texts (originals for `en`).
    5. QVHighlights queries (train + val annotations): `text_qvh_mclip.npz` and `text_qvh_clip.npz`, keys `str(qid)`.
    6. Output check: counts of feature files per backbone (500 each, 2 in smoke) and text keys (4,014); then `shutil.make_archive(WORK / "o2-features", "zip", FEATURES)`.
- Test file `tests/test_kaggle_notebooks.py` holds, for both notebooks:
  - `test_saved_without_errors(nb)`: no `error` outputs (a notebook not yet run on Kaggle passes).
  - `test_config_cell_first(nb)`: the first code cell sets `os.environ["O2_DATA"]` before any `import paths`/`from complaints` line in the notebook.
  - `test_code_cells_parse(nb)`: every code cell parses with `ast.parse` (lines starting with `!` or `%` dropped first).
  - `test_builder_matches_saved(nb)`: the sources built by `build_notebooks` equal the saved notebook's cell sources, outputs and the config cell ignored (the user edits settings there on Kaggle), so the repo copy and the builder never drift.
  - `test_extract_notebook_smoke` (skip if `DATA` is missing or the HF cache lacks any of CLIP, VideoMAE, NLLB or `MCLIP_REPO`): runs `extract_features.ipynb` with `O2_DATA=DATA`, `O2_CODE=<repo root>`, `O2_WORK=tmp_path`, `O2_SMOKE=1` through `NotebookClient(timeout=1800)`, then asserts 2 `.npz` files per backbone and that `text_mclip.npz` has 12 keys.

- [ ] **Step 1: Write the failing tests** (as listed above, parametrised over the two notebook paths; `train.ipynb` cases skip until Task 11 creates it)

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_kaggle_notebooks.py -q`
Expected: FAIL (notebook file missing)

- [ ] **Step 3: Write `kaggle/build_notebooks.py` with `EXTRACT_CELLS` as above, and run it**

Run: `python kaggle/build_notebooks.py`
Expected: prints the path of `kaggle/extract_features.ipynb`

- [ ] **Step 4: Run the tests, including the smoke run on the RTX 4050**

Run: `python -m pytest tests/test_kaggle_notebooks.py -q -rs`
Expected: extraction cases pass, train cases skipped

- [ ] **Step 5: Commit**

```bash
git add kaggle/build_notebooks.py kaggle/extract_features.ipynb tests/test_kaggle_notebooks.py
git commit -m "feat(kaggle): add feature extraction notebook and builder"
```

---

### Task 11: The training and report notebook

**Files:**
- Modify: `kaggle/build_notebooks.py` (add `TRAIN_CELLS`)
- Create: `kaggle/train.ipynb` (generated)
- Test: `tests/test_kaggle_notebooks.py` (add the smoke run)

**Interfaces:**
- Consumes: everything from Tasks 1–9.
- Produces: `kaggle/train.ipynb`. Config cell adds: `FEATURES` (`O2_FEATURES`, default `/kaggle/input/o2-features`), `PREV` (`O2_PREV`, default `/kaggle/input/o2-detection`: the previous run's `WORK/detection/`, attached by the user), `RETRAIN_DETECTION = os.environ.get("O2_RETRAIN") == "1"` (False by default; the user edits it to True for the first run), `SCENE_THR = 0.90` (the user resets it by eye after the first run's contact sheet), `POS_LENS = [2.0, 4.0, 6.0]`, `QVH_PRETRAIN = [False, True]`, `TEXT_ENCODERS = ["mclip", "nllb_clip"]`, `MAIN_TEXT = "mclip"`, `BOOT = 2000`, `LEAK = ["vid0359", "vid0395"]`. `SMOKE` sets 2 folds, 2 epochs, `POS_LENS = [4.0]`, `QVH_PRETRAIN = [False]`, `BOOT = 50`.
- Sections:
  - **Part 1, detection:**
    1. Load labels and features; assert one file per clip and the step count equals `len(step_times(duration))` ± 1 for every clip and backbone. A markdown line says `vid0340` and `vid0358` stay in detection training although the complaint dataset dropped them.
    2. Scenes: `closest_pairs` of train CLIP embeddings with `pair_sheet` shown inline; `scene_groups` at `SCENE_THR`, written to `WORK/detection/scene_groups.csv` with group sizes printed; `cross_split_pairs` table (the known leak pair listed, any others reported).
    3. Folds: `make_folds` on the 400 train clips; per-fold counts by label × event_type.
    4. If `RETRAIN_DETECTION`, per backbone: CV for each `POS_LENS` value, the best by OOF F1 at Δt = 5 kept; `tune_tau_shift` on the OOF curves; final `fit_head` on all 400; `save_head` to `WORK/detection/head_<backbone>.pt`, plus the chosen `pos_len` and OOF F1 in `WORK/detection/cv_<backbone>.json`. Otherwise copy `head_<backbone>.pt`, `cv_<backbone>.json`, `predictions_<backbone>.csv` and `scene_groups.csv` from `PREV` into `WORK/detection/` and skip to step 6.
    5. Predictions: `predictions_table` (train rows out-of-fold, test rows from the final head) to `WORK/detection/predictions_<backbone>.csv`. Test curves are kept in memory for step 8; when not retraining they are recomputed from the loaded head.
    6. Test results table: per model (clip head, videomae head, random reference, median reference) at Δt = 5 and 3: P, R, F1, F1_corr, D, D_norm, balanced accuracy; once with all 100 test videos and once without `LEAK`. Breakdown tables for static/dynamic and day/night. Processing fps and peak memory read from `extract_stats.csv`.
    7. Bootstrap (random reference at `n_draws=100` inside the closures): `bootstrap_diff` of test F1 at Δt = 5 for videomae vs clip, videomae vs each reference, clip vs each reference; each row says "beats" or "not distinguishable".
    8. Score curves for 6 test videos (2 correct, 2 missed, 2 false alarms) with the onset and τ drawn.
  - **Part 2, matching:**
    1. Load complaints, text features per encoder, act features (`clip` backbone), `near_miss_keys`; assert no test clip id appears in any training call (kept in a set checked again under `## Checks`).
    2. CV over the 198 train dumping clips on the detection folds: for each encoder in `TEXT_ENCODERS` and each `QVH_PRETRAIN` value (QVH query texts: `mclip` → `text_qvh_mclip.npz`, `nllb_clip` → `text_qvh_clip.npz`; `mclip_xlmr` has none and runs without pretraining), `cross_validate_matcher`; OOF R@1 per language; also `zero_shot_scores` OOF. Keep the pretraining choice with the higher mean OOF R@1 for `MAIN_TEXT`; record it.
    3. Search score check: OOF R@1 and near-miss yes/no balanced accuracy with match alone vs match × detection probability (OOF detection scores from Part 1); keep the better one.
    4. Thresholds: `tune_threshold` per language on the OOF search score kept in step 3 (match alone, or match × detection probability), with true complaints as yes and near-misses as no. The test cells use that same score.
    5. Final fit per encoder on all 198 clips.
    6. Test ranking: 150 queries × 50 test clips at ground-truth onsets; R@1, R@5, MRR per language and encoder, plus zero-shot; chance R@1 = 0.02.
    7. Test near-misses: pairwise accuracy and yes/no rates per language.
    8. End to end: candidates = detected acts on all 100 test videos from `predictions_videomae.csv`; `end_to_end_hits` per language.
    9. Bootstrap over test clips: R@1 interval vs 0.02; A vs zero-shot; A vs B; language vs language; pairwise accuracy interval vs 0.5. Repeated without `LEAK`.
    10. Search demo: one Derja test complaint through `search`, the top 5 printed with clip, onset and score, plus the yes/no.
  - **`## Checks`:** asserts that no test clip was in a training or tuning call; the predictions files have 500 rows each; every matching table has `en`, `fr`, `aeb` rows; thresholds came from CV (stored before any test cell ran); the scene groups file covers all 400 train clips.
- Test added to `tests/test_kaggle_notebooks.py`: `test_train_notebook_smoke` (skip if `DATA` is missing). It writes synthetic inputs to `tmp_path/features`: for all 500 clips, `clip` (512-d) and `videomae` (768-d) `.npz` with `len(step_times(duration))` rows, whose dumping steps from the onset on carry a fixed direction; `text/text_mclip.npz` and `text/text_nllb_clip.npz` for all 4,014 keys, true texts near their clip's direction; an `extract_stats.csv`. It runs `train.ipynb` with `O2_DATA=DATA`, `O2_CODE=<repo root>`, `O2_FEATURES=tmp_path/features`, `O2_WORK=tmp_path/work`, `O2_SMOKE=1`, `RETRAIN_DETECTION` forced on through `O2_RETRAIN=1`, and asserts the notebook ran without error and wrote both predictions files.

- [ ] **Step 1: Add `test_train_notebook_smoke` and run it to verify it fails**

Run: `python -m pytest tests/test_kaggle_notebooks.py -q -k train`
Expected: FAIL (notebook missing)

- [ ] **Step 2: Add `TRAIN_CELLS` to `kaggle/build_notebooks.py` and run the builder**

Run: `python kaggle/build_notebooks.py`
Expected: prints both notebook paths

- [ ] **Step 3: Run the notebook tests**

Run: `python -m pytest tests/test_kaggle_notebooks.py -q -rs`
Expected: all pass (the smoke run takes a few minutes on CPU)

- [ ] **Step 4: Commit**

```bash
git add kaggle/build_notebooks.py kaggle/train.ipynb tests/test_kaggle_notebooks.py
git commit -m "feat(kaggle): add detection and matching training notebook"
```

---

### Task 12: README and the Kaggle run guide

**Files:**
- Modify: `README.md` (add the `detection/`, `matching/`, `kaggle/` folders and a "Run on Kaggle" section)

**Interfaces:**
- Consumes: the dataset names and config settings fixed in Tasks 10–11.

The "Run on Kaggle" section, in order:
1. Make the three private datasets: `o2-data` (the listed folders of `DATA`), `o2-code` (`git archive -o o2-code.zip HEAD`), and later `o2-features`.
2. Run `extract_features.ipynb` on a T4 with internet on (weights download from Hugging Face; use "Save & Run All"). Download `o2-features.zip`, unzip it into `DATA/features/`, and upload it as `o2-features`.
3. Run `train.ipynb` once with `RETRAIN_DETECTION = True`; look at the pair contact sheet; set `SCENE_THR` and run again if the groups look wrong.
4. Download `WORK/detection/` into `DATA/detection/` and upload it as `o2-detection`, so later runs with `RETRAIN_DETECTION = False` reuse the frozen detector. Save both notebooks, with outputs, over the copies in `kaggle/`, then run `python -m pytest tests -q`.

- [ ] **Step 1: Write the README sections**

- [ ] **Step 2: Run the whole suite**

Run: `python -m pytest tests -q`
Expected: all pass (skips only for missing weights or data, named with `-rs`)

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: add detection, matching and kaggle run guide"
```
