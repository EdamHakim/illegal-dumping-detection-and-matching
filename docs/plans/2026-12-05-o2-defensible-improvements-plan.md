# O2 defensible improvements Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make every O2 choice and comparison defensible, and add two pre-declared experiments: a fused CLIP+VideoMAE
detector (E1) and NLLB-200 3.3B translation for Derja and French (E2).

**Architecture:** New logic goes into the tested modules (`detection/`, `matching/`), which the builder copies into
the notebooks. The notebook cells in `kaggle/build_notebooks.py` change to choose by stated rules on out-of-fold (OOF)
scores, add the third backbone and third text encoder, retune the yes/no thresholds on the top-ranked candidate with
raw scores, and add seed spread and an OOF bootstrap.

**Tech Stack:** Python 3.13, numpy, pandas, PyTorch, transformers 5.x, nbformat/nbclient, pytest.

**Spec:** `docs/plans/2026-12-05-o2-defensible-improvements-design.md`

## Global Constraints

- All code lives in notebook cells; notebook text never mentions the repo, `build_notebooks`, `%%writefile`, git or
  o2-code (`test_notebook_defines_all_code_itself` enforces it).
- Every new module-level function in `detection/*.py` and `matching/*.py` is automatically copied into the notebooks;
  keep imports inside those modules to numpy, pandas, torch and the standard library.
- Choices are made on OOF scores and saved before any test score is computed. Test cells only read frozen choices.
- Video features are not re-extracted; `clip` (512-d) and `videomae` (768-d) share the step grid, within ±1 step.
- After any builder change: `python kaggle/build_notebooks.py --force`, so `test_builder_matches_saved` passes.
- Commits: Conventional Commits, subject ≤ 72 chars, no co-author or attribution lines. Commit only when the user
  asks; the commit steps below run when the user has asked for the work to be committed.
- Test command for the whole suite: `python -m pytest -q` from the repo root.

## Review Focus

1. CLIP and VideoMAE feature lengths that differ by one step for the same video: fusion must truncate to the shorter,
   not fail or misalign. (Task 1 test.)
2. A detector probability of exactly 0 combined on the log scale: the score must stay finite, ranked last. (Task 2
   test.)
3. A language where no OOF query's top candidate is correct (or all are): the threshold must still come out finite,
   using `tune_threshold`'s one-sided fallback. (Task 2 test.)
4. Re-running the extract notebook with the previous `o2-features` attached: existing video features and text files
   must be kept as they are and not recomputed, and the new zip must hold old and new outputs. (Task 4 test.)
5. A complaint key whose English original is missing from the translations table: chrF must skip it, not crash.
   (Task 3 test.)

---

### Task 1: Fused detector features

**Files:**
- Modify: `detection/train.py` (new function at the end)
- Test: `tests/test_det_train.py`

**Interfaces:**
- Produces: `fuse_features(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> dict[str, np.ndarray]`: per clip,
  `np.concatenate([a[c][:n], b[c][:n]], axis=1)` with `n = min(len(a[c]), len(b[c]))`, float32.

- [ ] **Step 1: Write the failing tests**

```python
def test_fuse_features_concatenates_per_step():
    a = {"v1": np.ones((5, 3)), "v2": np.zeros((2, 3))}
    b = {"v1": np.full((5, 4), 2.0), "v2": np.ones((2, 4))}
    f = fuse_features(a, b)
    assert f["v1"].shape == (5, 7) and f["v1"].dtype == np.float32
    assert (f["v1"][:, :3] == 1).all() and (f["v1"][:, 3:] == 2).all()

def test_fuse_features_truncates_to_shorter():
    f = fuse_features({"v": np.ones((6, 2))}, {"v": np.ones((5, 3))})
    assert f["v"].shape == (5, 5)
```

- [ ] **Step 2: Run, expect FAIL** — `python -m pytest tests/test_det_train.py -k fuse -q` → ImportError /
  NameError on `fuse_features`.
- [ ] **Step 3: Implement `fuse_features` in `detection/train.py`.**
- [ ] **Step 4: Run, expect PASS** (same command).
- [ ] **Step 5: Commit** `feat(detection): fuse clip and videomae step features`.

---

### Task 2: Raw-score search and top-1 yes/no thresholds

**Files:**
- Modify: `matching/train.py` (`search`), `matching/metrics.py` (new `top1_table`, `combine_det`)
- Test: `tests/test_match_train.py` (update `test_search_sorted_and_threshold`), `tests/test_match_metrics.py` (create)

**Interfaces:**
- Produces:
  - `combine_det(score: np.ndarray, det_prob: np.ndarray) -> np.ndarray` in `matching/metrics.py`:
    `score + np.log(np.clip(det_prob, 1e-6, 1.0))`.
  - `top1_table(d: pd.DataFrame, col: str = "score") -> pd.DataFrame` in `matching/metrics.py`. Input: rows of
    `query, clip_id, lang, kind, candidate, <col>` (the OOF frame). Output: one row per query with columns
    `query, lang, top, correct`, where `top` is the highest `<col>` among that query's candidates and `correct` is
    `kind == "true"` and the top candidate equals `clip_id`.
  - `search(...)` keeps its signature, but `score` is now raw (`scale × cosine`), combined with
    `combine_det(raw, candidates.det_prob)` when `use_det`. `yes` is `table.score.iloc[0] >= thresholds[lang]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_combine_det_finite_at_zero():
    s = combine_det(np.array([1.0, 1.0]), np.array([0.0, 1.0]))
    assert np.isfinite(s).all() and s[0] < s[1] and s[1] == 1.0

def test_top1_table_marks_correct_only_for_true_complaints():
    d = pd.DataFrame({"query": ["a", "a", "b", "b", "c", "c"], "clip_id": ["v1", "v1", "v1", "v1", "v2", "v2"],
                      "lang": "en", "kind": ["true", "true", "near", "near", "true", "true"],
                      "candidate": ["v1", "v2", "v1", "v2", "v1", "v2"], "score": [3, 1, 3, 1, 5, 2]})
    t = top1_table(d).set_index("query")
    assert t.correct.to_dict() == {"a": True, "b": False, "c": False}
    assert t.top.to_dict() == {"a": 3, "b": 3, "c": 5}

def test_threshold_from_top1_when_none_correct():
    t = top1_table(pd.DataFrame({"query": ["a"], "clip_id": ["v1"], "lang": "aeb", "kind": "true",
                                 "candidate": ["v2"], "score": [4.0]}))
    assert np.isfinite(tune_threshold(t.top[t.correct], t.top[~t.correct]))
```

  In `tests/test_match_train.py`, change `test_search_sorted_and_threshold` so it asserts the table's `score` equals
  the raw `score(...)` output (no sigmoid), and add a case with `use_det=True` where a candidate with `det_prob` 0
  ranks last with a finite score.

- [ ] **Step 2: Run, expect FAIL** — `python -m pytest tests/test_match_metrics.py tests/test_match_train.py -q`.
- [ ] **Step 3: Implement** `combine_det`, `top1_table` and the new `search` body.
- [ ] **Step 4: Run, expect PASS** (same command).
- [ ] **Step 5: Commit** `feat(matching): decide yes/no on raw top-1 scores`.

---

### Task 3: Translation helpers and chrF

**Files:**
- Modify: `matching/text.py` (constant `NLLB33_REPO`, new `english_texts`), `matching/metrics.py` (new `chrf`)
- Test: `tests/test_match_text.py` (create), `tests/test_match_metrics.py`

**Interfaces:**
- Produces:
  - `NLLB33_REPO = "facebook/nllb-200-3.3B"` and `NLLB_ENCODERS = {"nllb_clip": NLLB_REPO, "nllb33_clip": NLLB33_REPO}`
    in `matching/text.py`.
  - `english_texts(comp: pd.DataFrame, translate_fn) -> pd.DataFrame` in `matching/text.py`: columns
    `key, lang, text, english`; English rows copied, `fr`/`aeb` rows from `translate_fn(list_of_texts, lang)`, in
    `comp` order.
  - `chrf(hyps: list[str], refs: list[str], n: int = 6, beta: float = 2.0) -> float` in `matching/metrics.py`:
    corpus-level chrF on 0–100. Spaces removed, character n-grams for orders 1..n, precision and recall averaged over
    orders, F-beta of those averages.
  - `chrf_table(tr: pd.DataFrame) -> pd.Series` in `matching/metrics.py`: chrF per language (`fr`, `aeb`) of
    `tr.english` against the English original, found by replacing the key's last `|lang` part with `|en`. Keys whose
    original is missing are skipped.

- [ ] **Step 1: Write the failing tests**

```python
def test_english_texts_translates_only_fr_and_aeb():
    comp = pd.DataFrame({"key": ["k1|en", "k1|fr", "k1|aeb"], "lang": ["en", "fr", "aeb"], "text": ["a", "b", "c"]})
    tr = english_texts(comp, lambda t, l: [f"{l}:{x}" for x in t])
    assert tr.english.tolist() == ["a", "fr:b", "aeb:c"]

def test_chrf_bounds():
    assert chrf(["the cat"], ["the cat"]) == pytest.approx(100.0)
    assert chrf(["xyz"], ["abc"]) == 0.0
    assert 0 < chrf(["the cat sat"], ["the cat sits"]) < 100

def test_chrf_table_skips_missing_original():
    tr = pd.DataFrame({"key": ["v|true|1|en", "v|true|1|fr", "w|true|1|fr"], "lang": ["en", "fr", "fr"],
                       "english": ["a bag", "a bag", "x"]})
    assert chrf_table(tr)["fr"] == pytest.approx(100.0)
```

- [ ] **Step 2: Run, expect FAIL** — `python -m pytest tests/test_match_text.py tests/test_match_metrics.py -q`.
- [ ] **Step 3: Implement** the three functions and the constants.
- [ ] **Step 4: Run, expect PASS** (same command).
- [ ] **Step 5: Commit** `feat(matching): add nllb 3.3b translator and chrf`.

---

### Task 4: Extract notebook: reuse previous features, add nllb33_clip

**Files:**
- Modify: `kaggle/build_notebooks.py` (`EXTRACT_CELLS`)
- Test: `tests/test_kaggle_notebooks.py`

**Interfaces:**
- Consumes: `english_texts`, `NLLB_ENCODERS` (Task 3).
- Produces: in `features/text/`: `text_nllb33_clip.npz` and `translations_nllb33.csv`. The existing
  `translations.csv` stays the nllb_clip one. Translation file name per encoder:
  `{"nllb_clip": "translations.csv", "nllb33_clip": "translations_nllb33.csv"}`.

Cell changes:
- Config: `PREV_FEATURES = find_input("O2_PREV_FEATURES", "extract_stats.csv", "o2-features")`; `TEXT_ENCODERS` env
  default becomes `"mclip,nllb_clip,nllb33_clip"`. Right after the config, if `PREV_FEATURES` exists, copy it into
  `FEATURES` (`shutil.copytree(..., dirs_exist_ok=True)`) and print how many files were reused.
- Video cell: `extract_all` already skips videos whose file exists. The stats table must start from the reused
  `FEATURES / "extract_stats.csv"` when `WORK / "extract_stats.csv"` does not exist yet. Otherwise the cell would
  overwrite the copied speed table with an empty one: no video is extracted in a text-only run, so `stats` is empty.
- Complaint cell: each encoder runs only if `TEXT / f"text_{e}.npz"` is missing. The NLLB part loops over
  `NLLB_ENCODERS`, loads each model with `dtype=torch.float16` on CUDA (float32 on CPU), builds the table with
  `english_texts`, saves its translations file and CLIP text vectors, frees the model (`del`, `torch.cuda.empty_cache()`),
  and displays the first Derja rows.
- Models are loaded where they are needed, not as a side effect of another encoder's block. Today the QVH cell uses
  `st_model` and `cm, cp`, which only exist because the complaint cell made them. Once a complaint encoder can be
  skipped, the QVH cell would raise a NameError. Each block that needs the mclip model or CLIP loads it if it is not
  loaded yet (a small `if "cm" not in globals()` style guard).
- QVH cell: each file is written only if missing; `nllb33_clip` needs no QVH file (it reuses `text_qvh_clip`).
- Risk: the 3.3B checkpoint is about 17.6 GB in float32 and is cast to float16 while loading. If it cannot load on
  Kaggle (disk or RAM), the pre-declared fallback is `facebook/nllb-200-distilled-1.3B` under the same encoder name. The
  notebook prints which one was used, and the defence states it.
- Markdown: the intro table lists `text_nllb33_clip.npz` and `translations_nllb33.csv`. "How to run" says: attach
  `o2-features` too to reuse what exists, so only missing outputs are computed, then upload the new zip as a new
  version of `o2-features`.

- [ ] **Step 1: Write the failing test** `test_extract_reuses_previous_features(tmp_path)`. Build a previous-features
  folder from 2 smoke videos' real feature files plus a `text/text_mclip.npz` whose vectors are all 7.0 for the smoke
  keys. Run the extract notebook with `O2_PREV_FEATURES` set to it, `O2_SMOKE=1` and `O2_TEXT_ENCODERS=mclip`. The
  previous folder also holds an `extract_stats.csv` with 2 marker rows. Assert that `features/text/text_mclip.npz`
  still holds the 7.0 vectors, that `features/extract_stats.csv` still has exactly the 2 marker rows (kept, not
  emptied), and that the zip contains `text/text_mclip.npz`. Add `test_extract_qvh_cell_loads_clip_itself`, built
  like `test_qvh_cell_encodes_query_column`. It runs the QVH cell with no `cm`/`cp`/`st_model` in the namespace and
  stand-in loaders, and asserts that it encodes the queries without a NameError. Skip when `DATA` is missing. Only the CLIP and VideoMAE weights are needed;
  the mclip model is never loaded because its file exists.
- [ ] **Step 2: Run, expect FAIL** — `python -m pytest tests/test_kaggle_notebooks.py -k reuses -q` (the vectors are
  overwritten or `O2_PREV_FEATURES` is ignored).
- [ ] **Step 3: Implement** the cell changes above; rebuild with `python kaggle/build_notebooks.py --force`.
- [ ] **Step 4: Run, expect PASS** — `python -m pytest tests/test_kaggle_notebooks.py -q`.
- [ ] **Step 5: Commit** `feat(kaggle): reuse previous features, add nllb 3.3b text`.

---

### Task 5: Train notebook, Part 1: fusion, detector by OOF, OOF bootstrap, seed spread

**Files:**
- Modify: `kaggle/build_notebooks.py` (`TRAIN_CONFIG`, Part 1 cells)
- Test: `tests/test_kaggle_notebooks.py` (`test_train_notebook_smoke`)

**Interfaces:**
- Consumes: `fuse_features` (Task 1).
- Produces for Task 6: `BACKBONES = ["clip", "videomae", "fusion"]`. `DET` is chosen as
  `max(BACKBONES, key=lambda bb: choice[bb]["oof_f1"])` right after the head cell and printed. `SEEDS` is
  `[0, 1, 2]` (smoke `[0, 1]`).

Cell changes:
- Config: drop `DET = "videomae"`; add `SEEDS`.
- Data cell: load `clip` and `videomae` from disk, then `feats["fusion"] = fuse_features(feats["clip"], feats["videomae"])`.
  The length check loops over the two disk backbones.
- Head cell: per backbone, retrain when `RETRAIN_DETECTION` or `PREV / f"cv_{bb}.json"` is missing (so an old PREV
  without fusion still works). After the loop, set `DET` and print `"Detector the matcher searches (best OOF F1):"`.
- Test-results cell: `models` already loops over `BACKBONES`. Generalise `contest_frame(p, L)` to take the label frame.
- Bootstrap cell: the pair list adds `("head_fusion", "head_videomae")` and `("head_fusion", "head_clip")`, then a
  second table runs the same pairs over the 400 train videos' OOF rows (`split == "train"` in `predictions_*.csv`)
  with `contest_frame(preds[bb], train.set_index("clip_id"))`.
- New cell after the bootstrap, "Seed spread". For each backbone, refit with each seed in `SEEDS` using the frozen
  `cfg, tau, shift`, then decide on the test curves. Report test F1 at Δt = 5 s as mean ± sd per backbone. Seed 0
  reuses the head already fitted.
- Markdown: the bootstrap section states that the OOF comparison reuses the predictions the settings were chosen on,
  a bias shared by every model. The seed section says the choices were frozen at seed 0. The head section names the
  fusion backbone and the rule for `DET`.

- [ ] **Step 1: Update the failing smoke assertions** in `test_train_notebook_smoke`: `predictions_fusion.csv`
  exists. Then add `test_train_selects_detector_by_oof`, which execs nothing heavy: it asserts that the built train
  notebook's source contains no line assigning `DET = "` and that a code cell contains
  `max(BACKBONES, key=lambda bb: choice[bb]["oof_f1"])`.
- [ ] **Step 2: Run, expect FAIL** — `python -m pytest tests/test_kaggle_notebooks.py -k "train" -q`.
- [ ] **Step 3: Implement** the cell changes; rebuild with `--force`.
- [ ] **Step 4: Run, expect PASS** (same command; the smoke run takes several minutes).
- [ ] **Step 5: Commit** `feat(kaggle): fused detector, oof bootstrap, seed spread`.

---

### Task 6: Train notebook, Part 2: nllb33, main encoder by OOF, top-1 thresholds, chrF, seed spread

**Files:**
- Modify: `kaggle/build_notebooks.py` (`TRAIN_CONFIG`, Part 2 cells)
- Test: `tests/test_kaggle_notebooks.py` (`_synthetic_inputs`, `test_train_notebook_smoke`)

**Interfaces:**
- Consumes: `combine_det`, `top1_table`, new `search` (Task 2); `chrf_table` (Task 3); `DET`, `SEEDS` (Task 5).
- Produces: `matching_choices.json` with the shape
  `{"main_text": str, "det": str, "encoders": {e: {"qvh", "alpha", "use_det", "thresholds"}}}`.

Cell changes:
- Config: `TEXT_ENCODERS = ["mclip", "nllb_clip", "nllb33_clip"]`; drop `MAIN_TEXT = "mclip"`.
- Data cell: `QVH_TEXT` gains `"nllb33_clip": "text_qvh_clip"`. `sig` is removed if unused.
- New cell after the data cell, "Translation quality (train complaints)": for each translations file present
  (`translations.csv` → nllb_clip, `translations_nllb33.csv` → nllb33_clip), keep train keys and display
  `chrf_table` per language. The markdown says this compares each translator's English with the English originals the
  complaints were translated from.
- CV cell: after `PRE` and `ALPHA`, set
  `MAIN_TEXT = max(TEXT_ENCODERS, key=lambda e: cv[(e, "qvh" if PRE[e] else "mivia only")].mean())` and print it.
- Threshold cell: `with_p` uses raw `d.score`, plus `combine_det` with the detector's OOF probability when `use_det`.
  `evaluate` returns the mean OOF R@1 and the balanced accuracy of the top-1 decision. Per language,
  `tune_threshold(t.top[t.correct], t.top[~t.correct])` on `top1_table(d, "p")`, and the yes/no is `t.top >= thr`.
  The table column is renamed `"top-1 yes/no bal. acc"`.
- CV cell: QVH pretraining is cached by QVH text file. `nllb_clip` and `nllb33_clip` both read `text_qvh_clip`,
  so they share one `pretrain_qvh` run instead of repeating it.
- Final/test cell: test scores are raw (`score(...)`, plus `combine_det` when `USE_DET`). `CHOICES` uses the new JSON
  shape, written before any test score. Add a per-language test table of the top-1 decision. Score *all* test
  complaints (true and near-miss) against the 50 test clips, build `top1_table`, and report "yes when the top clip is
  right" (`correct` rows) and "no otherwise" (the rest). Near-miss complaints must be in the table, since they are
  half of the negatives the threshold was tuned on.
- Near-miss cell: raw scores (pairwise accuracy does not change). Drop the old "yes on true / no on near-miss" columns,
  since those thresholds now mean top-1 decisions.
- End-to-end and demo cells: unchanged apart from the new `search`.
- New cell "Seed spread (matching)": refit each encoder's final matcher with each seed in `SEEDS` using its frozen
  choices. Report test R@1 per language as mean ± sd. Seed 0 reuses `final`. Where QVH pretraining was kept, every
  seed starts from the same seed-0 pretrained weights, so the spread measures the MIVIA fit. The markdown says so.
- Checks cell: the `CHOICES` assertion uses the new shape; `MAIN_TEXT in TEXT_ENCODERS`.
- Markdown: the CV section states the main-encoder rule. The threshold section explains the top-1 rule and raw
  scores. The Part 2 intro names the three text encoders.

- [ ] **Step 1: Write the failing test changes.** `_synthetic_inputs` also writes `text_nllb33_clip.npz` (same
  embeddings), `text/translations.csv` and `text/translations_nllb33.csv` (English copied for every key).
  `test_train_notebook_smoke` asserts that `ch["main_text"] in ch["encoders"]`, that
  `set(ch["encoders"]) == {"mclip", "nllb_clip", "nllb33_clip"}`, that every `alpha in (0.25, 0.5, 1.0)`, that
  `ch["det"] in ("clip", "videomae", "fusion")`, and that every threshold is finite. Add
  `test_threshold_cell_uses_top1_rule`: a source check that the built threshold cell calls `top1_table` and no longer
  calls `sig(`. The raw-score behaviour itself is pinned by the Task 2 unit tests.
- [ ] **Step 2: Run, expect FAIL** — `python -m pytest tests/test_kaggle_notebooks.py -k smoke -q`.
- [ ] **Step 3: Implement** the cell changes; rebuild with `--force`.
- [ ] **Step 4: Run, expect PASS** — `python -m pytest -q` (whole suite).
- [ ] **Step 5: Commit** `feat(kaggle): pick main encoder by oof, top-1 thresholds`.

---

### Task 7: Final check

- [ ] Run `python -m pytest -q`; expect all pass. Compare the count with the 166 before this plan.
- [ ] Self-review the whole diff (`git diff 9df3e71..HEAD`) against the spec and this plan's Review Focus. Record
  any ruling in the ledger.
- [ ] Tell the user the run order: (1) extract notebook with `o2-data` and `o2-features` attached, Internet on, T4;
  (2) upload the zip as a new version of `o2-features`; (3) train notebook. Expect it to take about 40–50 min:
  detection CV grows from 2 to 3 backbones, matching CV from 2 to 3 encoders, plus the seed refits.
