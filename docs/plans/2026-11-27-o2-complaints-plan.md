# O2 Complaints Generation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `Data/Module 5/O2/complaints/complaints.jsonl`: AI-drafted citizen complaints (true, extra phrasings, near-misses) for the 250 MIVIA-IWDD-500 dumping clips, in English, French and Derja, with the 50 test clips hand-checked.

**Architecture:** Small tested Python modules make one contact sheet per clip and validate/merge/review the texts. The texts themselves are drafted and translated by Claude helper agents in this session, reading the contact sheets and following fixed prompt files; they write batch jsonl files that the merge step combines and the validator checks. A notebook shows the result and ends with asserts.

**Tech Stack:** Python 3.13, OpenCV 4.13 (installed), pandas, pytest, nbformat/nbclient (as in O1). No new dependencies.

**Spec:** `Act Phase/Module 5/O2/docs/plans/2026-11-27-o2-complaints-design.md`

## Global Constraints

- Code root: `D:\Everything\ESPRIT\4IA\DL project\Act Phase\Module 5\O2` (all paths below are relative to it). Data and outputs: `D:\Everything\ESPRIT\4IA\DL project\Data\Module 5\O2` via `paths.DATA`; env `O2_DATA` overrides. Never write outputs into the repo.
- MIVIA input: `DATA/MIVIA-IWDD-500/{train,test}/{videos,labels}/vidNNNN.{mp4,json}`. Label: `label` ("true"/"false"), `timestamp` (onset, integer s, −1 for normal), `metadata.{duration, frame_rate, event_type, time_of_day, lighting}`.
- Original labels are never edited; corrections live in `DATA/MIVIA-IWDD-500/labels_fixes.json` (`{"vid0481": {"timestamp": <s>, "note": "..."}}`).
- Counts: 200 train + 50 test dumping clips. Train: 4 phrasings of the true complaint + 2 near-misses = 6 English texts; test: 1 + 2 = 3. Total English 1,350; × 3 langs (`en`, `fr`, `aeb`) = **4,050 rows**.
- Row schema: `clip_id, split, kind ("true"|"near_miss_1"|"near_miss_2"), phrasing (1–4 for true, null otherwise), lang, text, attrs, changed_field, old, new, checked`.
- `attrs` keys (fixed): `vehicle` (none|car|van|pickup|truck|motorbike|cart|other), `vehicle_colour` (string, "unknown", or null when vehicle is none), `people` (int ≥ 1 or "unknown"), `on_foot` (bool: true = the person arrived and left on foot, no vehicle involved), `waste` (bags|rubble|furniture|boxes|tyres|mixed|other|unknown), `motion` (static|dynamic, copied from metadata `event_type`), `scene` (≤ 12 words), `time_of_day` (day|night, copied from metadata).
- Near-miss `changed_field` ∈ {vehicle, vehicle_colour, people, waste}; never a field whose value is "unknown" or null. `vehicle`, `vehicle_colour` and `on_foot` are linked, so a `vehicle` change is one move that may also set the linked fields (none→truck sets `vehicle_colour` and `on_foot = false`; truck→none sets `vehicle_colour = null`, `on_foot = true`). `old`/`new` are dicts of every key the move changed (e.g. `{"vehicle": "none", "vehicle_colour": null, "on_foot": true}`); for the other fields they hold just that one key. `on_foot` is never changed on its own. `near_miss_1` and `near_miss_2` of a clip change different fields.
- Attr consistency (every row): `vehicle == "none"` ⇔ `vehicle_colour is null` ⇔ `on_foot`.
- Clip lengths are 2.9–79.83 s (87 of the 250 dumping clips fall outside 5–20 s); 73 onsets are within 2 s of the start or 3 s of the end. vid0481's label onset (17) is past its end (14.06 s).
- Clock times ("11:30") are also rejected on purpose: the design wants vague times only ("last night").
- Texts must not contain a clip id, a seconds timestamp, or "static/dynamic dumping", in any language: the leak check also covers French (`secondes?`, `\d{1,2}h\d{2}`, "dépôt statique/dynamique") and Arabic (`ثانية|ثواني|ثوان`).
- Re-runs never edit a batch file: a re-drafted or re-translated clip goes to `DATA/complaints/drafts/fix_<NN>.jsonl`, and `merge` lets `fix_*` rows replace every batch row of that clip and language (later `fix_` number wins).
- Commits: Conventional Commits; no Claude co-author lines. Commit `.gitignore` blocking mp4, jpg, png, jsonl, csv, parquet, zip, `__pycache__/`, `.ipynb_checkpoints/`.

## Review Focus

1. Night / low-light clips where colour, count or waste cannot be seen → drafter writes "unknown"; validator rejects a near-miss on an unknown field (Task 3 test `test_near_miss_on_unknown_field_rejected`).
2. Onset at 0 s or within 3 s of the clip end, clips from 2.9 s to 79.83 s → still 8 distinct, sorted, in-range frame times; onset outside `[0, duration)` raises naming the clip (Task 2 tests). vid0481 is fixed (Task 4) before any sheet is made.
3. Derja accidentally produced in Latin script (Arabizi) or as MSA-only boilerplate → validator requires ≥ 80 % Arabic-script letters in `aeb` rows (Task 3 test `test_aeb_must_be_arabic_script`).
4. Metadata duration/fps disagreeing with the real file → `contact_sheet` uses OpenCV's frame count and fps, and raises naming the clip if the file can't be read (Task 2 test `test_unreadable_video_names_clip`).
5. Leak regex false positives on normal text like "2 men" or "around 11" → only seconds patterns (`\d+\s?(s|sec|secs|seconds)\b`) and `\d{1,2}:\d{2}` (seconds stamps and clock times, both unwanted) count (Task 3 test `test_leak_regex_ignores_counts`).
6. Near-miss on linked attrs (on foot → came by truck) → one `vehicle` move with dict `old`/`new`; rows that break attr consistency are rejected (Task 3 tests `test_vehicle_move_sets_linked_fields`, `test_attr_consistency`).
7. Re-running a clip leaves its old rows in the batch file → `fix_*` files override them in `merge` instead of raising a duplicate error (Task 3 test `test_merge_fix_overrides_batch`).
8. Review CSV resaved by Excel as ANSI → Arabic lost; `apply_review` reads `utf-8-sig` and re-runs the Arabic-script check, raising on any `aeb` row that fails (Task 7 test `test_apply_rejects_mangled_arabic`).

---

### Task 1: Repo, paths and label loader

**Files:**
- Create: `.gitignore`, `paths.py`, `complaints/__init__.py`, `complaints/labels.py`, `README.md` (short: what O2 is, where data lives, how to run tests)
- Test: `tests/test_labels.py`

**Interfaces:**
- Produces: `paths.DATA: Path`; `complaints.labels.load_labels(split: str | None = None) -> pandas.DataFrame` with columns `clip_id, split, label (bool), onset (float, NaN for normal), duration, frame_rate, event_type, time_of_day, lighting, video_path`, fixes from `labels_fixes.json` applied (missing file = no fixes).

- [ ] **Step 1:** `git init` in the code root, add `.gitignore` (Global Constraints). The user creates the GitHub remote later.
- [ ] **Step 2: Write failing tests**

```python
def test_counts():
    df = load_labels()
    assert len(df) == 500
    assert df.groupby("split").label.sum().to_dict() == {"train": 200, "test": 50}

def test_normal_has_no_onset():
    df = load_labels()
    assert df.loc[~df.label, "onset"].isna().all()

def test_fix_applied(tmp_path, monkeypatch):
    # temp DATA: copy only the label jsons (not the videos) + a fixes file
    for f in (paths.DATA / "MIVIA-IWDD-500").glob("*/labels/*.json"):
        dst = tmp_path / "MIVIA-IWDD-500" / f.relative_to(paths.DATA / "MIVIA-IWDD-500")
        dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy(f, dst)
    (tmp_path / "MIVIA-IWDD-500" / "labels_fixes.json").write_text('{"vid0481": {"timestamp": 7, "note": "t"}}')
    monkeypatch.setattr(labels, "DATA", tmp_path)  # load_labels reads labels.DATA at call time
    assert load_labels().set_index("clip_id").loc["vid0481", "onset"] == 7.0
```
`load_labels` must read `DATA` at call time (module-level `from paths import DATA` in `labels.py`, used inside the function), so the monkeypatch works.
If the train/test dumping counts are not 200/50, stop and report: the design's numbers depend on them.

- [ ] **Step 3:** Implement `paths.py` (copy O1's pattern, env `O2_DATA`) and `load_labels`.
- [ ] **Step 4:** `python -m pytest tests -q` → PASS.
- [ ] **Step 5:** Update O1's CLAUDE.md line "Don't suggest O2 work unless asked" → O2 has started (2026-11-27), O2 code lives in `Act Phase/Module 5/O2`. Commit it in O1's own repo: `docs: note that O2 work has started`.
- [ ] **Step 6:** Commit `feat(complaints): add MIVIA label loader`.

### Task 2: Contact sheets

**Files:**
- Create: `complaints/frames.py`, `scripts/make_contact_sheets.py`
- Test: `tests/test_frames.py`

**Interfaces:**
- Consumes: `load_labels`.
- Produces: `frame_times(duration: float, onset: float, fps: float) -> list[float]` (8 times, each on a different frame: `round(t * fps)` distinct); `contact_sheet(video: Path, onset: float, out: Path) -> Path` (JPEG, 4×2 grid, each tile ≤ 480 px wide, stamped `t=…s`); script writes `DATA/complaints/frames/<clip_id>.jpg` for every dumping clip, skipping existing files.

- [ ] **Step 1: Write failing tests**

```python
@pytest.mark.parametrize("dur,onset,fps", [(5.77, 4, 30), (20.0, 0, 25), (10.0, 9, 25), (6.0, 3, 30), (2.9, 1, 23.98), (2.9, 2, 23.98), (79.83, 70, 30), (79.83, 79, 30)])
def test_frame_times_valid(dur, onset, fps):
    t = frame_times(dur, onset, fps)
    assert len(t) == 8 and t == sorted(t)
    assert len({round(x * fps) for x in t}) == 8
    assert 0 <= t[0] and t[-1] <= dur - 1 / fps

@pytest.mark.parametrize("onset", [14.06, 17, -1])
def test_frame_times_onset_out_of_clip_raises(onset):
    with pytest.raises(ValueError):
        frame_times(14.06, onset, 23.98)

def test_frame_times_layout():
    t = frame_times(20.0, 8, 25)
    assert sum(x < 8 for x in t) == 2 and sum(8 <= x <= 11 for x in t) == 4

def test_unreadable_video_names_clip(tmp_path):
    bad = tmp_path / "vid9999.mp4"; bad.write_bytes(b"x")
    with pytest.raises(ValueError, match="vid9999"):
        contact_sheet(bad, 1.0, tmp_path / "o.jpg")

def test_real_sheet(tmp_path):
    out = contact_sheet(DATA / "MIVIA-IWDD-500/train/videos/vid0001.mp4", 4, tmp_path / "s.jpg")
    assert out.exists() and cv2.imread(str(out)).shape[1] <= 4 * 480
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Layout rule when the onset is near an edge: keep 8 distinct times by shifting the missing before/after frames into the other side (clip to `[0, duration − 1/fps]`). Duration and fps come from OpenCV, not the label.
- [ ] **Step 4:** Tests PASS. Commit `feat(complaints): add contact sheets for dumping clips`.
- [ ] **Step 5:** Do Task 4 (vid0481 fix) now, then run the script; expect 250 JPEGs. The script raises on an out-of-clip onset rather than skipping it.

### Task 3: Validator and merge

**Files:**
- Create: `complaints/check.py`
- Test: `tests/test_check.py`

**Interfaces:**
- Produces: `validate(rows: list[dict], labels: DataFrame) -> list[str]` (empty = valid; each message names clip_id); `merge(batch_dir: Path) -> list[dict]` reading every `*.jsonl` in `batch_dir`: within the non-`fix_` files one clip/kind/phrasing/lang appears once (duplicate → `ValueError`); then each `fix_*` file, in number order, replaces all rows of the clip+lang pairs it contains; `write_jsonl(rows, path)` / `read_jsonl(path)`.

- [ ] **Step 1: Write failing tests** (build rows with a small fixture helper `make_rows(clip, split)`):

```python
def test_valid_set_passes(): assert validate(make_rows(...), labels) == []
def test_count_per_split(): # train clip missing a phrasing -> message with clip id
def test_near_miss_changes_one_field(): # near-miss attrs differ from true attrs in exactly the keys of `new`; near-miss attrs[k] == new[k], true attrs[k] == old[k]; old != new; `changed_field` in `new`
def test_near_misses_change_different_fields(): # near_miss_1 and near_miss_2 both changing waste -> error
def test_near_miss_on_unknown_field_rejected(): # vehicle_colour "unknown" as changed_field -> error
def test_vehicle_move_sets_linked_fields(): # on foot -> "truck, white": changed_field "vehicle", old/new dicts with vehicle, vehicle_colour, on_foot -> valid; same change with only "vehicle" in new -> error
def test_on_foot_alone_rejected(): # changed_field "on_foot" -> error
def test_attr_consistency(): # vehicle "none" with colour "red"; vehicle "van" with colour null; vehicle "van" with on_foot true -> each error
def test_unknown_people_and_waste_allowed(): # people "unknown", waste "unknown" -> valid; people 0 -> error
def test_phrasings_share_attrs():
def test_time_of_day_and_motion_match_metadata(): # motion "static" on a "dynamic dumping" clip -> error
def test_leak_detected(): # "vid0123", "at 4 seconds", "00:04", "around 11:30", "static dumping", fr "4 secondes", fr "vers 23h30", aeb "٤ ثواني" -> each flagged
def test_leak_regex_ignores_counts(): # "2 men", "around 11 last night" -> no error
def test_aeb_must_be_arabic_script(): # Latin "ra9el hbat" in aeb -> error
def test_translations_match_english_keys(): # every en row has fr and aeb rows with same clip/kind/phrasing
def test_translations_copy_fields(): # fr row whose attrs, changed_field, old or new differ from its en row -> error
def test_merge_duplicate_raises(tmp_path): # same row in en_01 and en_02 -> ValueError
def test_merge_fix_overrides_batch(tmp_path): # en_01 has vid0001 rows, fix_01 has new vid0001 en rows -> only fix rows kept, other clips untouched
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Total-count check: 4,050 rows for the full set; `validate` on a subset checks per-clip counts only for clips present.
- [ ] **Step 4:** PASS.
- [ ] **Step 5:** Commit `feat(complaints): add complaint validator and merge`.

### Task 4: Fix vid0481 onset (run between Task 2 Step 4 and Step 5)

**Files:**
- Create: `DATA/MIVIA-IWDD-500/labels_fixes.json`
- Test: add `test_onsets_inside_clip` to `tests/test_labels.py` (every dumping onset, after fixes, is in `[0, duration)`; today only vid0481 fails: onset 17 vs 14.06 s)

- [ ] **Step 1:** Make a dense sheet for vid0481 (16 frames, whole clip) with `contact_sheet`-style code in a throwaway cell; read it and find the first frame where the waste leaves the person/vehicle.
- [ ] **Step 2:** Write `test_onsets_inside_clip`; run → FAIL on vid0481.
- [ ] **Step 3:** Write the fix with a one-line `note` saying what is seen at the new onset and the original value.
- [ ] **Step 4:** `python -m pytest tests -q` → PASS. Commit `test(complaints): check onsets lie inside the clip` (the fixes file itself is data, not committed).

### Task 5: Prompts and a 5-clip pilot

**Files:**
- Create: `complaints/prompts/draft_en.md`, `complaints/prompts/translate.md`

**Interfaces:**
- Produces: batch files `DATA/complaints/drafts/en_<NN>.jsonl` and `DATA/complaints/drafts/tr_<NN>.jsonl`, rows in the Global Constraints schema, `checked = false`.

- [ ] **Step 1:** Write `draft_en.md`. It gives the agent: the clip's contact sheet path, `split`, `time_of_day`, `motion` (from `event_type`; both copied into attrs, never guessed), the attrs schema with allowed values, and the rules — first fill `attrs` from what is visible ("unknown" when not), then write the complaint(s) from attrs as a neighbour would (first person, past tense, vague time matching day/night, 1–4 sentences, varied length and certainty, hedge unclear details, mention a visible landmark only if one is visible); train clips get 4 phrasings with the same facts and different wording; then 2 near-misses, changing different fields, each changing one allowed field to a value the frames contradict, preferring vehicle/colour, waste, people; a vehicle change (incl. on foot ↔ vehicle) sets the linked fields and records `old`/`new` as dicts (Global Constraints); never the clip id, seconds, clock times, or the event_type words.
- [ ] **Step 2:** Write `translate.md`: translate each English row to French and to Tunisian Derja in Arabic script (natural spoken Derja, not MSA), keep every detail and hedge, copy all other fields.
- [ ] **Step 3:** Pilot: one agent drafts 5 clips (3 train, 2 test; at least one night + low-light clip, one on-foot clip, and one clip under 5 s or over 20 s) and translates them. Run `validate` → no errors.
- [ ] **Step 4:** Show the user the 5 clips' English texts and the Derja for one clip; adjust the prompts on their feedback before the full run. If the user judges the Derja poor, stop and plan the NLLB-200 (`aeb_Arab`) fallback with them before Task 6 (new dependency).
- [ ] **Step 5:** Commit `feat(complaints): add drafting and translation prompts`.

### Task 6: Full drafting and translation run

- [ ] **Step 1:** Dispatch helper agents in batches of 25 clips (10 batches), each with `draft_en.md`; then translation agents per batch with `translate.md`.
- [ ] **Step 2:** `rows = merge(DATA/complaints/drafts)`; `validate(rows, labels)`. For each error, re-run only that clip's draft (then its translations) or only its translation, writing to the next `fix_<NN>.jsonl`; repeat until empty.
- [ ] **Step 3:** `write_jsonl(rows, DATA/complaints/complaints.jsonl)`; expect 4,050 rows.

### Task 7: Review of the 50 test clips

**Files:**
- Create: `complaints/review.py`
- Test: `tests/test_review.py`

**Interfaces:**
- Consumes: `read_jsonl`, `write_jsonl`, `validate`.
- Produces: `build_review(rows, frames_dir: Path, out_dir: Path) -> tuple[Path, Path]` writing `review.html` (per test clip: contact sheet + its 9 texts, read-only) and `review.csv` (`clip_id, kind, lang, attrs, text, ok`; `attrs` shown read-only, `ok` blank; written UTF-8 with BOM); `apply_review(rows, csv: Path) -> tuple[list[dict], list[str]]`: reads `utf-8-sig`; for `ok` in {y, yes, 1} replaces `text` with the CSV text and sets `checked = True`; `ok = redraft` means a fact is wrong (text no longer matches `attrs`/`old`/`new`) and returns that clip id in the redraft list instead of editing; every row of a clip with any `redraft` row is skipped (the whole clip is redrafted); raises if a CSV row matches no jsonl row, or if an `aeb` text fails the Arabic-script check (Excel saved it as ANSI). Rule for the reviewer: fix wording in `text`; a wrong fact → `redraft`, never a hand edit of the fact.

- [ ] **Step 1: Write failing tests**: `test_review_lists_only_test_clips` (150 en rows → 450 CSV rows for 50 clips), `test_apply_sets_checked_and_text`, `test_apply_unknown_row_raises`, `test_unchecked_rows_untouched`, `test_apply_redraft_returns_clip` (one row `redraft`, another row of the same clip `y` → both untouched, clip id returned), `test_apply_rejects_mangled_arabic` (`aeb` text "????" → raises).
- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement (pandas CSV, plain HTML with `<img>` relative paths). **Step 4:** PASS. Commit `feat(complaints): add test-set review sheet`.
- [ ] **Step 5:** Build the review in `DATA/complaints/review/`; the user edits `review.csv` in Excel and saves as "CSV UTF-8" (plain "CSV" destroys the Arabic; `apply_review` catches it). Then `apply_review`; redraft and re-translate the returned clips into `fix_<NN>.jsonl`, re-merge (Task 6 Step 2 loop), rebuild the review for those clips only (`review_<NN>.csv`), repeat until none are left. Re-merging rebuilds rows from the drafts and drops earlier review edits, so keep every review CSV and, after each merge, re-apply all of them in order (`ok = redraft` rows are never applied, so a redrafted clip only takes edits from its newer CSV). Then `validate` and write the jsonl back.

### Task 8: Notebook

**Files:**
- Create: `notebooks/01_complaints.ipynb`, `tests/test_notebooks.py`

- [ ] **Step 1:** Notebook: setup cell finding the O2 root and `from paths import DATA` (O1 pattern); reads `complaints.jsonl` (no regeneration); shows counts per split/kind/lang, the near-miss `changed_field` distribution, two example clips with sheet + texts, the vid0481 fix; ends with `## Checks`: `validate(...) == []`, 4,050 rows, all 450 test rows `checked`.
- [ ] **Step 2:** `tests/test_notebooks.py` runs it headless with nbclient; save with outputs.
- [ ] **Step 3:** `python -m pytest tests -q` → PASS. Commit `feat(notebooks): add complaints notebook`.
- [ ] **Step 4:** Update `Act Phase/Module 5/README.md` O2 row (complaints, notebook).
