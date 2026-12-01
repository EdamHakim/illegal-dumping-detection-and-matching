# O2 Complaints: Finish Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close out the complaint dataset. Record the user's approval of the 50 test clips (`checked = true`), show the dataset in a tested notebook, and give O2 its own private GitHub repo.

**Architecture:** No new modules. The approval goes through the existing `apply_review` with a saved CSV. The notebook only reads `complaints.jsonl` and ends with asserts. A notebook test runs it headless, following O1's `tests/test_notebooks.py`.

**Tech Stack:** Python 3.13, pandas, nbformat/nbclient (already installed, as used in O1), pytest, `gh`.

**Spec:** `docs/plans/2026-11-27-o2-complaints-design.md`. This plan replaces Task 7 Step 5 and Task 8 of `docs/plans/2026-11-27-o2-complaints-plan.md`.

## Global Constraints

- Code root `Act Phase/Module 5/O2`; data via `paths.DATA` (`O2_DATA` overrides). Never write outputs into the repo.
- **The dataset differs from the original spec counts. This is the truth to assert:**
  - 248 clips (198 train + 50 test) and **4,014 rows**.
  - vid0340 and vid0358 (both train) were dropped as train/test leaks: they show the same event as test clips vid0359 and vid0395. The reasons are logged in `DATA/complaints/review/claude_review.tsv`, in lines whose 2nd column is `drop`.
- Label fixes live in `DATA/MIVIA-IWDD-500/labels_fixes.json`: vid0481 and vid0185 (onset 10 each, with a `note`). Never edit the original labels.
- Re-merging the drafts rebuilds rows with `checked = false`. Every review CSV is kept and re-applied in order after any re-merge (rule from Task 7 Step 5).
- Commits follow Conventional Commits (a hook enforces this): no Claude co-author or "Generated with" lines. Commit only what each task names.

## Review Focus

1. **Real data folder missing** (another machine, CI): the notebook run test skips with a reason, and does not fail. → Task 2 `test_notebook_runs` uses `skipif`.
2. **Notebook saved with an error output, or not run**: the test refuses it before executing. → Task 2 `test_saved_without_errors`.
3. **A later re-merge silently drops the approval**: `review_01.csv` stays in `DATA/complaints/review/`, and the notebook check fails if any test row is unchecked. → Task 1 Step 3, Task 2 checks cell.
4. **Excel round-trip mangles the Arabic**: avoided, because the approval CSV is written by pandas (`utf-8-sig`) and never opened in Excel. `apply_review` still runs its Arabic check. → Task 1 Step 3.
5. **Notebook size in git**: contact sheets are shown with `IPython.display.Image(..., width=900)` for two clips only, so outputs stay small.

---

### Task 1: Record the approval of the 50 test clips

**Files:**
- Modify (already edited, uncommitted): `complaints/review.py`, `tests/test_review.py`
- Data: `DATA/complaints/review/review_01.csv`, `DATA/complaints/complaints.jsonl`

**Interfaces:**
- Consumes: `build_review(rows, frames_dir, out_dir) -> (html, csv)`, `apply_review(rows, csv) -> (rows, redraft_ids)`, `validate(rows, labels) -> list[str]`, `read_jsonl`, `write_jsonl`, `load_labels()`.
- Produces: `complaints.jsonl` with all 450 test rows `checked = true`, and `review_01.csv`, kept for re-applying after any future re-merge.

- [ ] **Step 1:** `python -m pytest tests -q` → 62 passed. Commit the near-miss label:
  ```bash
  git add complaints/review.py tests/test_review.py
  git commit -m "feat(complaints): mark near-misses as wrong on purpose in review"
  ```
- [ ] **Step 2:** Rebuild the review from the current jsonl. Read `review.csv`, set `ok = "y"` on every row and save it as `review_01.csv` in the same folder (`encoding="utf-8-sig"`, `index=False`).
- [ ] **Step 3:** Run `rows, redraft = apply_review(rows, review_01.csv)` and check:
  - `redraft == []`
  - `validate(rows, load_labels()) == []`
  - `len(rows) == 4014`
  - every row with `split == "test"` has `checked is True`: 450 rows
  - every train row is unchanged

  Then `write_jsonl(rows, complaints.jsonl)`. Data only, so there is no commit.

### Task 2: Complaints notebook

**Files:**
- Create: `notebooks/01_complaints.ipynb`, `tests/test_notebooks.py`

**Interfaces:**
- Consumes: `read_jsonl`, `validate`, `load_labels`, `paths.DATA`, and the Task 1 output.
- Produces: an executed notebook saved with outputs.

- [ ] **Step 1: Write the test** in `tests/test_notebooks.py`, with the same shape as O1's `run_notebook`, without the rebuild flag logic:
  ```python
  NB = Path(__file__).resolve().parents[1] / "notebooks" / "01_complaints.ipynb"

  def test_saved_without_errors():
      nb = nbformat.read(NB, as_version=4)
      code = [c for c in nb.cells if c.cell_type == "code"]
      assert any(c.get("outputs") for c in code), "notebook saved without running"
      assert not any(o.output_type == "error" for c in code for o in c.get("outputs", []))

  @pytest.mark.skipif(not DATA.is_dir(), reason="real data not present")
  def test_notebook_runs():
      nb = nbformat.read(NB, as_version=4)
      NotebookClient(nb, timeout=600, kernel_name="python3",
                     resources={"metadata": {"path": str(NB.parent)}}).execute()  # raises on any error cell
  ```
- [ ] **Step 2:** `python -m pytest tests/test_notebooks.py -q` → FAIL (the notebook does not exist).
- [ ] **Step 3: Write the notebook.** Markdown is plain and short, like O1's. Cells, in order:
  1. A title and the goal in two sentences: what a complaint is, and why there are near-misses.
  2. `## Setup`: walk up from `Path.cwd()` until `paths.py` is found, add that folder to `sys.path`, then `from paths import DATA` and the complaints imports.
  3. Read `complaints.jsonl` into a DataFrame. Show a row count table of split × kind × lang, and the clip counts per split.
  4. The near-miss `changed_field` distribution: count per field, with a vehicle move counted as `vehicle`.
  5. Two example clips:
     - one test clip and one train clip, chosen in code as the first test clip and first train clip by id;
     - for each, the contact sheet (`DATA/complaints/frames/<clip>.jpg`, `width=900`) and its texts, as a table of kind, phrasing, lang and text, with near-misses showing `old → new`.
  6. Label fixes: `labels_fixes.json` as a table of clip, original onset, fixed onset and note. Read the original onset from the raw label JSON.
  7. Dropped clips: the labelled dumping clips that have no complaints, joined to the `drop` lines of `claude_review.tsv`.
  8. `## Checks`, with these asserts:
     - `validate(rows, load_labels()) == []`
     - `len(rows) == 4014`
     - 248 clips: 198 train and 50 test
     - all 450 test rows `checked`
     - dropped clips `== {"vid0340", "vid0358"}`
     - every dropped clip has a `drop` reason

  Execute the notebook in Jupyter or with nbclient, and save it with outputs.
- [ ] **Step 4:** `python -m pytest tests -q` → 64 passed.
- [ ] **Step 5: Commit**
  ```bash
  git add notebooks/01_complaints.ipynb tests/test_notebooks.py
  git commit -m "feat(notebooks): add complaints notebook"
  ```

### Task 3: READMEs and the O2 GitHub repo

**Files:**
- Modify: `README.md` (O2 repo)
- Modify: `../README.md` (Module 5, which is not under git)

- [ ] **Step 1:** In `README.md`, replace the "Current work" line with:
  - the dataset (248 clips, 4,014 rows, test set hand-checked, path `Data/Module 5/O2/complaints/complaints.jsonl`);
  - the notebook `notebooks/01_complaints.ipynb`;
  - the two plan files.

  Commit `README.md` together with this plan file as `docs: describe the finished complaint dataset`.
- [ ] **Step 2:** In `../README.md`:
  - change "O2 will get its own repo when its work starts" to name the repo;
  - add an `O2/notebooks/` row for `01_complaints`;
  - extend the `O2/scripts/` row: "O2 download scripts (UCF-Crime); complaint dataset code in `O2/complaints/`".
- [ ] **Step 3: Ask the user first, because this creates an outward-facing repo.** Create the private repo and push:
  ```bash
  gh repo create EdamHakim/illegal-dumping-search-by-complaint --private --source . --remote origin --push
  ```
  Expected: the repo exists, `main` is pushed, and `git status` is clean. The name mirrors O1's `industrial-pollution-episode-detection`; the user may pick another.
