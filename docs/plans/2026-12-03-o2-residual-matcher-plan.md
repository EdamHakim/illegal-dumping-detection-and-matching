# O2 residual matcher Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the fusion matcher's insides with zero-shot CLIP cosine plus a trained correction (a text adapter and attention pooling), with a correction strength `alpha` chosen by cross-validation.

**Architecture:**
- `FusionScorer` keeps `forward(text, acts, pad) -> (Q, A)` logits, so the callers and the losses don't change.
- `cross_validate_matcher` scores each fold model at several `alpha` values.
- The train notebook picks `alpha` per encoder, sets it on the final matcher and saves it in `matching_choices.json`.

**Tech Stack:** PyTorch, numpy, pandas, pytest; the notebooks are built by `kaggle/build_notebooks.py`.

**Spec:** `docs/plans/2026-12-03-o2-residual-matcher-design.md`

## Global Constraints

- Keep `FusionScorer(dim=512, hidden=256, dropout=0.1)` and `forward(text, acts, pad)`. Drop the unused `heads` argument (nothing passes it).
- Under 1M parameters.
- Before any training, and at `alpha = 0`, the scores equal `scale * zero_shot_scores(text, acts)` on the same acts, with `scale` starting at 10.
- `ALPHAS = (0.25, 0.5, 1.0)`. Training always runs at `alpha = 1`; `alpha` only changes inference.
- After any change to the module code, rebuild the notebooks with `python kaggle/build_notebooks.py --force`. Notebook text never mentions the repo, git or `build_notebooks`.
- Commit only when the user says so. Messages follow Conventional Commits, subject at most 72 characters, no attribution lines.

## Review Focus

- **An act of one step** (`act_window` falls back to the last step): the softmax over one step gives weight 1 and stays finite. *Task 1 test.*
- **An alpha that loses to zero-shot:** the CV table must show the zero-shot row next to every alpha row, so the gap is visible. *Task 3 smoke check.*
- **Search thresholds:** `search` applies a sigmoid to `scale * cos`. Clamp `scale` at 100 so the sigmoid can't saturate to exactly 0 or 1 everywhere. *Task 1 test.*
- **QVH-pretrained init:** `copy.deepcopy(init)` carries `alpha`. Pretraining runs at `alpha = 1`, and fold models are trained at 1 before `alpha` is changed for scoring. *Task 2 test (scoring restores the model's alpha).*
- **Padding:** padded steps get no attention weight; the existing padding-invariance test covers this.

---

### Task 1: Residual `FusionScorer`

**Files:**
- Modify: `matching/model.py` (the `FusionScorer` class)
- Test: `tests/test_match_model.py`

**Interfaces:**
- Produces:
  - `FusionScorer(dim=512, hidden=256, dropout=0.1)`;
  - attribute `alpha: float = 1.0`;
  - `forward(text (Q,D), acts (A,T,D), pad (A,T) bool) -> (Q,A)` logits = `scale * cos`.

- [ ] **Step 1: Write the failing tests** in `tests/test_match_model.py`:

```python
def _acts(rng, dim=16):
    return [rng.random((n, dim)).astype(np.float32) for n in (4, 9, 1)]

def test_untrained_scorer_is_zero_shot():
    rng = np.random.default_rng(0)
    a, t = _acts(rng), rng.normal(size=(3, 16)).astype(np.float32)
    m = FusionScorer(dim=16, hidden=32).eval()
    s = m(torch.as_tensor(t), *pad_acts(a)).detach().numpy()
    assert np.allclose(s, 10 * zero_shot_scores(t, a), atol=1e-4)

def test_alpha_zero_is_zero_shot_after_training_step():
    rng = np.random.default_rng(0)
    a, t = _acts(rng), torch.randn(3, 16)
    m = FusionScorer(dim=16, hidden=32)
    m(t, *pad_acts(a)).sum().backward()
    torch.optim.SGD(m.parameters(), lr=1.0).step()
    m.eval(); m.alpha = 0.0
    s = m(t, *pad_acts(a)).detach().numpy()
    assert np.allclose(s, m.scale.item() * zero_shot_scores(t.numpy(), a), atol=1e-4)

def test_scale_clamped():
    m = FusionScorer(dim=16, hidden=32)
    with torch.no_grad():
        m.log_scale.fill_(10.0)
    assert m.scale.item() <= 100.0
```

  `test_untrained_scorer_is_zero_shot` covers the one-step act (`n=1`). The existing size, padding and search tests stay as they are.

- [ ] **Step 2: Run them and watch them fail**

  Run: `python -m pytest tests/test_match_model.py -q`

  Expected: the 3 new tests FAIL (no `scale`, the scores are not zero-shot).

- [ ] **Step 3: Implement it in `matching/model.py`.** Replace `FusionScorer` and keep the module docstring updated.
  - `adapter = Sequential(Linear(dim, hidden), GELU(), Dropout(dropout), Linear(hidden, dim))`, with the last Linear's weight and bias set to zero.
  - `q = Linear(dim, hidden, bias=False)` with its weight set to zero, and `k = Linear(dim, hidden, bias=False)`.
  - `log_scale = Parameter(log 10)`.
  - The `scale` property is `log_scale.exp().clamp(max=100)`.
  - `alpha = 1.0` (a plain attribute).
  - Forward:

```python
t = F.normalize(text + self.alpha * self.adapter(text), dim=-1)                 # Q,D
logit = self.alpha * torch.einsum("qh,ath->qat", self.q(t), self.k(acts)) / self.k.out_features ** 0.5
w = logit.masked_fill(pad[None], float("-inf")).softmax(-1)                       # Q,A,T
pooled = F.normalize(torch.einsum("qat,atd->qad", w, acts), dim=-1)
return self.scale * (t[:, None] * pooled).sum(-1)
```

- [ ] **Step 4: Run the tests and make sure they pass**

  Run: `python -m pytest tests/test_match_model.py tests/test_match_train.py -q`

  Expected: all PASS, including `test_matcher_learns_synthetic`, which shows that training still learns.

- [ ] **Step 5: Commit (on the user's go-ahead)**

  `git add matching/model.py tests/test_match_model.py`, then `git commit -m "feat(matching): score with zero-shot cosine plus a trained correction"`

### Task 2: Score fold models at several alphas

**Files:**
- Modify: `matching/train.py` (`cross_validate_matcher`)
- Test: `tests/test_match_train.py`

**Interfaces:**
- Consumes: `FusionScorer.alpha` (Task 1).
- Produces: `cross_validate_matcher(..., init_fn=None, alphas=(1.0,))` returns the same columns plus `alpha`, with one block of rows per alpha. The model's `alpha` is restored after scoring.

- [ ] **Step 1: Write the failing test**

```python
def test_cv_scores_each_alpha():
    feats, onsets, texts, comp, folds = synthetic_match(n_clips=8, seed=1)
    oof = cross_validate_matcher(feats, onsets, texts, comp, folds, MatchConfig(hidden=16, epochs=2, batch=4),
                                 "cpu", alphas=(0.0, 1.0))
    assert set(oof.alpha) == {0.0, 1.0}
    assert (oof.alpha == 0.0).sum() == (oof.alpha == 1.0).sum()
```

- [ ] **Step 2: Run it and watch it fail**

  Run: `python -m pytest tests/test_match_train.py::test_cv_scores_each_alpha -q`

  Expected: FAIL (unexpected keyword `alphas`).

- [ ] **Step 3: Implement it.**
  - In each fold, loop over `alphas`: set `model.alpha = a`, score, and append rows with `a`.
  - Set `model.alpha = 1.0` after the loop.
  - Add `"alpha"` to the column list.

- [ ] **Step 4: Run the matching tests**

  Run: `python -m pytest tests/test_match_train.py tests/test_match_model.py -q`

  Expected: all PASS.

- [ ] **Step 5: Commit (on the user's go-ahead)**

  `feat(matching): cross-validate the correction strength`

### Task 3: The train notebook chooses alpha

**Files:**
- Modify: `kaggle/build_notebooks.py`:
  - the `TRAIN_CONFIG` settings;
  - the Part 2 markdown;
  - the CV, search-score and final-matcher cells.
- Rebuild: `kaggle/train.ipynb`, `kaggle/extract_features.ipynb` (`--force`)
- Test: `tests/test_kaggle_notebooks.py`

**Interfaces:**
- Consumes: `cross_validate_matcher(..., alphas=ALPHAS)` (Task 2) and `FusionScorer.alpha` (Task 1).
- Produces: `ALPHA[e]`, set on `final[e].alpha`, and saved as `CHOICES[e]["alpha"]`.

- [ ] **Step 1: Write the failing test.** In `test_train_notebook_smoke`, after the existing asserts:

```python
    ch = json.loads((tmp_path / "work/matching_choices.json").read_text())
    assert all(v["alpha"] in (0.25, 0.5, 1.0) for v in ch.values())
```

  Also add `import json` at the top of the file.

- [ ] **Step 2: Run it and watch it fail**

  Run: `python -m pytest tests/test_kaggle_notebooks.py -q -k train_notebook_smoke`

  Expected: FAIL with `KeyError: 'alpha'`.

- [ ] **Step 3: Implement it in `kaggle/build_notebooks.py`.**
  - **Settings cell:** `ALPHAS = (0.25, 0.5, 1.0)` next to `MATCH_EPOCHS`, kept in smoke mode as well.
  - **CV cell:**
    - pass `alphas=ALPHAS`;
    - for each `(e, pre)`, record `cv[(e, f"{arm} α={a}")] = r1_by_lang(oof[oof.alpha == a])` for each `a`;
    - set `ALPHA_OF[(e, pre)]` to the `a` with the highest mean R@1;
    - keep `oofs[(e, pre)] = oof[oof.alpha == ALPHA_OF[(e, pre)]]`;
    - `PRE` compares the arms at their best alpha;
    - `ALPHA = {e: ALPHA_OF[(e, PRE[e])]}`;
    - print `ALPHA`. The zero-shot rows stay in the same table.
  - **Final cell:** set `final[e].alpha = ALPHA[e]` before any scoring, and add `"alpha": ALPHA[e]` to `CHOICES[e]`.
  - **Markdown:** in the Part 2 intro, say the matcher is CLIP cosine plus a trained correction that starts as zero-shot. In the CV section, say that alpha is the correction strength, chosen by out-of-fold R@1, and that zero-shot is the row to beat.

- [ ] **Step 4: Rebuild and run all the tests**

  Run: `python kaggle/build_notebooks.py --force`, then `python -m pytest tests -q`

  Expected: everything passes, including both smoke runs.

- [ ] **Step 5: Real-data check.** Run the train notebook in smoke mode on the real features with `MATCH_EPOCHS = 60`, as before.
  - The CV table shows each alpha and zero-shot.
  - Report the numbers to the user. This is not a pass/fail gate: the result is a finding.

- [ ] **Step 6: Commit (on the user's go-ahead)**

  `feat(kaggle): choose the matcher's correction strength by CV`
