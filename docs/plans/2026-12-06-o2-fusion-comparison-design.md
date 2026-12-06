# O2 fusion comparison: where the modalities meet (design)

Status: reviewed; open question answered by the user (winner deployed). Awaiting approval. Builds on `2026-12-05-o2-defensible-improvements-design.md` (all of it is built and
committed).

## Intent

O2 is defended in a deep learning course, where every choice must hold up under questioning. The project fuses
information twice:

- **two video views in the detector** (CLIP appearance + VideoMAE motion);
- **text and video in the matcher** (complaint embedding + the act's CLIP steps).

The examiner will ask "why fuse this way?". Today there is one answer for each, and nothing it was compared
against. This change makes both answers measured: for each fusion, three fusion stages are compared under the
protocol the rest of the project already uses.

## Goals

1. Detector: compare early, intermediate and late fusion of CLIP and VideoMAE against each other and against the
   two single backbones.
2. Matcher: compare late (two-tower), intermediate (text-guided attention pooling, the current model) and early
   (joint transformer) text–video fusion.
3. Make every arm fair: same folds, same tuning budget, same evaluation, and a similar parameter count where the
   architecture allows. Show the parameter counts so the reader can check.
4. Report each comparison the way the project already reports:
   - out-of-fold score on the 400 (detector) or 198 (matcher) train clips;
   - test score;
   - paired bootstrap on both;
   - seed spread.

## Non-goals

- No feature re-extraction: `extract_features.ipynb` does not change.
- No fusion of the two text encoders (mCLIP + NLLB scores) and no cross-encoder over raw text tokens. The
  comparison is about where text and video meet, not about the text encoders.
- No seed-ensemble control (two CLIP heads averaged). It was offered and not chosen. Without it, a late-fusion
  win cannot be split into "two views" versus "two models", and the write-up must say so.
- No QVHighlights pretraining for the new matcher arms. It exists only for the current architecture.

## Anti-goals

- Choosing anything on the test split.
- A comparison where one arm gets more tuning, more epochs or a better starting point than the others.
- An early-fusion matcher that starts from random scores while the others start from zero-shot CLIP. The loss would
  then measure the starting point, not the fusion stage.

## Approaches considered

For the detector, the user chose all three stages (early, intermediate, late) over "early and late only". For the
matcher, the user chose the same three-stage comparison over leaving the matcher as the only fusion untested.

## Design

### Detector (train notebook, Part 1)

The arms, as rows in every detection table, are `clip`, `videomae`, `fusion_early`, `fusion_mid` and
`fusion_late`.

- **`fusion_early`** (exists today as `fusion`, renamed): CLIP and VideoMAE step features concatenated (1280) into
  the existing `TemporalHead`.
- **`fusion_mid`** (new head variant):
  - Each stream has its own `LayerNorm`, then a `Linear` to `hidden / 2` (64) with dropout, then one residual
    `Conv1d` with GELU.
  - The two 64-wide streams are concatenated (128) and go through the rest of `TemporalHead`: the remaining 2 convs,
    the attention layer and the output.
  - Input is the same 1280-d fused features, split at 512.
  - The per-stream normalisation and conv are what make it differ from early fusion. Two per-stream linears summed
    would equal one linear over the concatenation.
- **`fusion_late`** (no new training):
  - The step-probability curves of the `clip` and `videomae` heads are averaged 50/50, cut to the shorter length.
    The out-of-fold curves are averaged for tuning; the test curves for testing.
  - `tau` and the shift are tuned on the averaged out-of-fold curves with `tune_tau_shift`.
  - Each head keeps its own `pos_len`, chosen in its own CV.

Selection and reporting:

- `DET` stays `max(arms, key=oof_f1)` over all five arms.
- The test table and the breakdowns cover all five.
- The bootstrap pairs run on test (100 videos) and on out-of-fold (400 videos):
  - every fusion arm vs each single backbone;
  - every pair of fusion arms.
- A parameter-count column for the trained heads. Late = the sum of the clip and videomae heads.
- The seed spread covers all five. For `fusion_late` at seed *s*, both heads are refitted at *s* and averaged.

### Matcher (train notebook, Part 2)

Arms, all for the main text encoder (`MAIN_TEXT`, chosen as today), all without QVHighlights pretraining, and all
starting exactly at zero-shot CLIP (`scale × cos(text, mean of the act's steps)`) with a learned correction scaled
by `alpha`:

- **late (two-tower):**
  - The current `FusionScorer` with attention switched off: the attention logits are zero, so pooling is the plain
    mean of the valid steps.
  - The text adapter is still trained.
  - Text and video meet only at the final cosine.
- **mid (current model):**
  - The current `FusionScorer`: the text adapter plus text-guided attention over the act's steps.
  - Its "mivia only" out-of-fold run already exists in the CV cell and is reused, not rerun.
- **early (joint transformer, new class):**
  - The text embedding and each act step are projected to `hidden`, plus a learned type embedding (text or video)
    and a step-position embedding.
  - One `TransformerEncoderLayer` runs over `[text, step 1 … step T]`.
  - A linear layer reads the text token and outputs a scalar. That layer is zero-initialised, so the untrained
    model is exactly zero-shot.
  - Score = `scale × cos(text, mean steps) + alpha × correction`.
  - Its forward takes Q texts and A acts and returns Q×A, the same interface as `FusionScorer`. So
    `fit_matcher`, `score`, `cross_validate_matcher` and the losses are unchanged.

Selection and reporting:

- `alpha` is picked per arm by out-of-fold R@1 (`ALPHAS`, as today).
- The tables show out-of-fold and test R@1 per language, near-miss pairwise accuracy and the parameter count.
- Paired bootstrap on test R@1 (50 test clips) and on out-of-fold R@1 (198 train clips), for the pairs mid−late,
  mid−early and early−late.
- Seed spread per arm (`SEEDS`), with test R@1 mean ± sd.
- `MatchConfig` gains `fusion: str = "mid"`, and `_new` builds the arm's model. `pretrain_qvh` stays mid-only.

### What does not change

The extract notebook, the text encoders, the main-encoder rule, the top-1 thresholds, the end-to-end search and the
demo.

## Constraints

- Global rules carry over:
  - all code lives in notebook cells, built by `kaggle/build_notebooks.py`;
  - notebook text never mentions the repo, the builder, git or `%%writefile`;
  - Conventional Commits, one commit per task;
  - nothing is chosen on test.
- An old `o2-detection` dataset (PREV) has no saved out-of-fold curves, which late fusion needs. Each trained head
  now saves `oof_curves_{arm}.npz` and `test_curves_{arm}.npz`. A backbone whose curves are missing from PREV is
  retrained.
- Runtime: the train notebook grows from about 40–50 min to about 55–65 min on a T4. The detector mid arm costs one
  more CV run. The two matcher arms cost 2 × 5 folds plus final fits plus seeds. The early arm is the heaviest per
  step, but acts are only 5 pooled steps.

## Calls made in review (author's, not the user's)

1. **Rename.** `fusion` becomes `fusion_early`, in file names, tables and tests. An old PREV has no fusion head,
   so nothing breaks.
2. **Late detector as DET.** If `fusion_late` wins, it must work downstream like any arm. It writes
   `predictions_fusion_late.csv` (score = max of the averaged curve, used as `det_prob`), `cv_fusion_late.json` and
   test curves for the example-curves cell.
3. **Late seed spread.** At seed *s*, it averages the clip and videomae refits that the seed spread already makes,
   so it costs nothing extra.
4. **Mid matcher in the comparison.** It is refitted on all train clips without QVHighlights, at its own "mivia
   only" `alpha`, even when the deployed `MAIN_TEXT` matcher kept QVH. The arms must differ only in the fusion
   stage.
5. **Same budget.** Every matcher arm uses the same `MatchConfig` (epochs, lr, batch, losses, jitter, pool 4);
   only `fusion` differs. Every detector arm uses the same `POS_LENS` grid and `HEAD_EPOCHS`.
6. **Out-of-fold R@1 scale.** Out-of-fold R@1 ranks among the held-out fold's clips (about 40), while test ranks
   among 50. The values are not comparable across the two tables; the paired differences between arms are.
7. **Several pairs.** The bootstrap intervals are reported per pair without multiple-comparison correction, and the
   write-up says so. With 3–7 pairs, a single interval just above 0 is weak evidence.

## Decided by the user: the matcher winner is deployed

Like the detector, the text–video arm with the best mean out-of-fold R@1 becomes the matcher `MAIN_TEXT` uses.
The user chose this over "analysis only" so that every choice in the project is made by out-of-fold score.

- **Candidates.** late, early, and mid as currently deployed (with QVHighlights if CV kept it for `MAIN_TEXT`).
  - The mid arm without QVHighlights stays in the comparison table, so the fusion stages are compared at equal
    conditions.
  - It is not a separate deployment candidate: the existing CV already chose between mid with and without QVH.
- **Order of choices.**
  1. Text encoder, chosen with the mid arm, as today.
  2. Fusion stage for that encoder.
  3. Search score and top-1 thresholds, tuned on the winning arm's out-of-fold scores.

  This is sequential selection, and the write-up says so. The other encoders keep the mid arm.
- **Downstream.**
  - Each encoder carries its arm (`ARM[e]`): `"mid"` for the other encoders, the winner for `MAIN_TEXT`.
  - The matcher config, final fit, test scores, top-1 table, near-miss table, end-to-end search, demo and seed
    spread all build the model from `ARM[e]`.
  - The threshold cell reads the winning arm's out-of-fold frame, at its own `alpha`. QVH is kept only when the
    winner is mid.
- **`matching_choices.json`** gains `"fusion"` per encoder.
- **Encoder bootstrap.** When the winner is not mid, the `MAIN_TEXT`-vs-other-encoders rows compare different
  architectures, and the write-up says so. The fair, equal-conditions comparison is the fusion section's.

## Left to the builder

- Exact names of the new classes and the config switch for the mid head (suggested: `HeadConfig.split`, where 0
  means one stream). It must save and load through `save_head`/`load_head`.
- Hidden size and number of heads of the early matcher (suggested: `hidden` = 256, 4 heads, dropout 0.1). Its
  parameter count is reported either way.
- Table layout and wording.
