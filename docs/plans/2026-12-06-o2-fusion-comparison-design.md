# O2 fusion comparison: where the modalities meet (design)

Status: reviewed twice (author, then a fresh reviewer); open question answered by the user (winner deployed). Awaiting approval. Builds on `2026-12-05-o2-defensible-improvements-design.md` (all of it is built and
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
  - The two 64-wide streams are concatenated (128) and go through the whole shared trunk of `TemporalHead`: all
    3 convs, the attention layer and the output.
  - That gives about 504k parameters, between `clip` (about 445k), `videomae` (about 478k) and `fusion_early`
    (about 545k). With only 2 shared convs it would be about 422k, the smallest arm, and a loss could then be blamed
    on capacity.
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
  - It keeps the same zero-initialised text adapter as late and mid: `t' = normalize(t + alpha × adapter(t))`. The
    arms then differ only in where text and video meet, not in whether the text is adapted.
  - The adapted text and each act step are projected to 128, plus a learned type embedding (text or video) and a
    step-position embedding.
  - One `TransformerEncoderLayer` (width 128, 4 heads, feed-forward 256 = 2 × width, as `TemporalHead` does) runs
    over `[text, step 1 … step T]`.
  - A linear layer reads the text token and outputs a scalar. That layer is zero-initialised, so the untrained
    model is exactly zero-shot.
  - Score = `scale × cos(t', mean steps) + alpha × correction`. `alpha` scales both the adapter and the
    correction, as it scales both parts in `FusionScorer`.
  - That is about 0.53M parameters, against about 0.5M for mid and about 0.26M for late (the adapter only; late
    has no attention by construction). PyTorch's default feed-forward width of 2048 would make it about 1.6M.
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

- **How the winner is chosen (fixed after the fresh review).** The fusion stage is chosen at equal conditions:
  late, mid and early, all without QVHighlights, each at its own best `alpha`, by mean out-of-fold R@1.
  - If mid wins, the deployed matcher is mid with QVHighlights where the existing CV kept it.
  - If late or early wins, that arm is deployed, without QVHighlights.
  - Letting deployed mid-with-QVH compete directly would give mid a pretrained head start, which the anti-goals rule
    out. Its out-of-fold score was also already maximised over QVH on and off, on top of `alpha`.
  - One bias remains and is disclosed: `MAIN_TEXT` was picked as the encoder with the best mid score, which flatters
    mid on that encoder a little.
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

## Calls made after the fresh review (author's)

1. **Hyperparameters were fixed in advance.** The `MatchConfig` values (lr, epochs, hidden, margin, jitter) and
   `HeadConfig` values date from the first training commits (2026-12-01), before any real-data run. Pool 4 matches
   QVHighlights' 2 s clips. So "same budget" doesn't secretly favour the incumbents, and no per-arm grid is added.
   - The residual (zero-shot-start) design was shaped after seeing out-of-fold results. All three matcher arms now
     share it.
   - A known risk, to disclose: the joint transformer may be undertrained at the shared lr and epochs. Because it
     starts at zero-shot, the worst case is that it stays near zero-shot.
2. **Folds must match to reuse PREV.** Each run saves its fold assignment (`folds.csv`). A head is reused from PREV
   only when PREV's folds are identical to this run's. Otherwise it is retrained. Folds depend on `SCENE_THR`,
   which is set by eye, so a reused head could otherwise carry out-of-fold curves from a different split into late
   fusion, `DET` and the out-of-fold bootstrap.
3. **Reword "the bias is shared".** The notebook text claiming the out-of-fold selection bias is shared changes:
   - early and mid tune `pos_len` on their own out-of-fold curves;
   - late's two `pos_len` values were tuned per component, not on the fused curve;
   - `DET` is the best of five on that same set.

   The text says the out-of-fold comparison leans slightly towards arms with more selection steps.
4. **Real pair counts.**
   - Detector, per split (test and out-of-fold): 6 fusion-vs-backbone pairs, 3 fusion-vs-fusion pairs and
     videomae−clip, so 10 pairs.
   - Matcher: 3 pairs per language.

   The write-up gives these counts with the no-correction caveat.
5. **Runtime.** Every existing PREV lacks saved curves, so the first run retrains every head. Expect about
   60–70 min on a T4.

## Left to the builder

- Exact names of the new classes and the config switch for the mid head (suggested: `HeadConfig.split`, where 0
  means one stream). It must save and load through `save_head`/`load_head`.
- Table layout and wording.
