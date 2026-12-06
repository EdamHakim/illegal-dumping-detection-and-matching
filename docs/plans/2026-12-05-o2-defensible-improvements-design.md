# O2: defensible improvements after the first full run

Status: draft, awaiting approval.

## Why

O2 is defended in a deep learning course: every choice must be justified, and every comparison must hold up to an
examiner. The first full Kaggle run (2026-12-03) worked end to end but left five weak points:

1. **Detection:** VideoMAE beats CLIP on test F1 at Δt = 5 s (0.74 vs 0.65), but the paired-bootstrap interval of the
   difference is [−0.03, +0.21], so "VideoMAE is better" cannot be claimed.
2. **Main text encoder:** `MAIN_TEXT = "mclip"` is hard-coded. nllb_clip is better out-of-fold (mean R@1 0.279 vs 0.233)
   and on test, so the headline tests use the weaker encoder, with no stated rule.
3. **Derja:** test R@1 is 0.10–0.20 against 0.42 in English. nllb_clip translates Derja to English with
   NLLB-200-distilled-600M first, and those translations are poor ("bag of rubbish next to the green bins" becomes
   "scratch marks on the green trees").
4. **Yes/no answer:** thresholds are tuned on the true clip, true vs near-miss complaints. In use, the clip judged is
   the top-ranked one, often a wrong camera. Scores are sigmoids that saturate (thresholds ≈ 0.999), so the demo said
   "yes" to the wrong camera.
5. **Single seed:** every number comes from seed 0, so seed noise and real differences cannot be separated.

## Goals

- Every choice is made on out-of-fold (OOF) scores of the 400 train videos by a stated rule, and saved before any test
  score is computed. The test set is read once, by the final run.
- Every comparison reports its uncertainty: a paired bootstrap interval, plus the spread over seeds.
- Two pre-declared experiments, reported whatever their outcome:
  - **E1 – fused detector:** CLIP + VideoMAE features vs VideoMAE alone.
  - **E2 – better Derja translation:** NLLB-200 3.3B vs the distilled 600M.

## Non-goals

- Fine-tuning VideoMAE or CLIP end to end: 400 training videos are too few, and runs would take hours.
- Fixing onset localisation for the search (the vid0012 case). E1 may help it; it gets no dedicated change.
- New text encoders beyond the NLLB 3.3B variant.

## Anti-goals

- Picking anything by test score, or re-running until the test looks good. That would invalidate the defence even if
  numbers rise.
- Claiming a win the bootstrap interval does not support.

## Constraints

- Two self-contained Kaggle notebooks (`kaggle/extract_features.ipynb`, `kaggle/train.ipynb`) built by
  `kaggle/build_notebooks.py`. The user runs them by hand on a T4 GPU. All code lives in notebook cells. Notebook text
  never mentions the repo, the builder, git or `%%writefile`.
- Video features are not re-extracted. Both backbones already sit on the same step grid (`clip` 512-d,
  `videomae` 768-d per step, same number of steps per video), so fusion needs no new video features.
- Budget: one text-only extract run plus one train run. The train run may grow from 21 min to about 60 min.

## Approaches considered

- **A – protocol fixes only** (encoder by OOF, threshold matched to use, seeds, OOF bootstrap): every claim
  defensible, numbers barely move.
- **B – A plus E1 and E2 (picked by the user):** fixes what an examiner would spot and adds two clean experiments
  aimed at the two weakest results (detector comparison, Derja).
- **C – fine-tune VideoMAE end to end:** dropped. Too little data and compute, and overfitting would be hard to defend.

## Design

### 1. Choices by stated rule, on OOF scores

- **Main text encoder:** `MAIN_TEXT` = the encoder with the best mean OOF R@1 over the three languages, using its own
  kept QVH and alpha choices (the rule already used for QVH and alpha). It replaces the hard-coded `"mclip"` and is
  saved in `matching_choices.json`. All headline tests and the demo use it.
- **Detector for the matcher:** `DET` = the backbone with the best OOF F1 among `clip`, `videomae` and `fusion`,
  instead of the hard-coded `"videomae"`.

### 2. E1: fused detector

- A third backbone `fusion`: per step, concatenate the CLIP (512) and VideoMAE (768) features into 1280-d. Same
  temporal head, same `POS_LENS` grid, same tau/shift tuning, chosen by OOF F1 like the others.
- Saved like the others: `head_fusion.pt`, `cv_fusion.json`, `predictions_fusion.csv`.
- Test tables, breakdowns and curves include it. The bootstrap list adds `fusion vs videomae` and `fusion vs clip`.

### 3. E2: Derja and French translated with NLLB-200 3.3B

- `extract_features.ipynb` gains a third text encoder `nllb33_clip`: `facebook/nllb-200-3.3B` (fp16 on the T4)
  translates fr and aeb to English, and the CLIP text encoder reads the English. It writes
  `text/text_nllb33_clip.npz` and `text/translations_nllb33.csv`. English complaints are passed through unchanged, as
  in nllb_clip. QVH pretraining reuses `text_qvh_clip`, since both read English with the CLIP text encoder.
- The run can do the text part only: existing video features and text files are kept, and only missing outputs are
  computed.
- **Intrinsic check, train complaints only:** every Derja and French complaint is a translation of an English
  original. The train notebook reports chrF of each translator's English output against those originals, per
  language, on train complaints. This explains any downstream difference without touching the test set.
- `nllb33_clip` joins `TEXT_ENCODERS` and goes through the same CV. Rule 1 decides whether it becomes the main encoder.

### 4. Yes/no answer matched to how it is used

- **Score scale:** thresholds work on the raw matcher score (`scale × cosine`), not its sigmoid, so they cannot
  saturate. Where the detector probability is combined in, the combination is `raw + log(p_det)`. CV still decides
  whether to combine.
- **Tuning set:** for each OOF complaint, take the top-ranked candidate among its fold's clips. Positive: the top
  candidate is the complaint's own clip, and the complaint is a true one. Negative: anything else (wrong top clip, or a
  near-miss complaint). The per-language threshold maximises balanced accuracy on that set (existing
  `tune_threshold`).
- Reported OOF and on test: "yes when the top clip is right" and "no otherwise", per language. The demo uses the new
  rule.

### 5. Seeds and extra statistical power

- **Seeds:** after all choices are frozen at seed 0, the final detection heads and matchers are refitted with seeds
  0, 1, 2. Test F1 (detection) and R@1 (matching) are reported as mean ± standard deviation. The bootstrap tables stay
  on seed 0, the pre-declared primary run.
- **OOF bootstrap for detection:** a paired bootstrap over the 400 train videos' OOF predictions, for
  videomae vs clip, fusion vs videomae and fusion vs clip. It is reported next to the test bootstrap, with the caveat
  written in the notebook that each model's settings were chosen on these same predictions. The bias is the same for
  every model and small (3 window lengths, one tau/shift grid).

### 6. Notebook text

- The markdown for each section states the rule behind each choice and the caveats above, briefly, so the notebook
  can be shown in the defence as is.

## Left to the builder

- How the extract notebook skips work that already exists.
- The chrF implementation (sacrebleu if available on Kaggle, else a small inline implementation).
- Exact names of new variables and helpers, following the existing ones.
- Test updates: the smoke tests cover the third backbone, the third text encoder (with a stand-in translator), the new
  threshold rule, the seed loop and the OOF bootstrap.

## Calls I made (not decided by the user)

- 3 seeds, final fits only; CV choices stay at seed 0, to fit the run budget.
- NLLB 3.3B rather than 1.3B: the biggest NLLB model, and it fits a T4 in fp16.
- Fusion by concatenation, not a learned gate: simplest, and the head already learns the weighting.
- `raw + log(p_det)` for the detection combination, the log-scale version of today's product.
- The test set's bootstrap stays primary; seeds and the OOF bootstrap are supporting evidence.
