# O2 detection and complaint matching: design (2026-12-01)

## Intent
O2 takes a citizen's complaint (English, French or Derja in Arabic script) and finds whether the described dumping act
is in the footage, which camera shows it and when it starts. Two stages, designed together (user's choice):
1. **Detection:** for each video, decide whether a dumping act happens and when it starts (onset). Scored on the
   official MIVIA-IWDD-500 test split (100 videos), so it can stand next to the published baseline.
2. **Matching:** for a complaint, score every detected act; say yes/no, and give the camera and onset of the best one.
   Scored on ranking the 50 test dumping clips and on rejecting near-miss complaints.

Detection is built and frozen first; matching reads its output. The long UCA videos (part 2c) are out of scope here.

## Goals
- A detector that gives, per video: a dumping score, a yes/no decision and an onset time (seconds).
- Detection scores on the official test split with the contest protocol (below), for the main model, a reference
  baseline we build ourselves, and two trivial references.
- A matcher that gives, per complaint: a ranked list of detected acts with match scores, a yes/no, and the camera
  (video) and onset of the top act; "no" means the complaint is flagged for a site visit.
- Matching scores on the test complaints (below), against chance, a zero-shot reference and the translate-first
  comparison.
- Two Kaggle notebooks, no local one (the user wants as few notebooks as possible):
  - `kaggle/extract_features.ipynb`: videos and complaint texts → features.
  - `kaggle/train.ipynb`: part 1 detection, part 2 matching. A setting `RETRAIN_DETECTION = False` at the top
    reloads the saved detector instead of retraining it, so matching can be tuned without redoing detection.

  The training notebook also is the report: results tables, example score curves, example searches, breakdowns,
  and a closing `## Checks` cell of asserts. The user saves both, run with outputs, back into the repo; a test checks
  they were saved without error outputs (Kaggle paths can't run here).

## Non-goals
- UCA long videos, stitched nights.
- Real-time or streaming operation. O2 searches recorded footage after a complaint, so the detector may look at the
  whole video (forward and backward in time). Speed and GPU memory are reported, not optimised.
- Fine-tuning a whole video backbone (approach B below). It is a stretch goal only if approach A plateaus.

## Anti-goals (a failure even if the numbers exist)
- Any choice (threshold, window, epochs, backbone) tuned on the test split. The test split is scored once per final
  model; every choice is made by cross-validation on the 400 training videos.
- Reporting a model as working when it does not beat the trivial references. The contest paper (Bouwmans et al.,
  WACVW 2026) found most entries close to random guessing; we must show we are not.
- Hiding the official split's leak (below).

## Facts that constrain the design
- **Data:** 400 train and 100 test videos, balanced (50 % dumping; dumping split 50/50 static/dynamic), about 20 s
  each (2.9–79.8 s), 20–30 fps, mostly 720p/1080p. One onset label per dumping video; no frame-level labels.
  Labels are read through `complaints.labels.load_labels()`, which applies `labels_fixes.json` (vid0481, vid0185).
- **Published baseline:** the dataset paper ("Benchmarking Illegal Waste Dumping Detection", Image and Vision
  Computing 2026, doi 10.1016/j.imavis.2026.106125) is paywalled and the user cannot access it. We cannot quote its
  numbers, so we build our own reference baseline and say so plainly. The contest paper's results (best F1 0.57) are
  on a private test set: context only, not a comparison.
- **Leak in the official split:** train vid0340 and vid0358 show the same events as test vid0359 and vid0395. The
  official split is kept for comparability; test scores are also reported without vid0359 and vid0395.
- **Compute:** training and feature extraction on Kaggle (P100 16 GB or 2×T4, about 30 GPU h/week, 12 h sessions).
  The user's laptop has an RTX 4050 6 GB, enough for training the small head on cached features.

## Detection scoring protocol (contest rules)
- A detection p in a dumping video is a true positive if g − Δt ≤ p ≤ g + 10 s (g = labelled onset). A detection in a
  normal video, or outside the window, is a false positive. A dumping video with no valid detection is a false
  negative. (A dumping video detected outside the window therefore counts as both FP and FN.)
- Precision, recall, F1 (ranking metric). Notification delay D = mean |p − g| over true positives;
  D_norm = max(0, 1 − D/10).
- **Δt is reported at both 5 s (contest paper) and 3 s (2026 contest page)**; the two sources disagree. Δt = 5 s is
  the headline.
- **F1 corrected for chance** (contest paper, eq. 5): F1_corr = (F1 − F1_noskill) / (1 − F1_noskill), where
  F1_noskill is the F1 of the random reference (my call 7, i) scored with the same protocol on the same videos.
  0 means no better than chance.
- Also reported: balanced accuracy of the yes/no decision, results
  split by static/dynamic and day/night, processing frames per second and peak GPU memory on the Kaggle GPU.

## Detection

### Approaches considered
- **(A) Frozen pretrained features + small temporal head: picked by the user.** (The main backbone moved from
  VideoMAE V2 to VideoMAE v1 after the load check below.) Features extracted once on Kaggle,
  one vector per time step; a small network turns the sequence into a dumping-score curve. Cheap to iterate, least
  overfitting with 400 videos, and the CLIP features are reusable by the matcher.
- (B) Fine-tune a whole video model on sliding windows (as the contest winner AGH-EVS did). Possibly the highest score,
  but contest entries that fine-tuned overfit badly, and each try costs hours of Kaggle time. Stretch goal only.
- (C) Object detection + tracking + rules (YOLO, tracker, background change). No deep training, but generalised
  poorly in the contest (F1 0.40) and handles throwing from moving vehicles badly. Not picked.

### Decided by the user
- Detection built before matching; both designed now and trained in one notebook.
- Approach A.
- Reproduce a baseline ourselves, since the paper's numbers are unavailable.
- Kaggle for GPU work, uploaded and run by the user.

### My calls (correct any of them)
1. **Time steps:** one feature vector every 0.5 s of video, on the video's own timeline (so onsets map back to
   seconds exactly).
2. **Two backbones, same head and same protocol:**
   - **Reference baseline: CLIP image features** (ViT-B/32, the projected 512-d image embedding, one frame per
     step). Appearance only; close to the contest entry WASTESCRAPPER. ViT-B/32 and the projected embedding match
     the CLIP features already in `DATA/features/{Charades,QVHighlight}/clip/` (the moment-retrieval inputs the
     matcher is likely to use), so the matcher can reuse them without a second extraction run.
   - **Main model: VideoMAE (v1) ViT-B finetuned on Kinetics-400** (`MCG-NJU/videomae-base-finetuned-kinetics`,
     native in `transformers`). Input: 16 frames centred on each step, taken every 4th frame (about 2 s, as in its
     Kinetics training), 224×224. Feature: the mean of the last hidden layer's tokens, 768-d. Captures motion.
     Checked 2026-12-01, see "Load check" below.
3. **Temporal head:** a few 1D convolutions plus one self-attention layer over the step sequence, outputting a score
   per step (well under 1 M parameters). Video score = max over steps.
4. **Training targets from one onset label:** in a dumping video, steps before g − 1 s are 0, steps from g to g + 4 s
   are 1, other steps are ignored in the loss. Every step of a normal video is 0. Plus a video-level loss on the max.
   The 4 s window is tuned by cross-validation.
5. **Decision and onset:** the video is "dumping" if its max score ≥ τ; the onset is the first step whose score ≥ τ,
   plus a constant shift s. τ and s are picked by cross-validation to maximise F1 at Δt = 5 s (the window is
   asymmetric, −Δt to +10 s, so a small early or late shift can matter).
6. **Validation:** 5-fold cross-validation on the 400 training videos, stratified by label × event_type and
   **grouped by scene**, so clips from the same camera or event never sit in different folds. No scene list exists:
   build one by clustering CLIP features of each video's frames (cosine similarity, threshold set by eye on a contact
   sheet of the closest pairs), saved as `DATA/detection/scene_groups.csv`. The same pass also lists any further
   train/test near-duplicates beyond the known pair; they are reported, not removed. All tuning happens in this
   cross-validation. The final model is retrained on all 400 and scored once on test.
7. **Trivial references:** (i) random: yes/no by coin flip, onset uniform in the video; averaged over 1,000 draws.
   (ii) always "dumping" at the median training onset (clipped to the video length).
8. **Kaggle workflow (decided by the user): the user uploads and runs everything by hand.** No automation tooling.
   - The user uploads MIVIA-IWDD-500 (videos, labels, `labels_fixes.json`) as a private Kaggle dataset.
   - The repo holds the two self-contained Kaggle notebooks in `kaggle/`. Each one reads from `/kaggle/input/...` and writes to `/kaggle/working/`, with every
     path and setting in one cell at the top. Its first cell copies in the needed `detection/` code inline, or the
     user attaches the repo as a second dataset, so nothing depends on this machine.
   - Weights: downloaded from Hugging Face; the notebook's internet is on (user's choice, runs use Save & Run All).
   - The user downloads the outputs (features, then models and predictions) into the `DATA/` paths below, where the
     matcher will read them.
   - The extraction notebook also makes the complaint text features (see Matching).
   - Use the T4 accelerator; P100 only after checking that Kaggle's PyTorch build still supports it. Feature extraction runs on Kaggle; the cached features
   (small: about 500 videos × 40 steps × 512 or 768 floats) come back to `DATA/features/mivia/<backbone>/`, one
   `<clip_id>.npz` per video with key `features`, shape (steps, dim), float16, the same layout as the existing
   Charades/QVHighlight features.
   The head is small enough to train locally too; the Kaggle notebook is there for the user's runs.
9. **Code layout:** a `detection/` package with tested modules: video sampling, feature extraction, targets, head,
   training, and the contest scoring (`metrics.py`, pure functions with hand-worked test cases including the
   FP+FN case and both Δt). Outputs (features, models, predictions) live under `DATA/`, never in the repo.
10. **Predictions file for the matcher:** `DATA/detection/predictions_<backbone>.csv` with
    `clip_id, split, score, is_dump, onset` for all 500 videos (training videos from out-of-fold predictions).

### Detection success
- Main model beats both trivial references and the CLIP baseline on test F1 at Δt = 5 s, with chance-corrected F1
  above 0. No absolute target is set, since the published baseline numbers are unavailable.
- With only 100 test videos, a gap of a few videos is noise. Every test comparison gets a 95 % bootstrap interval
  (resampling test videos, paired between the two models); "beats" means the interval of the difference is above 0.
  If it isn't, the notebook says the two are not distinguishable.

## Matching

### Approaches considered
- **(A) Multilingual CLIP text + small fusion model: picked by the user.** A multilingual text encoder trained into
  the same space as CLIP ViT-B/32 reads the complaint directly in en/fr/Arabic script; a small model compares it with
  the act's CLIP frame features. Cheap, reuses the detection features. Risk: Derja is not really in these models'
  training data (Modern Standard Arabic is).
- **(B) Translate to English first, then English CLIP text: built as the comparison (user's choice).** NLLB-200
  translates Derja (`aeb_Arab`) and French to English. Strongest text side, but a bad Derja translation silently
  becomes a wrong match.
- (C) Fine-tune a published moment-retrieval model (Moment-DETR / Lighthouse; code and QVHighlights features are in
  `DATA/annotations`). English-only, heavy, built for long videos, and overlaps with the detector. Not picked.

### Facts that constrain matching
- Complaints: `DATA/complaints/complaints.jsonl`, 4,014 rows over 248 dumping clips (198 train, 50 test). Train clips
  have 4 phrasings of the true complaint; test clips 1. Every clip has 2 near-misses (one detail wrong). Each text in
  en, fr and aeb (Derja). The 450 test texts are hand-checked. vid0340 and vid0358 have no complaints (leak drop).
- Normal videos have no complaints; they appear only as distractor candidates when the detector fires on them.

### My calls (correct any of them)
1. **What an act is:** the CLIP step features of a video from onset − 2 s to onset + 8 s (clipped to the video),
   where onset is the ground-truth onset in training and the detector's onset at search time.
2. **Text encoders:** (A) `sentence-transformers/clip-ViT-B-32-multilingual-v1` (512-d, aligned to CLIP ViT-B/32);
   M-CLIP XLM-R-Large-ViT-B/32 is the alternative, compared in cross-validation only. (B) NLLB-200 distilled 600M for
   translation, then the English text tower of `openai/clip-vit-base-patch32`. All frozen; text features (and the
   translations, saved for inspection) are made once in `extract_features.ipynb`.
3. **Fusion model:** the text embedding attends over the act's frame steps (one cross-attention layer + small MLP),
   giving one match score. Under 1 M parameters. The same model, trained the same way, for A and B.
4. **Training on MIVIA:** contrastive loss over a batch of (act, complaint) pairs, so each complaint must
   pick its own act among the batch; plus a margin loss making each true complaint score above that clip's two
   near-misses. All 4 phrasings × 3 languages of a train clip are used as text variants. The act window is cut
   around a **jittered** ground-truth onset (uniform −3 s to +3 s), so the matcher is used to imperfect detector
   onsets at search time.
5. **Optional pretraining on QVHighlights:** 198 distinct acts is very little for a cross-attention model.
   QVHighlights (about 10k English queries with moments; CLIP ViT-B/32 2 s clip features already in
   `DATA/features/QVHighlight/clip/`, annotations in `DATA/annotations/moment_detr/data/`) gives a first contrastive
   stage on (moment, query) pairs, with queries re-encoded by the multilingual text encoder in
   `extract_features.ipynb`. Cross-validation decides whether pretraining is kept (with vs without, same folds).
   Note the step mismatch: QVHighlights steps are 2 s, ours 0.5 s; the fusion model must not assume a fixed step
   (average our features into 2 s steps for the pretrained variant if needed).
6. **Validation:** the same 5 scene-grouped folds as detection, over the 198 train dumping clips. The yes/no
   threshold is picked there, **one per language** (the text encoder's scores for Derja likely sit on a different
   scale; the language is known from the query).
7. **Near-misses answer "no".** A complaint with one wrong detail does not describe the act, so the system says no
   and flags a site visit; this follows the objective, which tests rejecting near-misses. The top act and its score
   are still listed, so a human can look.
8. **Final rank uses both stages:** search score = match probability × detection probability of the candidate act.
   Cross-validation on out-of-fold detector predictions checks this against match score alone; the better one is
   kept and reported. The yes/no uses the search score.
9. **Zero-shot reference:** cosine similarity between the text embedding and the act's mean CLIP frame feature, no
   training. Shows what the fusion model adds.
10. **Tests (test complaints, scored once per final model):**
   - **Ranking (headline):** each test true complaint (50 clips × 3 languages = 150 queries) ranks the 50 test
     dumping clips at their ground-truth onsets ("one night across 50 cameras"). Recall@1, Recall@5, mean
     reciprocal rank; chance Recall@1 = 1/50. Reported per language.
   - **Near-misses:** for each test clip and language, does the true complaint score above each of its two
     near-misses (pairwise accuracy, chance 50 %)? Also the yes/no answer on near-misses at the chosen threshold.
   - **End to end:** candidates are the detector's detected acts on all 100 test videos (false detections on normal
     videos included, missed acts absent). A query succeeds if the top act is the right video and its onset is in
     the contest window. This is the full system's number.
   - Every comparison (A vs B, A vs zero-shot, language vs language) with paired 95 % bootstrap intervals over test
     clips, as for detection. Also reported without the leaked test clips vid0359 and vid0395.
11. **Search output:** a function `search(complaint_text, lang) -> list of (clip_id, onset, score)` sorted by score,
   plus the yes/no; the notebook demos it on one Derja test complaint.
12. **Code layout:** a `matching/` package beside `detection/`, with tested modules (act windows, fusion model,
   losses, ranking metrics with hand-worked cases).

### Matching success
- Fusion model A clearly above chance on Recall@1 (interval above 1/50) and above the zero-shot reference, and
  near-miss pairwise accuracy above 50 % (interval above 0.5). A vs B is reported either way: it answers whether
  reading Derja directly beats translating it.

### Matching anti-goals
- Any test complaint, test near-miss or test clip used in training or tuning.
- Reporting an average over languages that hides a Derja failure: per-language numbers always shown.

## Load check (2026-12-01, on the RTX 4050, transformers 5.12)
- CLIP ViT-B/32 (`openai/clip-vit-base-patch32`): loads, 512-d projected features. Fine as is.
- **VideoMAE v1 Kinetics loads wrongly by default.** Its checkpoint stores attention biases as `q_bias`/`v_bias`;
  transformers 5.12 doesn't map them and silently initialises the query/key/value biases at random, so the features
  are garbage. On MIVIA vid0001 (static dumping) the plain load's top Kinetics guess was "pumping gas" (0.12); after
  remapping (`q_bias → query.bias`, `v_bias → value.bias`, key bias = 0, then a strict load) it was
  "garbage collecting" (0.32). The extractor must do this remap with `strict=True`, and a test must fail if any
  weight is missing or unexpected.
- **VideoMAE V2 dropped from the main model.** The only V2 base model on Hugging Face (`OpenGVLab/VideoMAEv2-Base`)
  is self-supervised pretraining only, not Kinetics-finetuned, and its frozen features are known to be weak without
  fine-tuning. It also needs remote code (`trust_remote_code`), which this environment blocks. The Kinetics-finetuned
  V2 base is only in the authors' GitHub model zoo; it could replace v1 later if v1 plateaus.

## Notes from the builder check
- All onsets are whole seconds, so labels are precise to about 1 s; the 0.5 s step is finer than the labels.
- vid0340 and vid0358 stay in the detection training set (the official split is kept), although the complaint
  dataset dropped them. The notebook says so.

## Left to the builder
- Exact checkpoints and frame sizes within the named families, head width and depth, optimiser, epochs.
- Notebook layout.
